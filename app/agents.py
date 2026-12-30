from __future__ import annotations

import json
import re
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.config import AGENT_WEIGHTS, get_gemini_api_key, get_openai_api_key
from app.rag import SemanticRAGIndex, extract_financial_highlights

FUNDAMENTAL_POS = {
    "growth", "expansion", "high", "strong", "resilient", "improved", "exceeded",
    "drivers", "margin", "repurchases", "cash", "record", "beat", "profit",
}
FUNDAMENTAL_NEG = {
    "risk", "risks", "scrutiny", "competition", "tariff", "pressuring", "capex",
    "decline", "debt", "headwinds", "controls", "cyclicality", "slowdown", "loss",
}


class LLMAnalystNarrative(BaseModel):
    opening_argument: str = Field(description="Concise 2-sentence opening investment thesis citing concrete metrics.")
    rebuttal: str = Field(description="Concise 2-sentence challenge or defense during Round 2 debate.")


class LLMAnalysisBundle(BaseModel):
    fundamental: LLMAnalystNarrative
    valuation: LLMAnalystNarrative
    technical: LLMAnalystNarrative
    sentiment: LLMAnalystNarrative
    moderator_summary: str = Field(description="2-3 sentence synthesis of the bull vs bear debate.")
    conclusion_rationale: str = Field(description="2-3 sentence final investment conclusion explaining the consensus.")


def _nonzero_score(raw: float, tie_bias: float = 0.05) -> float:
    clamped = max(-0.98, min(0.98, raw))
    if abs(clamped) < 0.05:
        return 0.05 if (clamped >= 0 and tie_bias >= 0) else -0.05
    return round(clamped, 4)


def _stance_from_score(score: float) -> str:
    return "BUY" if score > 0 else "SELL"


def _analyze_fundamental(
    ticker: str,
    rag_index: SemanticRAGIndex,
    fundamentals_info: dict[str, Any],
) -> dict[str, Any]:
    passages = rag_index.retrieve_mmr(
        f"{ticker} revenue earnings operating margin free cash flow debt guidance risk",
        top_k=4,
    )
    highlights = extract_financial_highlights(rag_index.chunks)
    pos_hits = 0
    neg_hits = 0
    for p in passages:
        tokens = set(re.findall(r"[a-z]+", p["text"].lower()))
        pos_hits += len(tokens & FUNDAMENTAL_POS)
        neg_hits += len(tokens & FUNDAMENTAL_NEG)

    rag_signal = (pos_hits - neg_hits) / max(1, pos_hits + neg_hits)

    # Blend in live fundamental ratios if available
    ratio_adj = 0.0
    prof_margin = fundamentals_info.get("profit_margins")
    rev_growth = fundamentals_info.get("revenue_growth")
    if isinstance(prof_margin, (int, float)):
        ratio_adj += 0.20 if prof_margin >= 0.15 else (-0.15 if prof_margin < 0.05 else 0.05)
    if isinstance(rev_growth, (int, float)):
        ratio_adj += 0.20 if rev_growth >= 0.08 else (-0.15 if rev_growth < 0 else 0.05)

    score = _nonzero_score(0.55 * rag_signal + ratio_adj + 0.12)
    stance = _stance_from_score(score)
    def _is_clean_prose(text: str) -> bool:
        num_tokens = re.findall(r"\d[\d,.]*", text)
        alpha_words = re.findall(r"[A-Za-z]{3,}", text)
        return len(alpha_words) >= 6 and len(num_tokens) <= 4

    candidates = (
        list(highlights["revenue_cues"])
        + list(highlights["profit_cues"])
        + [p["text"] for p in passages]
    )
    clean_quote = next((c.strip() for c in candidates if _is_clean_prose(c)), None)
    if clean_quote:
        opening = (
            f"Fundamental review of {ticker} supports a {stance} stance (conviction {abs(score):.2f}). "
            f"Retrieved filings highlight: \"{clean_quote[:170]}{'...' if len(clean_quote) > 170 else ''}\""
        )
    elif passages:
        opening = (
            f"Fundamental review of {ticker} supports a {stance} stance (conviction {abs(score):.2f}), "
            f"grounded in {len(passages)} retrieved filing passages ({pos_hits} positive cues vs {neg_hits} risk cues)."
        )
    else:
        opening = (
            f"Fundamental review of {ticker} supports a {stance} stance (conviction {abs(score):.2f}). "
            "No research excerpts available."
        )
    return {
        "agent": "fundamental",
        "title": "Fundamental Analyst",
        "weight": AGENT_WEIGHTS["fundamental"],
        "score": score,
        "stance": stance,
        "opening_argument": opening,
        "metrics": {
            "passages_retrieved": len(passages),
            "positive_cues": pos_hits,
            "risk_cues": neg_hits,
            "profit_margins": fundamentals_info.get("profit_margins"),
            "revenue_growth": fundamentals_info.get("revenue_growth"),
            "financial_highlights": highlights,
        },
        "citations": passages,
    }


def _analyze_valuation(ticker: str, valuation: dict[str, Any]) -> dict[str, Any]:
    ann_ret = float(valuation.get("annualized_return", 0.0))
    ann_vol = float(valuation.get("annualized_volatility", 0.2))
    sharpe = float(valuation.get("sharpe_ratio", 0.0))
    max_dd = float(valuation.get("max_drawdown", 0.0))

    raw = (sharpe * 0.28) + (ann_ret * 0.85) - (max(0.0, ann_vol - 0.25) * 0.9) + (max_dd * 0.5)
    score = _nonzero_score(raw, tie_bias=1.0 if ann_ret >= 0 else -1.0)
    stance = _stance_from_score(score)
    opening = (
        f"Valuation & risk-return profile for {ticker} indicates {stance} (conviction {abs(score):.2f}): "
        f"annualized return is {ann_ret * 100:+.1f}% against {ann_vol * 100:.1f}% volatility "
        f"(Sharpe {sharpe:.2f}, max drawdown {max_dd * 100:.1f}%)."
    )
    return {
        "agent": "valuation",
        "title": "Valuation Analyst",
        "weight": AGENT_WEIGHTS["valuation"],
        "score": score,
        "stance": stance,
        "opening_argument": opening,
        "metrics": valuation,
        "citations": [],
    }


def _analyze_technical(ticker: str, technicals: dict[str, Any]) -> dict[str, Any]:
    close = float(technicals["last_close"])
    sma20 = float(technicals["sma20"])
    sma50 = float(technicals["sma50"])
    ema20 = float(technicals["ema20"])
    ema50 = float(technicals["ema50"])
    rsi14 = float(technicals["rsi14"])
    macd_hist = float(technicals["macd_histogram"])

    ma_cross = 0.25 if ema20 > ema50 else -0.25
    price_vs_sma = 0.20 if close > sma20 else -0.20
    sma_regime = 0.15 if sma20 > sma50 else -0.15
    macd_bias = 0.18 if macd_hist > 0 else -0.18

    if rsi14 < 35:
        rsi_bias = 0.18  # oversold mean-reversion upside
    elif rsi14 > 75:
        rsi_bias = -0.18  # overbought pullback risk
    elif rsi14 >= 52:
        rsi_bias = 0.12
    else:
        rsi_bias = -0.08

    score = _nonzero_score(ma_cross + price_vs_sma + sma_regime + macd_bias + rsi_bias)
    stance = _stance_from_score(score)
    cur = "₹" if ticker.upper().endswith((".NS", ".BO")) else "$"
    opening = (
        f"Technical structure for {ticker} is {technicals['trend']} ({stance}, conviction {abs(score):.2f}): "
        f"close {cur}{close:.2f} vs SMA20 {cur}{sma20:.2f}/SMA50 {cur}{sma50:.2f}, "
        f"RSI(14) at {rsi14:.1f}, and MACD histogram {macd_hist:+.3f}."
    )
    return {
        "agent": "technical",
        "title": "Technical Analyst",
        "weight": AGENT_WEIGHTS["technical"],
        "score": score,
        "stance": stance,
        "opening_argument": opening,
        "metrics": technicals,
        "citations": [],
    }


def _analyze_sentiment(ticker: str, sentiment: dict[str, Any], return_30d: float) -> dict[str, Any]:
    polarity = float(sentiment.get("average_polarity", 0.0))
    momentum_nudge = 0.15 if return_30d > 0.02 else (-0.15 if return_30d < -0.02 else 0.0)
    score = _nonzero_score(polarity * 0.75 + momentum_nudge, tie_bias=1.0 if polarity >= 0 else -1.0)
    stance = _stance_from_score(score)
    opening = (
        f"News sentiment for {ticker} reads {sentiment['tone']} ({stance}, conviction {abs(score):.2f}) "
        f"with average headline polarity {polarity:+.2f} across {len(sentiment.get('articles', []))} stories."
    )
    return {
        "agent": "sentiment",
        "title": "Sentiment Analyst",
        "weight": AGENT_WEIGHTS["sentiment"],
        "score": score,
        "stance": stance,
        "opening_argument": opening,
        "metrics": {
            "average_polarity": polarity,
            "tone": sentiment["tone"],
            "article_count": len(sentiment.get("articles", [])),
        },
        "citations": [],
    }


def _run_deterministic_debate(ticker: str, analysts: list[dict[str, Any]]) -> dict[str, Any]:
    bulls = [a for a in analysts if a["score"] > 0]
    bears = [a for a in analysts if a["score"] < 0]

    strongest_bull = max(analysts, key=lambda a: a["score"])
    strongest_bear = min(analysts, key=lambda a: a["score"])

    debate_turns: list[dict[str, Any]] = []
    # Round 1: Opening Arguments
    for a in analysts:
        debate_turns.append(
            {
                "round": 1,
                "speaker": a["title"],
                "agent": a["agent"],
                "stance": a["stance"],
                "score": a["score"],
                "message": a["opening_argument"],
            }
        )

    # Round 2: Cross-Examination Challenges
    for a in analysts:
        if a["score"] > 0:
            target = strongest_bear if bears else strongest_bull
            challenge = (
                f"Challenging {target['title']} ({target['stance']} {target['score']:+.2f}): "
                f"does short-term {target['agent']} caution outweigh {ticker}'s underlying {a['agent']} strength?"
                if bears
                else f"Stress-testing consensus with {target['title']}: what downside catalyst could invalidate our {ticker} BUY thesis?"
            )
        else:
            target = strongest_bull if bulls else strongest_bear
            challenge = (
                f"Challenging {target['title']} ({target['stance']} {target['score']:+.2f}): "
                f"current {a['agent']} signals indicate elevated downside risk that bull assumptions may underprice."
                if bulls
                else f"Reinforcing risk review with {target['title']}: are there any early reversal signals in {ticker}?"
            )
        debate_turns.append(
            {
                "round": 2,
                "speaker": a["title"],
                "agent": a["agent"],
                "stance": a["stance"],
                "score": a["score"],
                "message": challenge,
            }
        )

    # Round 3: Final Rebuttal & Conviction Calibration
    for a in analysts:
        if a["score"] > 0:
            opponent = strongest_bear if bears else strongest_bull
            if bears:
                rebuttal = (
                    f"Responding to {opponent['title']}'s {opponent['stance']} challenge ({opponent['score']:+.2f}): "
                    f"my {a['agent']} evidence remains constructive, with conviction calibrated for downside risk."
                )
                adjusted = _nonzero_score(a["score"] - 0.03, tie_bias=1.0)
            else:
                rebuttal = (
                    f"Final calibration on {ticker}: maintaining {a['stance']} view while accounting for volatility and execution risk."
                )
                adjusted = _nonzero_score(a["score"] - 0.02, tie_bias=1.0)
        else:
            opponent = strongest_bull if bulls else strongest_bear
            if bulls:
                rebuttal = (
                    f"Final rebuttal to {opponent['title']} ({opponent['score']:+.2f}): "
                    f"{a['agent']} risk indicators still caution against chasing upside without confirmation."
                )
                adjusted = _nonzero_score(a["score"] + 0.03, tie_bias=-1.0)
            else:
                rebuttal = (
                    f"Final calibration on {ticker}: remaining {a['stance']} until {a['agent']} conditions stabilize."
                )
                adjusted = _nonzero_score(a["score"] + 0.02, tie_bias=-1.0)

        a["post_debate_score"] = adjusted
        a["post_debate_stance"] = _stance_from_score(adjusted)
        a["rebuttal"] = rebuttal
        debate_turns.append(
            {
                "round": 3,
                "speaker": a["title"],
                "agent": a["agent"],
                "stance": a["post_debate_stance"],
                "score": adjusted,
                "message": rebuttal,
            }
        )

    buy_count = sum(1 for a in analysts if a["post_debate_score"] > 0)
    sell_count = len(analysts) - buy_count
    moderator_summary = (
        f"Moderator verified 3 debate rounds (Opening, Challenge, Final Calibration) across all 4 analysts for {ticker}: "
        f"{buy_count} BUY vs {sell_count} SELL stances. "
        f"Primary bull anchor: {strongest_bull['title']} ({strongest_bull['score']:+.2f}); "
        f"primary risk anchor: {strongest_bear['title']} ({strongest_bear['score']:+.2f})."
    )
    return {"turns": debate_turns, "moderator_summary": moderator_summary}


def _enrich_with_gemini(prompt: str) -> LLMAnalysisBundle | None:
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model="gemini-3.8-flash",
            system_instruction=(
                "You are a multi-agent investment committee (Fundamental, Valuation, Technical, Sentiment, "
                "Moderator, Conclusion). Ground every claim strictly in the provided quantitative metrics and RAG excerpts."
            ),
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": LLMAnalysisBundle.model_json_schema(),
            },
        )
        if interaction.output_text:
            return LLMAnalysisBundle.model_validate_json(interaction.output_text)
    except Exception:
        return None
    return None


def _enrich_with_openai(prompt: str) -> LLMAnalysisBundle | None:
    api_key = get_openai_api_key()
    if not api_key:
        return None
    try:
        schema_hint = json.dumps(LLMAnalysisBundle.model_json_schema())
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-4o-mini",
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Return valid JSON strictly matching this schema: " + schema_hint
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return LLMAnalysisBundle.model_validate_json(content)
    except Exception:
        return None


def run_multi_agent_analysis(
    ticker: str,
    market: dict[str, Any],
    rag_index: SemanticRAGIndex,
    llm_provider: str = "auto",
) -> dict[str, Any]:
    """Run 4 analyst agents, 2-round structured debate, and weighted consensus."""
    sym = ticker.strip().upper()
    fundamental = _analyze_fundamental(sym, rag_index, market.get("fundamentals_info", {}))
    valuation = _analyze_valuation(sym, market["valuation"])
    technical = _analyze_technical(sym, market["technicals"])
    sentiment = _analyze_sentiment(sym, market["sentiment"], market["valuation"]["return_30d"])

    analysts = [fundamental, valuation, technical, sentiment]
    debate = _run_deterministic_debate(sym, analysts)

    # Weighted consensus (non-zero, skewed slightly if near zero)
    raw_weighted = sum(a["weight"] * a["post_debate_score"] for a in analysts)
    tie_bias = 1.0 if fundamental["post_debate_score"] >= 0 else -1.0
    final_score = _nonzero_score(raw_weighted, tie_bias=tie_bias)
    final_rec = _stance_from_score(final_score)

    engine_mode = "deterministic"
    provider = (llm_provider or "auto").lower()

    if provider != "local":
        llm_prompt = json.dumps(
            {
                "ticker": sym,
                "final_recommendation": final_rec,
                "consensus_score": final_score,
                "analysts": [
                    {
                        "agent": a["agent"],
                        "stance": a["post_debate_stance"],
                        "score": a["post_debate_score"],
                        "metrics": a["metrics"],
                        "citations": [c["text"][:280] for c in a["citations"]],
                    }
                    for a in analysts
                ],
            }
        )
        bundle: LLMAnalysisBundle | None = None
        if provider == "gemini" or (provider == "auto" and get_gemini_api_key()):
            bundle = _enrich_with_gemini(llm_prompt)
            if bundle is not None:
                engine_mode = "gemini-3.8-flash"
        if bundle is None and (provider == "openai" or (provider == "auto" and get_openai_api_key())):
            bundle = _enrich_with_openai(llm_prompt)
            if bundle is not None:
                engine_mode = "openai-gpt-4o-mini"

        if bundle is not None:
            mapping = {
                "fundamental": bundle.fundamental,
                "valuation": bundle.valuation,
                "technical": bundle.technical,
                "sentiment": bundle.sentiment,
            }
            for a in analysts:
                narr = mapping[a["agent"]]
                a["opening_argument"] = narr.opening_argument
                a["rebuttal"] = narr.rebuttal
            for turn in debate["turns"]:
                narr = mapping[turn["agent"]]
                if turn["round"] == 1:
                    turn["message"] = narr.opening_argument
                elif turn["round"] == 3:
                    turn["message"] = narr.rebuttal
            debate["moderator_summary"] = bundle.moderator_summary
            conclusion_rationale = bundle.conclusion_rationale
        else:
            conclusion_rationale = (
                f"Weighted consensus across Fundamental ({fundamental['post_debate_score']:+.2f}), "
                f"Valuation ({valuation['post_debate_score']:+.2f}), Technical ({technical['post_debate_score']:+.2f}), "
                f"and Sentiment ({sentiment['post_debate_score']:+.2f}) yields {final_rec} ({final_score:+.4f})."
            )
    else:
        conclusion_rationale = (
            f"Weighted consensus across Fundamental ({fundamental['post_debate_score']:+.2f}), "
            f"Valuation ({valuation['post_debate_score']:+.2f}), Technical ({technical['post_debate_score']:+.2f}), "
            f"and Sentiment ({sentiment['post_debate_score']:+.2f}) yields {final_rec} ({final_score:+.4f})."
        )

    return {
        "ticker": sym,
        "engine_mode": engine_mode,
        "data_source": market["data_source"],
        "analysts": analysts,
        "debate": debate,
        "consensus": {
            "recommendation": final_rec,
            "score": final_score,
            "conviction_pct": round(abs(final_score) * 100, 1),
            "signal": f"ALPHA {final_score:+.4f}",
            "rationale": conclusion_rationale,
        },
        "market_snapshot": {
            "ohlcv": market["ohlcv"][-60:],
            "valuation": market["valuation"],
            "technicals": market["technicals"],
            "sentiment": market["sentiment"],
        },
    }

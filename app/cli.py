from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.agents import run_multi_agent_analysis
from app.config import DEFAULT_HOLD_DEADBAND, RISK_PROFILE_ALIASES, find_company_filing, normalize_risk_profile
from app.market import fetch_market_snapshot
from app.portfolio import construct_alpha_portfolio
from app.rag import SemanticRAGIndex


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AlphaConsensus — Multi-Agent Equity Research & Portfolio Construction CLI"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stock", help="Single ticker symbol (e.g., AAPL, RELIANCE.NS)")
    group.add_argument("--portfolio", nargs="+", help="List of tickers for portfolio construction")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional path to research PDF/TXT")
    parser.add_argument(
        "--strategy",
        choices=["long_only", "long_short", "black_litterman"],
        default="long_only",
        help="Portfolio weighting strategy when using --portfolio",
    )
    parser.add_argument(
        "--risk-profile",
        choices=sorted(RISK_PROFILE_ALIASES.keys()),
        default="risk_neutral",
        help="Investor risk profile (risk_averse/conservative, risk_neutral/balanced, risk_seeking/aggressive)",
    )
    parser.add_argument(
        "--hold-deadband",
        type=float,
        default=DEFAULT_HOLD_DEADBAND,
        help="Neutral HOLD deadband threshold (default: 0.15)",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "local", "gemini", "openai"],
        default="auto",
        help="LLM enrichment provider (defaults to auto with deterministic fallback)",
    )
    parser.add_argument("--offline", action="store_true", help="Use deterministic fallback market data")
    parser.add_argument("--json", action="store_true", help="Output full JSON result")
    args = parser.parse_args()

    profile_key = normalize_risk_profile(args.risk_profile) or "risk_neutral"

    if args.portfolio:
        port = construct_alpha_portfolio(
            tickers=args.portfolio,
            strategy=args.strategy,
            allow_live_data=not args.offline,
            llm_provider=args.provider,
            risk_profile=profile_key,
        )
        if args.json:
            print(json.dumps(port, indent=2))
            return
        m = port["portfolio_metrics"]
        lw = port["covariance_shrinkage"]
        print(f"=== AlphaConsensus Portfolio ({port['strategy']} · {port['risk_profile_label']} · {port['base_currency']}) ===")
        print(
            f"Expected Return: {m['expected_annual_return_pct']:+.2f}% | "
            f"Volatility: {m['annualized_volatility_pct']:.2f}% | Sharpe: {m['sharpe_ratio']:.3f} | "
            f"Ledoit-Wolf δ={lw['shrinkage_intensity']:.3f}"
        )
        if port["fx_normalization"]["applied"]:
            print(f"FX Normalization: {port['fx_normalization']['pair']} ({port['fx_normalization']['source']})")
        print("\n--- Target Allocations ---")
        for a in port["allocations"]:
            print(
                f"  {a['ticker']:<14} {a['side']:<5} {a['weight_pct']:>6.2f}%  "
                f"({a['recommendation']} {a['consensus_score']:+.4f})"
            )
        print("\n--- Ablation Backtest Summary ---")
        for s in port["ablation_backtest"]["summary"]:
            print(
                f"  {s['label']:<30} Ret {s['total_return_pct']:>+6.2f}% | "
                f"Vol {s['annualized_vol_pct']:>5.2f}% | Sharpe {s['sharpe_ratio']:>6.3f} | MaxDD {s['max_drawdown_pct']:>6.2f}%"
            )
        return

    pdf_path = args.pdf or find_company_filing(args.stock)
    rag = (
        SemanticRAGIndex.from_file(pdf_path)
        if pdf_path is not None
        else SemanticRAGIndex.from_ticker_fallback(args.stock)
    )
    market = fetch_market_snapshot(args.stock, allow_live=not args.offline)
    result = run_multi_agent_analysis(
        ticker=args.stock,
        market=market,
        rag_index=rag,
        llm_provider=args.provider,
        risk_profile=profile_key,
        hold_deadband=args.hold_deadband,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    c = result["consensus"]
    reval = result.get("rag_eval") or {}
    ra = result.get("risk_assessment") or {}
    print(f"=== AlphaConsensus Report: {result['ticker']} ({result['engine_mode']} · {result['risk_profile_label']}) ===")
    print(f"Data Source : {result['data_source']}")
    print(f"Decision    : {c['recommendation']} ({c['conviction_pct']}% conviction, deadband {c['hold_deadband']:.2f})")
    if c.get("abstain"):
        print(f"Abstain     : YES ({c['abstention_reason']})")
    print(f"Agreement   : {c['agreement_pct']}% (σ={c['disagreement_std']:.3f}, {c['consensus_stability']})")
    print(f"Risk Gate   : {ra.get('risk_level')} ({ra.get('risk_score_100')}/100, cap {ra.get('max_position_pct')}%)")
    print(f"Signal      : {c['signal']}")
    print(f"Rationale   : {c['rationale']}\n")

    if result.get("warnings"):
        print("--- Warnings ---")
        for w in result["warnings"]:
            print(f"  ! {w}")
        print()

    print("--- Analyst Scores (Pre → Post Debate) ---")
    for a in result["analysts"]:
        print(
            f"  {a['title']:<20} {a['post_debate_stance']:<4} "
            f"{a['pre_debate_score']:+.4f} → {a['post_debate_score']:+.4f} (Δ {a['conviction_delta']:+.4f}, w={a['weight']:.2f}, conf={a['confidence']:.2f})"
        )

    if reval:
        print("\n--- Hybrid RAG Evaluation ---")
        print(
            f"  Method: {reval['retrieval_method']} | Relevance {reval['relevance_score']:.3f} | "
            f"Diversity {reval['diversity_score']:.3f} | Faithfulness {reval['faithfulness_score']:.3f} | "
            f"Verified UIDs {reval['citation_uids_verified']}/{reval['citation_uids_total']}"
        )

    print("\n--- Moderator Synthesis ---")
    print(result["debate"]["moderator_summary"])


if __name__ == "__main__":
    main()

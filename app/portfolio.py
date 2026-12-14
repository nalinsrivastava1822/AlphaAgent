from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

from app.agents import run_multi_agent_analysis
from app.config import find_company_filing
from app.market import fetch_market_snapshot
from app.rag import SemanticRAGIndex


def _daily_returns_map(ohlcv: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for i in range(1, len(ohlcv)):
        prev = float(ohlcv[i - 1]["close"])
        curr = float(ohlcv[i]["close"])
        if prev > 0:
            out[str(ohlcv[i]["date"])] = (curr - prev) / prev
    return out


def _compute_cov_matrix(
    tickers: list[str],
    returns_by_ticker: dict[str, dict[str, float]],
    fallback_vols: dict[str, float],
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute annualized covariance and correlation matrices across tickers."""
    n = len(tickers)
    cov = [[0.0] * n for _ in range(n)]
    corr = [[0.0] * n for _ in range(n)]

    for i in range(n):
        ti = tickers[i]
        ri_map = returns_by_ticker[ti]
        cov[i][i] = fallback_vols[ti] ** 2
        corr[i][i] = 1.0
        for j in range(i + 1, n):
            tj = tickers[j]
            rj_map = returns_by_ticker[tj]
            common_dates = sorted(set(ri_map.keys()) & set(rj_map.keys()))
            if len(common_dates) >= 15:
                xs = [ri_map[d] for d in common_dates]
                ys = [rj_map[d] for d in common_dates]
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                sxx = sum((x - mx) ** 2 for x in xs)
                syy = sum((y - my) ** 2 for y in ys)
                sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                denom = math.sqrt(sxx * syy)
                c_ij = max(-0.99, min(0.99, sxy / denom)) if denom > 1e-12 else 0.0
            else:
                c_ij = 0.0
            cov_ij = c_ij * fallback_vols[ti] * fallback_vols[tj]
            cov[i][j] = cov_ij
            cov[j][i] = cov_ij
            corr[i][j] = round(c_ij, 3)
            corr[j][i] = round(c_ij, 3)

    return cov, corr


def construct_alpha_portfolio(
    tickers: list[str],
    conn: sqlite3.Connection | None = None,
    strategy: str = "long_only",
    allow_live_data: bool = True,
    llm_provider: str = "local",
) -> dict[str, Any]:
    """Run multi-agent analysis across a basket of tickers and optimize risk-adjusted weights."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tickers:
        sym = raw.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            cleaned.append(sym)

    if len(cleaned) < 2:
        raise ValueError("Provide at least 2 distinct tickers to construct a portfolio.")
    if len(cleaned) > 12:
        raise ValueError("Portfolio builder supports up to 12 tickers per run.")

    analyses: dict[str, dict[str, Any]] = {}
    returns_by_ticker: dict[str, dict[str, float]] = {}
    vols: dict[str, float] = {}
    ann_returns: dict[str, float] = {}

    for sym in cleaned:
        filing = find_company_filing(sym)
        if filing is not None:
            rag = (
                SemanticRAGIndex.from_file_cached(filing, conn=conn, doc_id=filing.name)
                if conn is not None
                else SemanticRAGIndex.from_file(filing, doc_id=filing.name)
            )
            doc_name = f"{filing.name} (Official Filing)"
        else:
            rag = SemanticRAGIndex.from_ticker_fallback(sym)
            doc_name = "Built-in Brief"

        market = fetch_market_snapshot(sym, allow_live=allow_live_data)
        res = run_multi_agent_analysis(
            ticker=sym,
            market=market,
            rag_index=rag,
            llm_provider=llm_provider,
        )
        res["document_name"] = doc_name
        analyses[sym] = res
        returns_by_ticker[sym] = _daily_returns_map(market["ohlcv"])
        vols[sym] = max(0.05, float(market["valuation"]["annualized_volatility"]))
        ann_returns[sym] = float(market["valuation"]["annualized_return"])

    clean_strategy = "long_short" if strategy == "long_short" else "long_only"
    raw_weights: dict[str, float] = {}

    if clean_strategy == "long_short":
        for sym in cleaned:
            score = float(analyses[sym]["consensus"]["score"])
            raw_weights[sym] = score / vols[sym]
        gross = sum(abs(w) for w in raw_weights.values()) or 1.0
        weights = {sym: round(raw_weights[sym] / gross, 4) for sym in cleaned}
    else:
        bulls = [s for s in cleaned if float(analyses[s]["consensus"]["score"]) > 0]
        if bulls:
            for sym in cleaned:
                score = float(analyses[sym]["consensus"]["score"])
                raw_weights[sym] = (score / vols[sym]) if score > 0 else 0.0
        else:
            # All bearish fallback: defensive least-bearish risk parity
            for sym in cleaned:
                score = float(analyses[sym]["consensus"]["score"])
                raw_weights[sym] = max(0.05, 1.0 + score) / vols[sym]
        total_w = sum(raw_weights.values()) or 1.0
        weights = {sym: round(raw_weights[sym] / total_w, 4) for sym in cleaned}

    cov, corr = _compute_cov_matrix(cleaned, returns_by_ticker, vols)
    w_vec = [weights[s] for s in cleaned]

    port_return = sum(w_vec[i] * ann_returns[cleaned[i]] for i in range(len(cleaned)))
    port_var = 0.0
    for i in range(len(cleaned)):
        for j in range(len(cleaned)):
            port_var += w_vec[i] * w_vec[j] * cov[i][j]
    port_vol = math.sqrt(max(0.0, port_var))
    port_sharpe = (port_return - 0.04) / port_vol if port_vol > 1e-9 else 0.0

    allocations = [
        {
            "ticker": sym,
            "weight": weights[sym],
            "weight_pct": round(weights[sym] * 100.0, 2),
            "side": "LONG" if weights[sym] > 0 else ("SHORT" if weights[sym] < 0 else "HOLD"),
            "recommendation": analyses[sym]["consensus"]["recommendation"],
            "consensus_score": analyses[sym]["consensus"]["score"],
            "annualized_return_pct": round(ann_returns[sym] * 100.0, 2),
            "annualized_volatility_pct": round(vols[sym] * 100.0, 2),
            "document_name": analyses[sym]["document_name"],
        }
        for sym in cleaned
    ]
    allocations.sort(key=lambda a: abs(a["weight"]), reverse=True)

    return {
        "strategy": clean_strategy,
        "tickers": cleaned,
        "allocations": allocations,
        "portfolio_metrics": {
            "expected_annual_return_pct": round(port_return * 100.0, 2),
            "annualized_volatility_pct": round(port_vol * 100.0, 2),
            "sharpe_ratio": round(port_sharpe, 3),
            "gross_exposure_pct": round(sum(abs(w) for w in w_vec) * 100.0, 2),
            "net_exposure_pct": round(sum(w_vec) * 100.0, 2),
        },
        "correlation_matrix": corr,
    }

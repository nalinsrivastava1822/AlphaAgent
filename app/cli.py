from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.agents import run_multi_agent_analysis
from app.config import find_company_filing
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
        choices=["long_only", "long_short"],
        default="long_only",
        help="Portfolio weighting strategy when using --portfolio",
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

    if args.portfolio:
        port = construct_alpha_portfolio(
            tickers=args.portfolio,
            strategy=args.strategy,
            allow_live_data=not args.offline,
            llm_provider=args.provider,
        )
        if args.json:
            print(json.dumps(port, indent=2))
            return
        m = port["portfolio_metrics"]
        print(f"=== AlphaConsensus Portfolio ({port['strategy']}) ===")
        print(
            f"Expected Return: {m['expected_annual_return_pct']:+.2f}% | "
            f"Volatility: {m['annualized_volatility_pct']:.2f}% | Sharpe: {m['sharpe_ratio']:.3f}"
        )
        print("\n--- Target Allocations ---")
        for a in port["allocations"]:
            print(
                f"  {a['ticker']:<14} {a['side']:<5} {a['weight_pct']:>6.2f}%  "
                f"({a['recommendation']} {a['consensus_score']:+.4f})"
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
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    c = result["consensus"]
    print(f"=== AlphaConsensus Report: {result['ticker']} ({result['engine_mode']}) ===")
    print(f"Data Source : {result['data_source']}")
    print(f"Decision    : {c['recommendation']} ({c['conviction_pct']}% conviction)")
    print(f"Signal      : {c['signal']}")
    print(f"Rationale   : {c['rationale']}\n")

    print("--- Analyst Scores (Post-Debate) ---")
    for a in result["analysts"]:
        print(f"  {a['title']:<20} {a['post_debate_stance']:<4} {a['post_debate_score']:+.4f} (weight {a['weight']:.2f})")

    print("\n--- Moderator Synthesis ---")
    print(result["debate"]["moderator_summary"])


if __name__ == "__main__":
    main()

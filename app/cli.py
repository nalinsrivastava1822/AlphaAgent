from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.agents import run_multi_agent_analysis
from app.config import find_company_filing
from app.market import fetch_market_snapshot
from app.rag import SemanticRAGIndex


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AlphaConsensus — Multi-Agent Equity Research & Debate CLI"
    )
    parser.add_argument("--stock", required=True, help="Ticker symbol (e.g., AAPL, RELIANCE.NS)")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional path to research PDF/TXT")
    parser.add_argument(
        "--provider",
        choices=["auto", "local", "gemini", "openai"],
        default="auto",
        help="LLM enrichment provider (defaults to auto with deterministic fallback)",
    )
    parser.add_argument("--offline", action="store_true", help="Use deterministic fallback market data")
    parser.add_argument("--json", action="store_true", help="Output full JSON result")
    args = parser.parse_args()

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

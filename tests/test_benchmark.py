from __future__ import annotations

from pathlib import Path

from app.agents import run_multi_agent_analysis
from app.config import COMPANY_ASSETS_DIR
from app.market import fetch_market_snapshot
from app.rag import SemanticRAGIndex
from app.storage import get_connection, init_db, load_cached_chunks


def test_rag_retrieval_benchmark_on_corporate_filings(tmp_path: Path) -> None:
    """Verify high-accuracy semantic RAG retrieval across real corporate PDFs + SQLite caching."""
    conn = get_connection(tmp_path / "rag_bench.db")
    init_db(conn)

    cases = [
        ("AAPL", "net sales services products gross margin", ("sales", "margin", "services", "products")),
        ("MSFT", "intelligent cloud azure revenue operating income", ("cloud", "azure", "revenue", "income")),
        ("GOOGL", "alphabet google services cloud operating income", ("google", "cloud", "revenue", "income")),
        ("RELIANCE.NS", "jio digital services retail ebitda revenue", ("jio", "retail", "ebitda", "revenue")),
    ]

    hits_passed = 0
    for ticker, query, expected_terms in cases:
        pdf_path = COMPANY_ASSETS_DIR / ticker / f"{ticker}.pdf"
        rag = SemanticRAGIndex.from_file_cached(pdf_path, conn=conn, doc_id=pdf_path.name)
        passages = rag.retrieve_mmr(query, top_k=4)
        combined = " ".join(p["text"].lower() for p in passages)
        if any(term in combined for term in expected_terms):
            hits_passed += 1

    # Re-reading from SQLite cache must be non-empty
    cached_rows = conn.execute("SELECT COUNT(*) AS cnt FROM document_chunks").fetchone()["cnt"]
    assert cached_rows > 0
    conn.close()

    recall_pct = (hits_passed / len(cases)) * 100.0
    assert recall_pct == 100.0


def test_cross_ticker_agent_consistency_benchmark() -> None:
    """Verify all 6 meta/analyst invariants across multiple tickers."""
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA", "RELIANCE.NS", "TSLA"]
    passed = 0
    for sym in tickers:
        market = fetch_market_snapshot(sym, allow_live=False)
        rag = SemanticRAGIndex.from_ticker_fallback(sym)
        res = run_multi_agent_analysis(sym, market=market, rag_index=rag, llm_provider="local")
        valid = (
            len(res["analysts"]) == 4
            and len(res["debate"]["turns"]) == 12
            and -1.0 < res["consensus"]["score"] < 1.0
            and res["consensus"]["score"] != 0.0
            and res["market_snapshot"]["technicals"]["bb_upper"] >= res["market_snapshot"]["technicals"]["bb_lower"]
            and res["market_snapshot"]["valuation"]["sortino_ratio"] is not None
        )
        if valid:
            passed += 1

    assert passed == len(tickers)

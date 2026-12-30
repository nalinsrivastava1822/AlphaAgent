from __future__ import annotations

from pathlib import Path

from app.agents import run_multi_agent_analysis
from app.market import compute_technical_indicators, compute_valuation_metrics, fetch_market_snapshot
from app.rag import SemanticRAGIndex, chunk_pages


def test_rag_mmr_retrieval_and_chunking() -> None:
    pages = [
        (
            1,
            "Revenue grew 22% year over year driven by cloud subscriptions and recurring software margins. "
            "Operating cash flow reached $18 billion with net cash exceeding total debt. "
            "Supply chain constraints and foreign exchange headwinds remain moderate risks.",
        ),
        (
            2,
            "Capital expenditures expanded to fund AI infrastructure capacity across North America and Europe. "
            "Management raised full-year operating margin guidance by 150 basis points.",
        ),
    ]
    chunks = chunk_pages("sample_10k.pdf", pages, target_chars=180, overlap_chars=30)
    assert len(chunks) >= 2

    index = SemanticRAGIndex(chunks)
    hits = index.retrieve_mmr("revenue cloud margin cash flow guidance", top_k=3)
    assert len(hits) >= 2
    assert hits[0]["doc_id"] == "sample_10k.pdf"
    assert hits[0]["score"] > 0


def test_technical_and_valuation_indicators() -> None:
    closes = [100.0 + i * 0.6 for i in range(60)]
    tech = compute_technical_indicators(closes)
    val = compute_valuation_metrics(closes)

    assert tech["last_close"] > tech["sma20"] > tech["sma50"]
    assert tech["ema20"] > tech["ema50"]
    assert tech["rsi14"] > 70
    assert tech["trend"] == "BULLISH"
    assert val["annualized_return"] > 0
    assert val["max_drawdown"] == 0.0


def test_multi_agent_debate_and_nonzero_consensus(tmp_path: Path) -> None:
    note = tmp_path / "memo.txt"
    note.write_text(
        "Strong revenue growth and record profit margins offset competitive risks. "
        "Cash generation supports expansion.",
        encoding="utf-8",
    )
    rag = SemanticRAGIndex.from_file(note)
    market = fetch_market_snapshot("AAPL", allow_live=False)

    result = run_multi_agent_analysis("AAPL", market=market, rag_index=rag, llm_provider="local")
    assert result["engine_mode"] == "deterministic"
    assert len(result["analysts"]) == 4

    # Each analyst spoke across all 3 debate rounds (Opening, Challenge, Final Calibration)
    turns = result["debate"]["turns"]
    assert len(turns) == 12
    assert [t["round"] for t in turns] == [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]

    score = result["consensus"]["score"]
    assert -1.0 < score < 1.0
    assert score != 0.0
    assert result["consensus"]["recommendation"] in ("BUY", "HOLD", "SELL")

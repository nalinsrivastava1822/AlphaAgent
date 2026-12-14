from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.portfolio import construct_alpha_portfolio


def test_portfolio_construction_long_only_and_long_short() -> None:
    tickers = ["AAPL", "MSFT", "GOOGL", "TSLA"]

    lo = construct_alpha_portfolio(tickers, strategy="long_only", allow_live_data=False)
    assert lo["strategy"] == "long_only"
    assert len(lo["allocations"]) == 4
    assert abs(lo["portfolio_metrics"]["net_exposure_pct"] - 100.0) <= 0.2

    ls = construct_alpha_portfolio(tickers, strategy="long_short", allow_live_data=False)
    assert ls["strategy"] == "long_short"
    assert abs(ls["portfolio_metrics"]["gross_exposure_pct"] - 100.0) <= 0.2
    corr = ls["correlation_matrix"]
    assert len(corr) == 4 and corr[0][0] == 1.0 and corr[0][1] == corr[1][0]


def test_sse_stream_portfolio_endpoint_and_markdown_export(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "port_test.db", uploads_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        # SSE streaming analysis
        sse = client.get("/api/analyze/stream?ticker=AAPL&llm_provider=local&allow_live_data=false")
        assert sse.status_code == 200
        assert "event: progress" in sse.text
        assert "event: complete" in sse.text

        # Markdown memo export from saved history
        hist = client.get("/api/history").json()["analyses"]
        assert len(hist) == 1
        memo = client.get(f"/api/history/{hist[0]['id']}/export.md")
        assert memo.status_code == 200
        assert "# Investment Committee Memo — AAPL" in memo.text
        assert "## 3-Round Structured Debate" in memo.text

        # Portfolio API endpoint
        port_res = client.post(
            "/api/portfolio",
            json={
                "tickers": ["AAPL", "MSFT", "RELIANCE.NS"],
                "strategy": "long_only",
                "llm_provider": "local",
                "allow_live_data": False,
            },
        )
        assert port_res.status_code == 200
        assert len(port_res.json()["allocations"]) == 3

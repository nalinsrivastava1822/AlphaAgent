from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_upload_analyze_and_history_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "test_alpha.db",
        uploads_dir=tmp_path / "uploads",
    )
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert home.headers["x-content-type-options"] == "nosniff"
        assert home.headers["x-frame-options"] == "DENY"

        assert client.get("/api/health").json() == {"status": "ok"}
        assert "AAPL" in client.get("/api/tickers").json()["tickers"]
        assert client.get("/api/paper").status_code == 200

        # Auto-match official corporate filing in company_assets/AAPL/AAPL.pdf
        auto_res = client.post(
            "/api/analyze",
            json={"ticker": "AAPL", "llm_provider": "local", "allow_live_data": False},
        )
        assert auto_res.status_code == 200
        assert auto_res.json()["document_name"] == "AAPL.pdf (Official Filing)"

        # Invalid extension rejected
        bad_up = client.post(
            "/api/upload-pdf",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_up.status_code == 400

        # Valid research document upload
        good_up = client.post(
            "/api/upload-pdf",
            data={"ticker_hint": "RELIANCE.NS"},
            files={
                "file": (
                    "reliance_note.txt",
                    b"Strong EBITDA expansion in digital services and retail with solid operating cash flow.",
                    "text/plain",
                )
            },
        )
        assert good_up.status_code == 201
        doc_id = good_up.json()["document"]["id"]

        # Analyze using uploaded doc in deterministic offline mode
        res = client.post(
            "/api/analyze",
            json={
                "ticker": "RELIANCE.NS",
                "document_id": doc_id,
                "llm_provider": "local",
                "allow_live_data": False,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ticker"] == "RELIANCE.NS"
        assert body["document_name"] == "reliance_note.txt"
        assert body["consensus"]["score"] != 0.0
        assert len(body["debate"]["turns"]) == 12
        assert body["backtest"]["observations"] > 0

        # Dedicated backtest endpoint
        bt_res = client.get("/api/backtest/AAPL?allow_live_data=false&horizon=5")
        assert bt_res.status_code == 200
        assert bt_res.json()["ticker"] == "AAPL"

        # History persistence check
        hist = client.get("/api/history").json()["analyses"]
        assert len(hist) == 2
        analysis_id = hist[0]["id"]

        loaded = client.get(f"/api/history/{analysis_id}")
        assert loaded.status_code == 200
        assert loaded.json()["consensus"]["signal"] == body["consensus"]["signal"]

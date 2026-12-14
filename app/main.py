from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agents import run_multi_agent_analysis
from app.backtest import run_walk_forward_backtest
from app.config import DEFAULT_TICKERS, PAPER_PATH, UPLOADS_DIR, find_company_filing, get_db_path
from app.market import fetch_market_snapshot
from app.portfolio import construct_alpha_portfolio
from app.rag import SemanticRAGIndex, chunk_pages, extract_pdf_pages
from app.storage import (
    get_analysis_by_id,
    get_connection,
    get_document_record,
    init_db,
    list_analyses,
    list_documents,
    save_analysis,
    save_document_record,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AnalyzeRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=20)
    document_id: str | None = None
    llm_provider: str = Field(default="auto")
    allow_live_data: bool = True


class PortfolioRequest(BaseModel):
    tickers: list[str] = Field(min_length=2, max_length=12)
    strategy: str = Field(default="long_only")
    llm_provider: str = Field(default="local")
    allow_live_data: bool = True


def _format_markdown_memo(item: dict[str, Any]) -> str:
    c = item["consensus"]
    tech = item["market_snapshot"]["technicals"]
    val = item["market_snapshot"]["valuation"]
    bt = item.get("backtest") or {}

    lines = [
        f"# Investment Committee Memo — {item['ticker']}",
        "",
        f"- **Recommendation:** `{c['recommendation']}` ({c['conviction_pct']}% conviction)",
        f"- **Signal:** `{c['signal']}`",
        f"- **Engine:** {item['engine_mode']} | **Data:** {item['data_source']} | **Document:** {item.get('document_name') or 'Built-in Brief'}",
        "",
        "## Executive Rationale",
        c["rationale"],
        "",
        "## Analyst Breakdown (Post-Debate)",
        "| Agent | Stance | Score | Weight |",
        "|---|---|---:|---:|",
    ]
    for a in item.get("analysts", []):
        lines.append(
            f"| {a['title']} | {a['post_debate_stance']} | {a['post_debate_score']:+.4f} | {a['weight']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Technical & Valuation Snapshot",
            f"- **Last Close:** ${tech['last_close']:.2f} ({tech['trend']})",
            f"- **SMA20 / SMA50:** ${tech['sma20']:.2f} / ${tech['sma50']:.2f} | **RSI(14):** {tech['rsi14']:.1f} | **MACD Hist:** {tech['macd_histogram']:+.3f}",
            f"- **Bollinger Bands:** ${tech['bb_lower']:.2f} – ${tech['bb_upper']:.2f} | **ATR(14):** ${tech['atr14']:.2f}",
            f"- **Annualized Return / Vol:** {val['annualized_return']*100:.1f}% / {val['annualized_volatility']*100:.1f}% | **Sharpe:** {val['sharpe_ratio']:.2f} | **Sortino:** {val.get('sortino_ratio', 0):.2f} | **95% VaR:** {val.get('var_95', 0)*100:.2f}%",
            f"- **Walk-Forward Backtest (5d):** Hit Rate {bt.get('hit_rate_pct', 0):.1f}% across {bt.get('observations', 0)} windows (Strategy {bt.get('strategy_return_pct', 0):.2f}% vs Buy & Hold {bt.get('buy_hold_return_pct', 0):.2f}%)",
            "",
            "## 3-Round Structured Debate",
            f"**Moderator Summary:** {item['debate']['moderator_summary']}",
            "",
        ]
    )
    for t in item["debate"]["turns"]:
        lines.append(f"- **Round {t['round']} · {t['speaker']} ({t['stance']} {t['score']:+.2f}):** {t['message']}")
    return "\n".join(lines) + "\n"


def create_app(db_path: Path | None = None, uploads_dir: Path | None = None) -> FastAPI:
    resolved_db = db_path or get_db_path()
    resolved_uploads = uploads_dir or UPLOADS_DIR
    resolved_uploads.mkdir(parents=True, exist_ok=True)

    conn = get_connection(resolved_db)
    init_db(conn)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            conn.close()

    app = FastAPI(
        title="AlphaConsensus — Multi-Agent Equity Research & Debate",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data:; "
            "object-src 'none'; "
            "base-uri 'none'; "
            "frame-ancestors 'none'; "
            "form-action 'self'"
        )
        return response

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/tickers")
    async def tickers() -> dict[str, list[str]]:
        return {"tickers": list(DEFAULT_TICKERS)}

    @app.get("/api/paper", include_in_schema=False)
    async def serve_paper() -> FileResponse:
        if not PAPER_PATH.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reference paper not found.")
        return FileResponse(PAPER_PATH, media_type="application/pdf", filename="AlphaAgents_Paper.pdf")

    @app.post("/api/upload-pdf", status_code=status.HTTP_201_CREATED)
    async def upload_document(
        file: UploadFile = File(...),
        ticker_hint: str | None = Form(default=None),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "document.pdf").name
        ext = Path(filename).suffix.lower()
        if ext not in {".pdf", ".txt", ".md"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only .pdf, .txt, and .md research files are supported.",
            )

        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File must be non-empty and under 15 MB.",
            )

        doc_id = uuid.uuid4().hex[:12]
        saved_path = resolved_uploads / f"{doc_id}{ext}"
        saved_path.write_bytes(raw_bytes)

        try:
            pages = extract_pdf_pages(saved_path)
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not parse document: {exc}",
            ) from exc

        if not pages:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Document contained no extractable text.",
            )

        chunks = chunk_pages(filename, pages)
        record = save_document_record(
            conn=conn,
            doc_id=doc_id,
            filename=filename,
            ticker_hint=ticker_hint.strip().upper() if ticker_hint else None,
            page_count=len(pages),
            chunk_count=len(chunks),
            file_path=str(saved_path),
        )
        return {"document": record}

    @app.get("/api/documents")
    async def get_documents() -> dict[str, Any]:
        return {"documents": list_documents(conn)}

    @app.post("/api/analyze")
    async def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
        clean_ticker = payload.ticker.strip().upper()
        if not clean_ticker.replace(".", "").replace("-", "").isalnum():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Ticker must contain only letters, numbers, '.' or '-'.",
            )

        rag_index: SemanticRAGIndex
        doc_meta: dict[str, Any] | None = None
        resolved_doc_name: str | None = None
        if payload.document_id:
            doc_meta = get_document_record(conn, payload.document_id)
            if doc_meta is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Uploaded document not found.",
                )
            rag_index = SemanticRAGIndex.from_file_cached(
                Path(doc_meta["file_path"]), conn=conn, doc_id=doc_meta["filename"]
            )
            resolved_doc_name = doc_meta["filename"]
        else:
            official_pdf = find_company_filing(clean_ticker)
            if official_pdf is not None:
                rag_index = SemanticRAGIndex.from_file_cached(
                    official_pdf, conn=conn, doc_id=official_pdf.name
                )
                resolved_doc_name = f"{official_pdf.name} (Official Filing)"
            else:
                rag_index = SemanticRAGIndex.from_ticker_fallback(clean_ticker)

        market = fetch_market_snapshot(clean_ticker, allow_live=payload.allow_live_data)
        result = run_multi_agent_analysis(
            ticker=clean_ticker,
            market=market,
            rag_index=rag_index,
            llm_provider=payload.llm_provider,
        )
        result["backtest"] = run_walk_forward_backtest(market["ohlcv"], clean_ticker)
        result["document_id"] = payload.document_id
        result["document_name"] = resolved_doc_name
        analysis_id = save_analysis(conn, result)
        result["id"] = analysis_id
        return result

    @app.get("/api/backtest/{ticker}")
    async def backtest_ticker(ticker: str, allow_live_data: bool = True, horizon: int = 5) -> dict[str, Any]:
        clean_ticker = ticker.strip().upper()
        if not clean_ticker.replace(".", "").replace("-", "").isalnum():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Ticker must contain only letters, numbers, '.' or '-'.",
            )
        market = fetch_market_snapshot(clean_ticker, allow_live=allow_live_data)
        return run_walk_forward_backtest(
            market["ohlcv"], clean_ticker, horizon=max(1, min(horizon, 20))
        )

    @app.get("/api/history")
    async def history(limit: int = 20) -> dict[str, Any]:
        return {"analyses": list_analyses(conn, limit=max(1, min(limit, 100)))}

    @app.get("/api/history/{analysis_id}")
    async def history_item(analysis_id: int) -> JSONResponse:
        item = get_analysis_by_id(conn, analysis_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
        return JSONResponse(content=item)

    @app.get("/api/history/{analysis_id}/export.md")
    async def export_history_markdown(analysis_id: int) -> PlainTextResponse:
        item = get_analysis_by_id(conn, analysis_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
        md = _format_markdown_memo(item)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{item["ticker"]}_memo_{analysis_id}.md"'},
        )

    @app.get("/api/analyze/stream")
    async def analyze_stream(
        ticker: str,
        document_id: str | None = None,
        llm_provider: str = "auto",
        allow_live_data: bool = True,
    ) -> StreamingResponse:
        clean_ticker = ticker.strip().upper()
        if not clean_ticker.replace(".", "").replace("-", "").isalnum():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Ticker must contain only letters, numbers, '.' or '-'.",
            )

        async def event_generator():
            def _sse(event: str, data: dict[str, Any]) -> str:
                return f"event: {event}\ndata: {json.dumps(data)}\n\n"

            yield _sse("progress", {"stage": "rag", "message": f"Indexing filings for {clean_ticker}…"})
            await asyncio.sleep(0)

            doc_meta: dict[str, Any] | None = None
            resolved_doc_name: str | None = None
            if document_id:
                doc_meta = get_document_record(conn, document_id)
                if doc_meta is None:
                    yield _sse("error", {"detail": "Uploaded document not found."})
                    return
                rag_index = SemanticRAGIndex.from_file_cached(
                    Path(doc_meta["file_path"]), conn=conn, doc_id=doc_meta["filename"]
                )
                resolved_doc_name = doc_meta["filename"]
            else:
                official_pdf = find_company_filing(clean_ticker)
                if official_pdf is not None:
                    rag_index = SemanticRAGIndex.from_file_cached(
                        official_pdf, conn=conn, doc_id=official_pdf.name
                    )
                    resolved_doc_name = f"{official_pdf.name} (Official Filing)"
                else:
                    rag_index = SemanticRAGIndex.from_ticker_fallback(clean_ticker)

            yield _sse("progress", {"stage": "market", "message": f"Computing technical, valuation & sentiment signals…"})
            await asyncio.sleep(0)
            market = fetch_market_snapshot(clean_ticker, allow_live=allow_live_data)

            yield _sse("progress", {"stage": "debate", "message": "Running 4 analysts & 3-round Moderator debate…"})
            await asyncio.sleep(0)
            result = run_multi_agent_analysis(
                ticker=clean_ticker,
                market=market,
                rag_index=rag_index,
                llm_provider=llm_provider,
            )
            result["backtest"] = run_walk_forward_backtest(market["ohlcv"], clean_ticker)
            result["document_id"] = document_id
            result["document_name"] = resolved_doc_name
            analysis_id = save_analysis(conn, result)
            result["id"] = analysis_id

            yield _sse("complete", result)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/api/portfolio")
    async def build_portfolio(payload: PortfolioRequest) -> dict[str, Any]:
        try:
            return construct_alpha_portfolio(
                tickers=payload.tickers,
                conn=conn,
                strategy=payload.strategy,
                allow_live_data=payload.allow_live_data,
                llm_provider=payload.llm_provider,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()

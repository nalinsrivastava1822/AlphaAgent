from __future__ import annotations

import asyncio
import json
import re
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
from app.config import (
    DEFAULT_COST_BPS,
    DEFAULT_HOLD_DEADBAND,
    DEFAULT_TICKERS,
    PAPER_PATH,
    RISK_PROFILE_ALIASES,
    UPLOADS_DIR,
    find_company_filing,
    get_db_path,
    normalize_risk_profile,
)
from app.market import currency_symbol, fetch_market_snapshot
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
ALLOWED_UPLOAD_MIMES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/octet-stream",
    "",
}


def _validate_risk_profile(profile: str) -> str:
    key = normalize_risk_profile(profile)
    if key is None:
        accepted = ", ".join(sorted(RISK_PROFILE_ALIASES.keys()))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"risk_profile must be one of: {accepted}.",
        )
    return key


def _sanitize_filename(name: str) -> str:
    base = Path(name or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned[:120] or "document.pdf"


def _validate_upload_bytes(ext: str, raw_bytes: bytes) -> None:
    if ext == ".pdf":
        if not raw_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded .pdf file failed PDF magic-byte validation (%PDF- header missing).",
            )
    else:
        if b"\x00" in raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Text/Markdown uploads cannot contain binary NUL bytes.",
            )
        try:
            raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Text/Markdown uploads must be valid UTF-8.",
            ) from exc


class AnalyzeRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=20)
    document_id: str | None = None
    llm_provider: str = Field(default="auto")
    risk_profile: str = Field(default="risk_neutral")
    hold_deadband: float = Field(default=DEFAULT_HOLD_DEADBAND, ge=0.0, le=0.5)
    allow_live_data: bool = True


class PortfolioRequest(BaseModel):
    tickers: list[str] = Field(min_length=2, max_length=12)
    strategy: str = Field(default="long_only")
    risk_profile: str = Field(default="risk_neutral")
    llm_provider: str = Field(default="local")
    allow_live_data: bool = True


def _format_markdown_memo(item: dict[str, Any]) -> str:
    c = item["consensus"]
    tech = item["market_snapshot"]["technicals"]
    val = item["market_snapshot"]["valuation"]
    bt = item.get("backtest") or {}
    rag_eval = item.get("rag_eval") or {}
    debate = item.get("debate") or {}
    risk = item.get("risk_assessment") or {}
    cur = currency_symbol(item["ticker"])
    profile_label = item.get("risk_profile_label") or item.get("risk_profile") or "Risk-Neutral"

    lines = [
        f"# Investment Committee Memo — {item['ticker']}",
        "",
        f"- **Recommendation:** `{c['recommendation']}` ({c['conviction_pct']}% conviction; deadband {c.get('hold_deadband', DEFAULT_HOLD_DEADBAND):.2f})",
        f"- **Signal:** `{c['signal']}` | **Risk Profile:** {profile_label}",
        f"- **Abstain Flag:** {'YES — ' + str(c.get('abstention_reason')) if c.get('abstain') else 'NO'}",
        f"- **Committee Agreement:** {debate.get('agreement_pct', c.get('agreement_pct', 0))}% (σ={debate.get('disagreement_std', c.get('disagreement_std', 0))}, {debate.get('consensus_stability', c.get('consensus_stability', 'N/A'))})",
        f"- **Engine:** {item['engine_mode']} | **Data:** {item['data_source']} | **Document:** {item.get('document_name') or 'Built-in Brief'}",
        "",
    ]
    if item.get("warnings"):
        lines.append("## Warnings")
        for w in item["warnings"]:
            lines.append(f"- {w}")
        lines.append("")

    lines.extend([
        "## Executive Rationale",
        c["rationale"],
        "",
        "## Analyst Breakdown (Pre → Post Debate)",
        "| Agent | Stance | Pre-Debate | Post-Debate | Shift (Δ) | Weight | Confidence |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for a in item.get("analysts", []):
        pre = float(a.get("pre_debate_score", a.get("score", 0.0)))
        post = float(a.get("post_debate_score", pre))
        delta = float(a.get("conviction_delta", post - pre))
        conf = float(a.get("confidence", 0.5))
        lines.append(
            f"| {a['title']} | {a['post_debate_stance']} | {pre:+.4f} | {post:+.4f} | {delta:+.4f} | {a['weight']:.2f} | {conf:.2f} |"
        )

    if risk:
        lines.extend([
            "",
            "## Independent Risk Gate",
            f"- **Risk Level:** `{risk.get('risk_level')}` (Score {risk.get('risk_score_100')}/100)",
            f"- **Max Position Cap:** {risk.get('max_position_pct')}% | **Drawdown Breach:** {risk.get('drawdown_breach')}",
            f"- **Ann. Vol:** {risk.get('annualized_volatility_pct')}% | **95% Daily VaR:** {risk.get('var_95_pct')}% | **Max DD:** {risk.get('max_drawdown_pct')}%",
        ])

    if rag_eval:
        fm = rag_eval.get("filing_metadata") or {}
        lines.extend([
            "",
            "## Hybrid RAG Evaluation",
            f"- **Method:** `{rag_eval.get('retrieval_method', 'bm25_tfidf_rrf_mmr')}`",
            f"- **Relevance:** {rag_eval.get('relevance_score', 0):.3f} | **Diversity:** {rag_eval.get('diversity_score', 0):.3f} | **Faithfulness:** {rag_eval.get('faithfulness_score', 0):.3f}",
            f"- **Citations Verified:** {rag_eval.get('citation_uids_verified', 0)}/{rag_eval.get('citation_uids_total', 0)} | **Table Chunks:** {fm.get('table_chunks_count', 0)} | **Noise Damped:** {rag_eval.get('noise_filtered_count', 0)}/{rag_eval.get('total_chunks', 0)}",
            f"- **Filing Date:** {fm.get('filing_date') or 'Unknown'} | **Stale (>120d):** {fm.get('is_stale', False)}",
        ])

    lines.extend([
        "",
        "## Technical, Valuation & Point-in-Time Backtest",
        f"- **Last Close:** {cur}{tech['last_close']:.2f} ({tech['trend']})",
        f"- **SMA20 / SMA50:** {cur}{tech['sma20']:.2f} / {cur}{tech['sma50']:.2f} | **RSI(14):** {tech['rsi14']:.1f} | **MACD Hist:** {tech['macd_histogram']:+.3f}",
        f"- **Bollinger Bands:** {cur}{tech['bb_lower']:.2f} – {cur}{tech['bb_upper']:.2f} | **ATR(14):** {cur}{tech['atr14']:.2f}",
        f"- **Annualized Return / Vol:** {val['annualized_return']*100:.1f}% / {val['annualized_volatility']*100:.1f}% | **Sharpe:** {val['sharpe_ratio']:.2f} | **Sortino:** {val.get('sortino_ratio', 0):.2f} | **95% VaR:** {val.get('var_95', 0)*100:.2f}%",
        f"- **PIT Backtest ({bt.get('horizon_days', 5)}d, {bt.get('cost_bps', DEFAULT_COST_BPS)} bps):** Hit Rate {bt.get('hit_rate_pct', 0):.1f}% ({bt.get('active_trades', 0)}/{bt.get('observations', 0)} active windows) | Net {bt.get('strategy_return_pct', 0):.2f}% vs B&H {bt.get('buy_hold_return_pct', 0):.2f}% vs {bt.get('benchmark_symbol', 'SPY')} {bt.get('benchmark_return_pct', 0):.2f}% | Turnover {bt.get('turnover_pct', 0):.1f}% | p={bt.get('bootstrap_p_value', 1.0):.3f}",
        "",
        "## 3-Round Structured Debate",
        f"**Moderator Summary:** {debate.get('moderator_summary', '')}",
        "",
    ])
    for t in debate.get("turns", []):
        ev = ", ".join(t.get("evidence_ids", [])[:3])
        lines.append(
            f"- **Round {t['round']} · {t['speaker']} ({t['stance']} {t['score']:+.2f}, conf {t.get('confidence', 0.5):.2f}):** {t['message']}"
            + (f" _(evidence: {ev})_" if ev else "")
        )
    return "\n".join(lines) + "\n"


def _load_rag_for_request(
    conn,
    clean_ticker: str,
    document_id: str | None,
) -> tuple[SemanticRAGIndex, str | None]:
    if document_id:
        doc_meta = get_document_record(conn, document_id)
        if doc_meta is None:
            raise FileNotFoundError("Uploaded document not found.")
        return (
            SemanticRAGIndex.from_file_cached(Path(doc_meta["file_path"]), conn=conn, doc_id=doc_meta["filename"]),
            doc_meta["filename"],
        )
    official_pdf = find_company_filing(clean_ticker)
    if official_pdf is not None:
        return (
            SemanticRAGIndex.from_file_cached(official_pdf, conn=conn, doc_id=official_pdf.name),
            f"{official_pdf.name} (Official Filing)",
        )
    return SemanticRAGIndex.from_ticker_fallback(clean_ticker), None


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
        version="2.0.0",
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
        filename = _sanitize_filename(file.filename or "document.pdf")
        ext = Path(filename).suffix.lower()
        if ext not in {".pdf", ".txt", ".md"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only .pdf, .txt, and .md research files are supported.",
            )
        if (file.content_type or "").split(";")[0].strip().lower() not in ALLOWED_UPLOAD_MIMES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported MIME type for research upload.",
            )

        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File must be non-empty and under 15 MB.",
            )
        _validate_upload_bytes(ext, raw_bytes)

        doc_id = uuid.uuid4().hex[:12]
        saved_path = resolved_uploads / f"{doc_id}{ext}"
        saved_path.write_bytes(raw_bytes)

        try:
            pages = await asyncio.to_thread(extract_pdf_pages, saved_path)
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

        chunks = await asyncio.to_thread(chunk_pages, filename, pages)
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
        profile_key = _validate_risk_profile(payload.risk_profile)

        try:
            rag_index, resolved_doc_name = await asyncio.to_thread(
                _load_rag_for_request, conn, clean_ticker, payload.document_id
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        market = await asyncio.to_thread(fetch_market_snapshot, clean_ticker, payload.allow_live_data)
        result = await asyncio.to_thread(
            run_multi_agent_analysis,
            clean_ticker,
            market,
            rag_index,
            payload.llm_provider,
            profile_key,
            payload.hold_deadband,
        )
        result["backtest"] = await asyncio.to_thread(
            run_walk_forward_backtest,
            market["ohlcv"],
            clean_ticker,
            50,
            5,
            DEFAULT_COST_BPS,
            payload.hold_deadband,
            payload.allow_live_data,
        )
        result["document_id"] = payload.document_id
        result["document_name"] = resolved_doc_name
        analysis_id = save_analysis(conn, result)
        result["id"] = analysis_id
        return result

    @app.get("/api/backtest/{ticker}")
    async def backtest_ticker(
        ticker: str,
        allow_live_data: bool = True,
        horizon: int = 5,
        cost_bps: float = DEFAULT_COST_BPS,
        hold_deadband: float = DEFAULT_HOLD_DEADBAND,
    ) -> dict[str, Any]:
        clean_ticker = ticker.strip().upper()
        if not clean_ticker.replace(".", "").replace("-", "").isalnum():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Ticker must contain only letters, numbers, '.' or '-'.",
            )
        market = await asyncio.to_thread(fetch_market_snapshot, clean_ticker, allow_live_data)
        return await asyncio.to_thread(
            run_walk_forward_backtest,
            market["ohlcv"],
            clean_ticker,
            50,
            max(1, min(horizon, 20)),
            max(0.0, min(cost_bps, 200.0)),
            max(0.0, min(hold_deadband, 0.5)),
            allow_live_data,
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
        risk_profile: str = "risk_neutral",
        hold_deadband: float = DEFAULT_HOLD_DEADBAND,
        allow_live_data: bool = True,
    ) -> StreamingResponse:
        clean_ticker = ticker.strip().upper()
        if not clean_ticker.replace(".", "").replace("-", "").isalnum():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Ticker must contain only letters, numbers, '.' or '-'.",
            )
        profile_key = _validate_risk_profile(risk_profile)
        deadband = max(0.0, min(0.5, float(hold_deadband)))

        async def event_generator():
            def _sse(event: str, data: dict[str, Any]) -> str:
                return f"event: {event}\ndata: {json.dumps(data)}\n\n"

            yield _sse("progress", {"stage": "rag", "message": f"Running Hybrid RRF RAG & table parsing for {clean_ticker}…"})
            try:
                rag_index, resolved_doc_name = await asyncio.to_thread(
                    _load_rag_for_request, conn, clean_ticker, document_id
                )
            except FileNotFoundError as exc:
                yield _sse("error", {"detail": str(exc)})
                return

            yield _sse("progress", {"stage": "market", "message": "Fetching multiples, technicals, risk & sentiment…"})
            market = await asyncio.to_thread(fetch_market_snapshot, clean_ticker, allow_live_data)

            yield _sse("progress", {"stage": "debate", "message": f"Running 4 analysts, Risk Gate & 3-round {profile_key} debate…"})
            result = await asyncio.to_thread(
                run_multi_agent_analysis,
                clean_ticker,
                market,
                rag_index,
                llm_provider,
                profile_key,
                deadband,
            )
            result["backtest"] = await asyncio.to_thread(
                run_walk_forward_backtest,
                market["ohlcv"],
                clean_ticker,
                50,
                5,
                DEFAULT_COST_BPS,
                deadband,
                allow_live_data,
            )
            result["document_id"] = document_id
            result["document_name"] = resolved_doc_name
            analysis_id = save_analysis(conn, result)
            result["id"] = analysis_id

            yield _sse("complete", result)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/api/portfolio")
    async def build_portfolio(payload: PortfolioRequest) -> dict[str, Any]:
        profile_key = _validate_risk_profile(payload.risk_profile)
        try:
            return await asyncio.to_thread(
                construct_alpha_portfolio,
                payload.tickers,
                conn,
                payload.strategy,
                payload.allow_live_data,
                payload.llm_provider,
                profile_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()

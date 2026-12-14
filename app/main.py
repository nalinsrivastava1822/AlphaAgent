from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agents import run_multi_agent_analysis
from app.config import DEFAULT_TICKERS, UPLOADS_DIR, get_db_path
from app.market import fetch_market_snapshot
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
        if payload.document_id:
            doc_meta = get_document_record(conn, payload.document_id)
            if doc_meta is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Uploaded document not found.",
                )
            rag_index = SemanticRAGIndex.from_file(Path(doc_meta["file_path"]), doc_id=doc_meta["filename"])
        else:
            rag_index = SemanticRAGIndex.from_ticker_fallback(clean_ticker)

        market = fetch_market_snapshot(clean_ticker, allow_live=payload.allow_live_data)
        result = run_multi_agent_analysis(
            ticker=clean_ticker,
            market=market,
            rag_index=rag_index,
            llm_provider=payload.llm_provider,
        )
        result["document_id"] = payload.document_id
        result["document_name"] = doc_meta["filename"] if doc_meta else None
        analysis_id = save_analysis(conn, result)
        result["id"] = analysis_id
        return result

    @app.get("/api/history")
    async def history(limit: int = 20) -> dict[str, Any]:
        return {"analyses": list_analyses(conn, limit=max(1, min(limit, 100)))}

    @app.get("/api/history/{analysis_id}")
    async def history_item(analysis_id: int) -> JSONResponse:
        item = get_analysis_by_id(conn, analysis_id)
        if item is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
        return JSONResponse(content=item)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


app = create_app()

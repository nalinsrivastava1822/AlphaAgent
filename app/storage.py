from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    ticker_hint TEXT,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    file_path TEXT NOT NULL,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    consensus_score REAL NOT NULL,
    engine_mode TEXT NOT NULL,
    document_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(id DESC);

CREATE TABLE IF NOT EXISTS document_chunks (
    cache_key TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (cache_key, chunk_index)
);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def save_document_record(
    conn: sqlite3.Connection,
    doc_id: str,
    filename: str,
    ticker_hint: str | None,
    page_count: int,
    chunk_count: int,
    file_path: str,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO documents (id, filename, ticker_hint, page_count, chunk_count, file_path, uploaded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (doc_id, filename, ticker_hint, page_count, chunk_count, file_path, now),
    )
    conn.commit()
    return {
        "id": doc_id,
        "filename": filename,
        "ticker_hint": ticker_hint,
        "page_count": page_count,
        "chunk_count": chunk_count,
        "uploaded_at": now,
    }


def get_document_record(conn: sqlite3.Connection, doc_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def list_documents(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT id, filename, ticker_hint, page_count, chunk_count, uploaded_at FROM documents ORDER BY uploaded_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def save_analysis(
    conn: sqlite3.Connection,
    result: dict[str, Any],
) -> int:
    now = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        """
        INSERT INTO analyses (ticker, recommendation, consensus_score, engine_mode, document_id, payload_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result["ticker"],
            result["consensus"]["recommendation"],
            result["consensus"]["score"],
            result["engine_mode"],
            result.get("document_id"),
            json.dumps(result),
            now,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_analyses(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, ticker, recommendation, consensus_score, engine_mode, document_id, created_at
        FROM analyses
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_analysis_by_id(conn: sqlite3.Connection, analysis_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if row is None:
        return None
    payload = json.loads(row["payload_json"])
    payload["id"] = int(row["id"])
    payload["created_at"] = row["created_at"]
    return payload


def load_cached_chunks(conn: sqlite3.Connection, cache_key: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT doc_id, page, chunk_index, text
        FROM document_chunks
        WHERE cache_key = ?
        ORDER BY chunk_index ASC
        """,
        (cache_key,),
    ).fetchall()
    return [dict(r) for r in rows]


def save_cached_chunks(
    conn: sqlite3.Connection,
    cache_key: str,
    chunks: list[tuple[str, int, int, str]],
) -> None:
    conn.executemany(
        """
        INSERT OR REPLACE INTO document_chunks (cache_key, doc_id, page, chunk_index, text)
        VALUES (?, ?, ?, ?, ?)
        """,
        [(cache_key, doc_id, page, idx, txt) for (doc_id, page, idx, txt) in chunks],
    )
    conn.commit()

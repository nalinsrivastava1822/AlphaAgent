from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.storage import load_cached_chunks, save_cached_chunks

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

FINANCIAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("sales", "turnover", "topline"),
    "profit": ("income", "earnings", "ebitda", "pat"),
    "earnings": ("profit", "income", "eps"),
    "margin": ("margins", "ebitda", "profitability"),
    "cash": ("liquidity", "fcf", "flow"),
    "debt": ("leverage", "borrowings", "liabilities"),
    "risk": ("risks", "headwind", "headwinds", "uncertainty"),
    "guidance": ("outlook", "forecast", "expectations"),
}

DEFAULT_FINANCIAL_KB: dict[str, list[str]] = {
    "AAPL": [
        "Services revenue reached an all-time quarterly high with gross margin above 70%, offsetting cyclical hardware seasonality.",
        "Operating cash flow exceeded $110B annually, supporting continued share repurchases and a net-cash balance sheet trajectory.",
        "Key risks include regulatory scrutiny on App Store fees, China smartphone competition, and tariff exposure on hardware assembly.",
    ],
    "MSFT": [
        "Intelligent Cloud segment grew strongly led by Azure AI services adoption and enterprise Microsoft 365 seat expansion.",
        "Capital expenditures rose significantly to expand AI data-center capacity, pressuring near-term free cash flow margins.",
        "Operating margins remain resilient above 42% supported by recurring enterprise software contracts.",
    ],
    "NVDA": [
        "Data Center compute and networking revenue expanded rapidly on hyperscaler demand for accelerated AI training and inference.",
        "Gross margins stay elevated above 72%, though customer concentration among top cloud providers poses cyclicality risk.",
        "Export controls and next-generation architecture transition timelines remain key execution watchpoints.",
    ],
    "RELIANCE.NS": [
        "Consolidated EBITDA grew across digital services (Jio) and organized retail expansion while O2C refining margins remained range-bound.",
        "Net debt-to-EBITDA improved alongside strong operating cash generation, though elevated capex continues in new energy and 5G.",
        "Retail store footprint expansion and telecom ARPU improvement are primary multi-year earnings drivers.",
    ],
}


@dataclass
class DocumentChunk:
    doc_id: str
    page: int
    chunk_index: int
    text: str


def extract_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract text per page from a PDF or plain-text research file."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(1, content)] if content else []

    reader = PdfReader(str(file_path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append((idx, txt))
    return pages


def chunk_pages(
    doc_id: str,
    pages: list[tuple[int, str]],
    target_chars: int = 700,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Split extracted pages into semantic sentence-aware overlapping chunks."""
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for page_num, page_text in pages:
        normalized = re.sub(r"\s+", " ", page_text).strip()
        if not normalized:
            continue

        sentences = re.split(r"(?<=[.!?])\s+", normalized)
        current = ""
        for sent in sentences:
            if len(current) + len(sent) + 1 <= target_chars:
                current = f"{current} {sent}".strip()
            else:
                if current:
                    chunks.append(
                        DocumentChunk(
                            doc_id=doc_id,
                            page=page_num,
                            chunk_index=chunk_idx,
                            text=current,
                        )
                    )
                    chunk_idx += 1
                    tail = current[-overlap_chars:] if len(current) > overlap_chars else current
                    current = f"{tail} {sent}".strip()
                else:
                    # Single very long sentence: slice cleanly
                    for start in range(0, len(sent), target_chars - overlap_chars):
                        piece = sent[start : start + target_chars]
                        chunks.append(
                            DocumentChunk(
                                doc_id=doc_id,
                                page=page_num,
                                chunk_index=chunk_idx,
                                text=piece,
                            )
                        )
                        chunk_idx += 1
                    current = ""

        if current:
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    page=page_num,
                    chunk_index=chunk_idx,
                    text=current,
                )
            )
            chunk_idx += 1

    return chunks


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _cosine_sim(c1: Counter[str], c2: Counter[str]) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    if not common:
        return 0.0
    dot = sum(c1[t] * c2[t] for t in common)
    norm1 = math.sqrt(sum(v * v for v in c1.values()))
    norm2 = math.sqrt(sum(v * v for v in c2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


class SemanticRAGIndex:
    """In-process BM25 + MMR retriever for financial research documents."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._doc_tokens = [_tokenize(c.text) for c in chunks]
        self._doc_counters = [Counter(toks) for toks in self._doc_tokens]
        self._avg_len = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )
        self._df: Counter[str] = Counter()
        for cnt in self._doc_counters:
            for term in cnt:
                self._df[term] += 1

    @classmethod
    def from_file(cls, file_path: Path, doc_id: str | None = None) -> "SemanticRAGIndex":
        pages = extract_pdf_pages(file_path)
        chunks = chunk_pages(doc_id or file_path.name, pages)
        return cls(chunks)

    @classmethod
    def from_file_cached(
        cls,
        file_path: Path,
        conn: sqlite3.Connection,
        doc_id: str | None = None,
    ) -> "SemanticRAGIndex":
        stat = file_path.stat()
        cache_key = hashlib.sha256(
            f"{file_path.resolve()}::{stat.st_size}::{stat.st_mtime_ns}".encode("utf-8")
        ).hexdigest()[:24]
        cached = load_cached_chunks(conn, cache_key)
        if cached:
            return cls(
                [
                    DocumentChunk(
                        doc_id=r["doc_id"],
                        page=int(r["page"]),
                        chunk_index=int(r["chunk_index"]),
                        text=r["text"],
                    )
                    for r in cached
                ]
            )
        resolved_doc = doc_id or file_path.name
        pages = extract_pdf_pages(file_path)
        chunks = chunk_pages(resolved_doc, pages)
        if chunks:
            save_cached_chunks(
                conn,
                cache_key,
                [(c.doc_id, c.page, c.chunk_index, c.text) for c in chunks],
            )
        return cls(chunks)

    @classmethod
    def from_ticker_fallback(cls, ticker: str) -> "SemanticRAGIndex":
        notes = DEFAULT_FINANCIAL_KB.get(
            ticker.upper(),
            [
                f"{ticker.upper()} maintains diversified revenue streams with disciplined operating expense control.",
                f"Balance sheet liquidity and capital allocation remain central to {ticker.upper()}'s medium-term valuation.",
                f"Macro interest rates, input costs, and sector competition represent ongoing risks for {ticker.upper()}.",
            ],
        )
        chunks = [
            DocumentChunk(doc_id=f"{ticker.upper()}_brief", page=1, chunk_index=i, text=txt)
            for i, txt in enumerate(notes)
        ]
        return cls(chunks)

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(self.chunks)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        scores: list[float] = []
        for idx, cnt in enumerate(self._doc_counters):
            doc_len = len(self._doc_tokens[idx]) or 1
            score = 0.0
            for q in query_tokens:
                tf = cnt.get(q, 0)
                if tf == 0:
                    continue
                df = self._df.get(q, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_len))
                score += idf * (tf * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def retrieve_mmr(
        self,
        query: str,
        top_k: int = 4,
        candidate_pool: int = 12,
        lambda_mult: float = 0.65,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant and diverse chunks using Maximal Marginal Relevance."""
        if not self.chunks:
            return []

        q_tokens = _tokenize(query)
        expanded: list[str] = list(q_tokens)
        for tok in q_tokens:
            expanded.extend(FINANCIAL_SYNONYMS.get(tok, ()))
        raw_scores = self._bm25_scores(expanded)
        max_score = max(raw_scores) if raw_scores else 0.0

        # If query has no lexical overlap, fall back to leading document chunks
        if max_score <= 0.0:
            selected_indices = list(range(min(top_k, len(self.chunks))))
            return [
                {
                    "doc_id": self.chunks[i].doc_id,
                    "page": self.chunks[i].page,
                    "chunk_index": self.chunks[i].chunk_index,
                    "score": 0.1,
                    "text": self.chunks[i].text,
                }
                for i in selected_indices
            ]

        norm_scores = [s / max_score for s in raw_scores]
        ranked_pool = sorted(
            range(len(self.chunks)), key=lambda i: norm_scores[i], reverse=True
        )[:candidate_pool]

        selected: list[int] = []
        remaining = list(ranked_pool)

        while remaining and len(selected) < top_k:
            best_idx = remaining[0]
            best_mmr = -1e9
            for idx in remaining:
                rel = norm_scores[idx]
                if not selected:
                    div = 0.0
                else:
                    div = max(
                        _cosine_sim(self._doc_counters[idx], self._doc_counters[s])
                        for s in selected
                    )
                mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * div
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)

        return [
            {
                "doc_id": self.chunks[i].doc_id,
                "page": self.chunks[i].page,
                "chunk_index": self.chunks[i].chunk_index,
                "score": round(norm_scores[i], 4),
                "text": self.chunks[i].text,
            }
            for i in selected
        ]


def extract_financial_highlights(chunks: list[DocumentChunk]) -> dict[str, list[str]]:
    """Extract structured financial statement cues (revenue, profit, cash, debt) from chunks."""
    patterns = {
        "revenue_cues": re.compile(r"[^.]*\b(?:revenue|sales|turnover)\b[^.]*\.", re.I),
        "profit_cues": re.compile(r"[^.]*\b(?:net income|net profit|ebitda|operating income|eps)\b[^.]*\.", re.I),
        "cash_debt_cues": re.compile(r"[^.]*\b(?:cash flow|free cash|net cash|total debt|net debt)\b[^.]*\.", re.I),
    }
    highlights: dict[str, list[str]] = {k: [] for k in patterns}
    for ch in chunks:
        for key, pat in patterns.items():
            if len(highlights[key]) >= 2:
                continue
            for m in pat.findall(ch.text):
                cleaned = m.strip()
                if 25 <= len(cleaned) <= 220 and cleaned not in highlights[key]:
                    highlights[key].append(cleaned)
                    if len(highlights[key]) >= 2:
                        break
    return highlights

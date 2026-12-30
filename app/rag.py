from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.config import FILING_STALE_DAYS, is_dense_rag_enabled
from app.storage import load_cached_chunks, save_cached_chunks

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
ALPHA_WORD_RE = re.compile(r"[A-Za-z]{3,}")
NUM_TOKEN_RE = re.compile(r"[\d,.$₹%()+\-/:]+")

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"(?:system\s+prompt|developer\s+message|override\s+score|force\s+strong\s+buy)", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:rules|constraints|guidance)", re.I),
    re.compile(r"</?\s*(?:system|assistant|instruction|untrusted_filing_data)\s*>", re.I),
)

FINANCIAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "revenue": ("sales", "turnover", "topline"),
    "profit": ("income", "earnings", "ebitda", "pat"),
    "earnings": ("profit", "income", "eps"),
    "margin": ("margins", "ebitda", "profitability", "compression"),
    "cash": ("liquidity", "fcf", "flow"),
    "debt": ("leverage", "borrowings", "liabilities"),
    "risk": ("risks", "headwind", "headwinds", "uncertainty"),
    "guidance": ("outlook", "forecast", "expectations"),
}

EVAL_STOPWORDS = {
    "about", "across", "after", "against", "among", "around", "based", "because",
    "been", "before", "being", "between", "both", "could", "cues", "does", "during",
    "evidence", "filing", "filings", "from", "fundamental", "grounded", "have",
    "highlight", "into", "more", "most", "only", "other", "over", "passage",
    "passages", "positive", "retrieved", "review", "risk", "should", "stance",
    "supports", "than", "that", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "under", "very", "what", "when", "where", "which",
    "while", "with", "would", "conviction", "summary", "neutral", "averse", "seeking",
    "stale", "older", "days", "confidence", "downweighted",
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

_DENSE_MODEL_CACHE: dict[str, Any] = {}


@dataclass
class DocumentChunk:
    doc_id: str
    page: int
    chunk_index: int
    text: str

    @property
    def chunk_uid(self) -> str:
        return f"{self.doc_id}#p{self.page}_c{self.chunk_index}"


def _convert_layout_to_markdown_tables(page_text: str) -> str:
    """Convert consecutive multi-column layout lines into Markdown table rows to preserve structure."""
    lines = page_text.splitlines()
    out: list[str] = []
    table_buf: list[list[str]] = []

    def _flush_table() -> None:
        if not table_buf:
            return
        if len(table_buf) >= 2:
            max_cols = min(8, max(len(r) for r in table_buf))
            padded = [r[:max_cols] + [""] * (max_cols - len(r[:max_cols])) for r in table_buf]
            out.append("| " + " | ".join(padded[0]) + " |")
            out.append("| " + " | ".join(["---"] * max_cols) + " |")
            for row in padded[1:]:
                out.append("| " + " | ".join(row) + " |")
        else:
            out.append(" ".join(table_buf[0]))
        table_buf.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            _flush_table()
            continue
        cols = [c.strip() for c in re.split(r"\s{3,}", stripped) if c.strip()]
        if len(cols) >= 3:
            table_buf.append(cols)
        else:
            _flush_table()
            out.append(stripped)
    _flush_table()
    return "\n".join(out)


def extract_pdf_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract text per page with table structure preserved (pdfplumber if installed, else pypdf layout mode)."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        return [(1, content)] if content else []

    # Optional high-fidelity pdfplumber extraction when installed
    try:
        import pdfplumber  # type: ignore

        pages: list[tuple[int, str]] = []
        with pdfplumber.open(str(file_path)) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                parts: list[str] = []
                txt = (page.extract_text() or "").strip()
                if txt:
                    parts.append(txt)
                for tbl in page.extract_tables() or []:
                    cleaned_rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in tbl if row]
                    if len(cleaned_rows) >= 2:
                        cols = max(len(r) for r in cleaned_rows)
                        md_rows = [
                            "| " + " | ".join(r + [""] * (cols - len(r))) + " |"
                            for r in cleaned_rows
                        ]
                        md_rows.insert(1, "| " + " | ".join(["---"] * cols) + " |")
                        parts.append("\n".join(md_rows))
                combined = "\n\n".join(parts).strip()
                if combined:
                    pages.append((idx, combined))
        if pages:
            return pages
    except Exception:
        pass

    # Built-in pypdf layout-preserving extraction -> Markdown tables
    reader = PdfReader(str(file_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw = (page.extract_text(extraction_mode="layout") or "").strip()
            txt = _convert_layout_to_markdown_tables(raw) if raw else ""
        except Exception:
            txt = (page.extract_text() or "").strip()
        if txt:
            pages.append((idx, txt))
    return pages


def _parse_filing_date(text: str) -> date | None:
    """Extract the most plausible filing/release date from leading pages."""
    months = {
        "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
        "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
        "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
        "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    }
    candidates: list[date] = []

    # 1) "18th July, 2025" or "30 June 2025"
    for m in re.finditer(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9}),?\s+(20\d{2})\b", text, re.I
    ):
        day_i, mon_s, yr_i = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        if mon_s in months and 1 <= day_i <= 31:
            try:
                candidates.append(date(yr_i, months[mon_s], day_i))
            except ValueError:
                pass

    # 2) "July 31, 2025" or "June 30, 2025"
    for m in re.finditer(
        r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})\b", text, re.I
    ):
        mon_s, day_i, yr_i = m.group(1).lower(), int(m.group(2)), int(m.group(3))
        if mon_s in months and 1 <= day_i <= 31:
            try:
                candidates.append(date(yr_i, months[mon_s], day_i))
            except ValueError:
                pass

    # 3) ISO "2025-07-18"
    for m in re.finditer(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text):
        try:
            candidates.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass

    if not candidates:
        return None
    today = datetime.now(timezone.utc).date()
    plausible = [d for d in candidates if date(2018, 1, 1) <= d <= today + timedelta(days=30)] if "timedelta" in globals() else [d for d in candidates if date(2018, 1, 1) <= d <= today]
    pool = plausible or [d for d in candidates if d.year >= 2018]
    return max(pool) if pool else None


def extract_filing_metadata(chunks: list[DocumentChunk]) -> dict[str, Any]:
    """Extract filing date, staleness flag (>120d), currency, unit mentions, and prompt-injection checks."""
    head_text = " ".join(c.text for c in chunks[:6])
    full_sample = " ".join(c.text for c in chunks[:40])

    filing_dt = _parse_filing_date(head_text)
    today = datetime.now(timezone.utc).date()
    age_days = (today - filing_dt).days if filing_dt is not None else None
    is_stale = bool(age_days is not None and age_days > FILING_STALE_DAYS)

    currencies: list[str] = []
    if re.search(r"₹|\bINR\b|\bRs\.?\b|\bRupees\b", full_sample, re.I):
        currencies.append("INR")
    if re.search(r"\$|\bUSD\b|\bdollars\b", full_sample, re.I):
        currencies.append("USD")

    units: list[str] = []
    for label, pat in (
        ("crore", r"\b(?:crore|crores|cr\.?)\b"),
        ("lakh", r"\b(?:lakh|lakhs)\b"),
        ("billion", r"\b(?:billion|bn)\b"),
        ("million", r"\b(?:million|mn)\b"),
    ):
        if re.search(pat, full_sample, re.I):
            units.append(label)

    table_chunks = sum(1 for c in chunks if "| --- |" in c.text or c.text.count("|") >= 6)
    injection_hits = sum(
        1 for c in chunks if any(pat.search(c.text) for pat in INJECTION_PATTERNS)
    )

    return {
        "filing_date": filing_dt.isoformat() if filing_dt else None,
        "age_days": age_days,
        "is_stale": is_stale,
        "stale_threshold_days": FILING_STALE_DAYS,
        "currencies": currencies,
        "units": units,
        "table_chunks_count": table_chunks,
        "suspicious_instructions_detected": injection_hits > 0,
        "suspicious_chunk_count": injection_hits,
    }


def sanitize_untrusted_text(text: str) -> str:
    """Escape XML delimiters inside retrieved document text to prevent prompt-injection breakout."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def chunk_pages(
    doc_id: str,
    pages: list[tuple[int, str]],
    target_chars: int = 750,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Split extracted pages into sentence- and table-aware overlapping chunks."""
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for page_num, page_text in pages:
        # Preserve Markdown table blocks together so rows stay intact
        blocks = re.split(r"\n{2,}", page_text.strip())
        normalized_segments: list[str] = []
        for blk in blocks:
            if "| --- |" in blk:
                normalized_segments.append(blk.strip())
            else:
                flat = re.sub(r"\s+", " ", blk).strip()
                if flat:
                    normalized_segments.extend(re.split(r"(?<=[.!?])\s+", flat))

        current = ""
        for seg in normalized_segments:
            if len(current) + len(seg) + 1 <= target_chars:
                sep = "\n" if ("| --- |" in seg or "| --- |" in current) else " "
                current = f"{current}{sep}{seg}".strip() if current else seg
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
                    tail = current[-overlap_chars:] if (len(current) > overlap_chars and "| --- |" not in seg) else ""
                    current = f"{tail} {seg}".strip() if tail else seg
                else:
                    # Oversized single table or sentence: split on lines first, then chars
                    if "\n" in seg:
                        lines = seg.splitlines()
                        buf = ""
                        header_prefix = "\n".join(lines[:2]) if len(lines) >= 2 and "| --- |" in lines[1] else ""
                        for ln in lines:
                            if len(buf) + len(ln) + 1 <= target_chars:
                                buf = f"{buf}\n{ln}".strip() if buf else ln
                            else:
                                if buf:
                                    chunks.append(
                                        DocumentChunk(doc_id=doc_id, page=page_num, chunk_index=chunk_idx, text=buf)
                                    )
                                    chunk_idx += 1
                                buf = f"{header_prefix}\n{ln}".strip() if header_prefix and ln not in header_prefix else ln
                        current = buf
                    else:
                        for start in range(0, len(seg), target_chars - overlap_chars):
                            piece = seg[start : start + target_chars]
                            chunks.append(
                                DocumentChunk(doc_id=doc_id, page=page_num, chunk_index=chunk_idx, text=piece)
                            )
                            chunk_idx += 1
                        current = ""

        if current:
            chunks.append(
                DocumentChunk(doc_id=doc_id, page=page_num, chunk_index=chunk_idx, text=current)
            )
            chunk_idx += 1

    return chunks


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _subword_features(tokens: list[str], max_unique_words: int = 120) -> Counter[str]:
    """Build hybrid word + character 3-5gram subword counts for offline morphological matching."""
    feats: Counter[str] = Counter()
    seen_words: list[str] = []
    seen_set: set[str] = set()
    for tok in tokens:
        feats[f"w:{tok}"] += 1
        if len(tok) >= 4 and not tok.isdigit() and tok not in seen_set and len(seen_words) < max_unique_words:
            seen_set.add(tok)
            seen_words.append(tok)

    for word in seen_words:
        padded = f"<{word}>"
        wlen = len(padded)
        for n in (3, 4, 5):
            if wlen >= n:
                for i in range(wlen - n + 1):
                    feats[f"c:{padded[i : i + n]}"] += 1
    return feats


def _assess_table_noise(text: str) -> tuple[bool, float]:
    """Detect raw scrambled numeric dumps (Markdown structured tables get milder damping)."""
    stripped = text.strip()
    if len(stripped) < 60:
        return False, 1.0

    is_markdown_table = "| --- |" in stripped
    tokens = stripped.split()
    digit_chars = sum(ch.isdigit() for ch in stripped)
    digit_ratio = digit_chars / max(1, len(stripped))
    num_tokens = sum(1 for t in tokens if NUM_TOKEN_RE.fullmatch(t) and any(c.isdigit() for c in t))
    num_token_ratio = num_tokens / max(1, len(tokens))
    alpha_words = len(ALPHA_WORD_RE.findall(stripped))

    if is_markdown_table:
        # Structured Markdown tables remain intact and useful; only apply light prose priority
        return False, 0.90 if digit_ratio >= 0.25 else 1.0

    if digit_ratio >= 0.24 or num_token_ratio >= 0.40:
        return True, 0.45
    if digit_ratio >= 0.15 or num_token_ratio >= 0.27 or alpha_words < 8:
        return True, 0.65
    return False, 1.0


def _cosine_dict(v1: dict[str, float], v2: dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    return sum(val * v2.get(k, 0.0) for k, val in v1.items())


def _expand_query(query: str) -> list[str]:
    q_tokens = _tokenize(query)
    expanded: list[str] = list(q_tokens)
    for tok in q_tokens:
        expanded.extend(FINANCIAL_SYNONYMS.get(tok, ()))
    return expanded


def _try_dense_scores(query: str, texts: list[str]) -> list[float] | None:
    """Optional local dense embedding retrieval via sentence-transformers (opt-in ALPHA_ENABLE_DENSE_RAG=1)."""
    if not is_dense_rag_enabled() or not texts:
        return None
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = _DENSE_MODEL_CACHE.get("bge")
        if model is None:
            model = SentenceTransformer("BAAI/bge-small-en-v1.5")
            _DENSE_MODEL_CACHE["bge"] = model
        vecs = model.encode([query] + texts, normalize_embeddings=True)
        qv = vecs[0]
        return [float((qv @ dv).item()) for dv in vecs[1:]]
    except Exception:
        return None


class SemanticRAGIndex:
    """In-process Hybrid RAG: BM25 + Subword TF-IDF (+ optional BGE dense) fused via RRF + MMR."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.metadata = extract_filing_metadata(chunks)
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

        noise_info = [_assess_table_noise(c.text) for c in chunks]
        self._is_noisy: list[bool] = [flag for flag, _ in noise_info]
        self._noise_mult: list[float] = [mult for _, mult in noise_info]
        self.noise_chunk_count = sum(1 for flag in self._is_noisy if flag)

        n_docs = len(chunks)
        raw_feats = [_subword_features(toks) for toks in self._doc_tokens]
        sub_df: Counter[str] = Counter()
        for fc in raw_feats:
            for key in fc:
                sub_df[key] += 1
        self._sub_idf: dict[str, float] = {
            key: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for key, df in sub_df.items()
        }
        self._sub_vecs: list[dict[str, float]] = []
        for fc in raw_feats:
            weighted = {
                key: (1.0 + math.log(count)) * self._sub_idf[key]
                for key, count in fc.items()
            }
            norm = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
            self._sub_vecs.append({k: v / norm for k, v in weighted.items()})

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
        # Bump v2 cache key prefix so layout/table-aware extraction invalidates old raw text caches
        cache_key = hashlib.sha256(
            f"v2::{file_path.resolve()}::{stat.st_size}::{stat.st_mtime_ns}".encode("utf-8")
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

    def _tfidf_scores(self, query_tokens: list[str]) -> list[float]:
        n_docs = len(self.chunks)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        q_feats = _subword_features(query_tokens, max_unique_words=80)
        q_weighted = {
            key: (1.0 + math.log(count)) * self._sub_idf[key]
            for key, count in q_feats.items()
            if key in self._sub_idf
        }
        if not q_weighted:
            return [0.0] * n_docs
        q_norm = math.sqrt(sum(v * v for v in q_weighted.values())) or 1.0
        q_vec = {k: v / q_norm for k, v in q_weighted.items()}

        return [_cosine_dict(q_vec, doc_vec) for doc_vec in self._sub_vecs]

    def has_chunk_uid(self, uid: str) -> bool:
        return any(c.chunk_uid == uid for c in self.chunks)

    def retrieve_mmr(
        self,
        query: str,
        top_k: int = 4,
        candidate_pool: int = 16,
        lambda_mult: float = 0.65,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant, diverse, prose-clean chunks via RRF + MMR."""
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []

        expanded = _expand_query(query)
        raw_bm25 = self._bm25_scores(expanded)
        raw_tfidf = self._tfidf_scores(expanded)
        raw_dense = _try_dense_scores(query, [c.text for c in self.chunks])
        method = "bm25_tfidf_dense_rrf_mmr" if raw_dense is not None else "bm25_tfidf_rrf_mmr"

        max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
        max_tfidf = max(raw_tfidf) if raw_tfidf else 0.0
        max_dense = max(raw_dense) if raw_dense else 0.0

        if max_bm25 <= 0.0 and max_tfidf <= 0.0 and max_dense <= 0.0:
            selected_indices = list(range(min(top_k, n_docs)))
            return [
                {
                    "chunk_uid": self.chunks[i].chunk_uid,
                    "doc_id": self.chunks[i].doc_id,
                    "page": self.chunks[i].page,
                    "chunk_index": self.chunks[i].chunk_index,
                    "score": 0.1,
                    "bm25_score": 0.0,
                    "tfidf_score": 0.0,
                    "dense_score": 0.0 if raw_dense is not None else None,
                    "rrf_score": 0.0,
                    "table_damped": self._is_noisy[i],
                    "method": method,
                    "text": self.chunks[i].text,
                }
                for i in selected_indices
            ]

        norm_bm25 = [s / max_bm25 if max_bm25 > 0 else 0.0 for s in raw_bm25]
        norm_tfidf = [s / max_tfidf if max_tfidf > 0 else 0.0 for s in raw_tfidf]
        norm_dense = (
            [max(0.0, s) / max_dense if max_dense > 0 else 0.0 for s in raw_dense]
            if raw_dense is not None
            else None
        )

        rrf_scores = [0.0] * n_docs
        if max_bm25 > 0:
            for rank, idx in enumerate(sorted(range(n_docs), key=lambda i: raw_bm25[i], reverse=True), start=1):
                if raw_bm25[idx] > 0:
                    rrf_scores[idx] += 1.0 / (rrf_k + rank)
        if max_tfidf > 0:
            for rank, idx in enumerate(sorted(range(n_docs), key=lambda i: raw_tfidf[i], reverse=True), start=1):
                if raw_tfidf[idx] > 0:
                    rrf_scores[idx] += 1.0 / (rrf_k + rank)
        if raw_dense is not None and max_dense > 0:
            for rank, idx in enumerate(sorted(range(n_docs), key=lambda i: raw_dense[i], reverse=True), start=1):
                if raw_dense[idx] > 0:
                    rrf_scores[idx] += 1.0 / (rrf_k + rank)

        max_rrf = max(rrf_scores) or 1.0
        norm_rrf = [s / max_rrf for s in rrf_scores]

        if norm_dense is not None:
            damped_scores = [
                (0.70 * norm_rrf[i] + 0.30 * ((norm_bm25[i] + norm_tfidf[i] + norm_dense[i]) / 3.0))
                * self._noise_mult[i]
                for i in range(n_docs)
            ]
        else:
            damped_scores = [
                (0.75 * norm_rrf[i] + 0.25 * (0.5 * norm_bm25[i] + 0.5 * norm_tfidf[i]))
                * self._noise_mult[i]
                for i in range(n_docs)
            ]

        ranked_pool = sorted(range(n_docs), key=lambda i: damped_scores[i], reverse=True)[:candidate_pool]

        selected: list[int] = []
        remaining = list(ranked_pool)
        while remaining and len(selected) < top_k:
            best_idx = remaining[0]
            best_mmr = -1e9
            for idx in remaining:
                rel = damped_scores[idx]
                div = 0.0 if not selected else max(_cosine_dict(self._sub_vecs[idx], self._sub_vecs[s]) for s in selected)
                mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * div
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(best_idx)
            remaining.remove(best_idx)

        return [
            {
                "chunk_uid": self.chunks[i].chunk_uid,
                "doc_id": self.chunks[i].doc_id,
                "page": self.chunks[i].page,
                "chunk_index": self.chunks[i].chunk_index,
                "score": round(damped_scores[i], 4),
                "bm25_score": round(norm_bm25[i], 4),
                "tfidf_score": round(norm_tfidf[i], 4),
                "dense_score": round(norm_dense[i], 4) if norm_dense is not None else None,
                "rrf_score": round(norm_rrf[i], 4),
                "table_damped": self._is_noisy[i],
                "method": method,
                "text": self.chunks[i].text,
            }
            for i in selected
        ]

    def evaluate_rag_quality(
        self,
        query: str,
        passages: list[dict[str, Any]],
        generated_text: str = "",
    ) -> dict[str, Any]:
        """Compute offline retrieval, grounding, staleness & prompt-injection diagnostics."""
        method = passages[0].get("method", "bm25_tfidf_rrf_mmr") if passages else "bm25_tfidf_rrf_mmr"
        if not passages:
            return {
                "retrieval_method": method,
                "relevance_score": 0.0,
                "diversity_score": 0.0,
                "query_coverage": 0.0,
                "grounding_score": 0.0,
                "faithfulness_score": 0.0,
                "citation_uids_verified": 0,
                "citation_uids_total": 0,
                "noise_filtered_count": self.noise_chunk_count,
                "damped_in_topk": 0,
                "total_chunks": len(self.chunks),
                "filing_metadata": self.metadata,
            }

        relevance = sum(float(p.get("score", 0.0)) for p in passages) / len(passages)

        pair_sims: list[float] = []
        p_vecs: list[dict[str, float]] = []
        for p in passages:
            idx = int(p.get("chunk_index", -1))
            if 0 <= idx < len(self._sub_vecs) and self.chunks[idx].text == p.get("text"):
                p_vecs.append(self._sub_vecs[idx])
            else:
                fc = _subword_features(_tokenize(str(p.get("text", ""))))
                w = {k: (1.0 + math.log(v)) * self._sub_idf.get(k, 1.0) for k, v in fc.items()}
                nrm = math.sqrt(sum(val * val for val in w.values())) or 1.0
                p_vecs.append({k: val / nrm for k, val in w.items()})

        for i in range(len(p_vecs)):
            for j in range(i + 1, len(p_vecs)):
                pair_sims.append(_cosine_dict(p_vecs[i], p_vecs[j]))
        diversity = 1.0 - (sum(pair_sims) / len(pair_sims)) if pair_sims else 1.0

        combined_text = " ".join(str(p.get("text", "")) for p in passages).lower()
        combined_tokens = set(_tokenize(combined_text))

        q_terms = [t for t in _tokenize(query) if len(t) >= 3]
        if q_terms:
            hits = sum(
                1
                for t in q_terms
                if any(v in combined_tokens or v in combined_text for v in (t,) + FINANCIAL_SYNONYMS.get(t, ()))
            )
            query_coverage = hits / len(q_terms)
        else:
            query_coverage = 1.0

        if generated_text.strip():
            gen_tokens = list(
                dict.fromkeys(
                    t
                    for t in _tokenize(generated_text)
                    if len(t) >= 4 and t not in EVAL_STOPWORDS and not t.isdigit()
                )
            )
            if gen_tokens:
                grounding = sum(1 for t in gen_tokens if t in combined_tokens or t in combined_text) / len(gen_tokens)
            else:
                grounding = 1.0
        else:
            grounding = query_coverage

        verified_uids = sum(1 for p in passages if self.has_chunk_uid(str(p.get("chunk_uid", ""))))
        faithfulness = 0.60 * grounding + 0.40 * query_coverage

        return {
            "retrieval_method": method,
            "relevance_score": round(max(0.0, min(1.0, relevance)), 4),
            "diversity_score": round(max(0.0, min(1.0, diversity)), 4),
            "query_coverage": round(max(0.0, min(1.0, query_coverage)), 4),
            "grounding_score": round(max(0.0, min(1.0, grounding)), 4),
            "faithfulness_score": round(max(0.0, min(1.0, faithfulness)), 4),
            "citation_uids_verified": verified_uids,
            "citation_uids_total": len(passages),
            "noise_filtered_count": self.noise_chunk_count,
            "damped_in_topk": sum(1 for p in passages if p.get("table_damped")),
            "total_chunks": len(self.chunks),
            "filing_metadata": self.metadata,
        }


def extract_financial_highlights(chunks: list[DocumentChunk]) -> dict[str, list[str]]:
    """Extract clean prose financial statement cues (revenue, profit, cash, debt) from chunks."""
    patterns = {
        "revenue_cues": re.compile(r"[^.\n]*\b(?:revenue|sales|turnover)\b[^.\n]*\.?", re.I),
        "profit_cues": re.compile(r"[^.\n]*\b(?:net income|net profit|ebitda|operating income|eps|pat)\b[^.\n]*\.?", re.I),
        "cash_debt_cues": re.compile(r"[^.\n]*\b(?:cash flow|free cash|net cash|total debt|net debt)\b[^.\n]*\.?", re.I),
    }
    highlights: dict[str, list[str]] = {k: [] for k in patterns}
    for ch in chunks:
        for key, pat in patterns.items():
            if len(highlights[key]) >= 2:
                continue
            for m in pat.findall(ch.text):
                cleaned = m.strip()
                if "|" in cleaned:
                    continue
                is_noisy, _ = _assess_table_noise(cleaned)
                if not is_noisy and 25 <= len(cleaned) <= 220 and cleaned not in highlights[key]:
                    highlights[key].append(cleaned)
                    if len(highlights[key]) >= 2:
                        break
    return highlights

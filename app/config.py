from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
COMPANY_ASSETS_DIR = BASE_DIR / "company_assets"
DOCS_DIR = BASE_DIR / "docs"
PAPER_PATH = DOCS_DIR / "AlphaAgents_Paper.pdf"
DEFAULT_DB_PATH = BASE_DIR / "analyses.db"

DEFAULT_TICKERS: tuple[str, ...] = (
    "AAPL",
    "BAJFINANCE.NS",
    "BHARTIARTL.NS",
    "GOOGL",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HINDUNILVR.NS",
    "INFY.NS",
    "ITC.NS",
    "LICI.NS",
    "LT.NS",
    "MSFT",
    "NVDA",
    "RELIANCE.NS",
    "SBIN.NS",
    "TCS.NS",
    "TSLA",
)

AGENT_WEIGHTS: dict[str, float] = {
    "fundamental": 0.30,
    "valuation": 0.25,
    "technical": 0.25,
    "sentiment": 0.20,
}


def find_company_filing(ticker: str) -> Path | None:
    sym = ticker.strip().upper()
    candidate = COMPANY_ASSETS_DIR / sym / f"{sym}.pdf"
    return candidate if candidate.is_file() else None


def get_db_path() -> Path:
    env_path = os.environ.get("ALPHA_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_gemini_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def get_openai_api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY")

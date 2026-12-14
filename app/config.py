from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
DEFAULT_DB_PATH = BASE_DIR / "analyses.db"

DEFAULT_TICKERS: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "TSLA",
    "RELIANCE.NS",
    "BAJFINANCE.NS",
)

AGENT_WEIGHTS: dict[str, float] = {
    "fundamental": 0.30,
    "valuation": 0.25,
    "technical": 0.25,
    "sentiment": 0.20,
}


def get_db_path() -> Path:
    env_path = os.environ.get("ALPHA_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_gemini_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def get_openai_api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY")

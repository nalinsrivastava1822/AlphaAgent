from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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

# Risk-tolerance profiles inspired by AlphaAgents (arXiv:2508.11152 §2.3).
RISK_PROFILES: dict[str, dict[str, Any]] = {
    "risk_neutral": {
        "label": "Risk-Neutral",
        "alias": "balanced",
        "description": "Balanced committee weights and standard volatility/drawdown penalties.",
        "weights": {
            "fundamental": 0.30,
            "valuation": 0.25,
            "technical": 0.25,
            "sentiment": 0.20,
        },
        "sharpe_weight": 0.28,
        "ret_weight": 0.85,
        "vol_penalty": 0.90,
        "dd_penalty": 0.50,
        "momentum_mult": 1.00,
        "debate_caution_shift": 0.03,
        "vol_exponent": 1.00,
        "bl_risk_aversion": 2.50,
    },
    "risk_averse": {
        "label": "Risk-Averse",
        "alias": "conservative",
        "description": "Tilts toward fundamentals and valuation with stricter volatility and drawdown penalties.",
        "weights": {
            "fundamental": 0.38,
            "valuation": 0.32,
            "technical": 0.16,
            "sentiment": 0.14,
        },
        "sharpe_weight": 0.34,
        "ret_weight": 0.65,
        "vol_penalty": 1.65,
        "dd_penalty": 1.05,
        "momentum_mult": 0.65,
        "debate_caution_shift": 0.06,
        "vol_exponent": 2.00,
        "bl_risk_aversion": 4.00,
    },
    "risk_seeking": {
        "label": "Risk-Seeking",
        "alias": "aggressive",
        "description": "Tilts toward technical momentum and sentiment with lighter volatility penalties.",
        "weights": {
            "fundamental": 0.20,
            "valuation": 0.18,
            "technical": 0.34,
            "sentiment": 0.28,
        },
        "sharpe_weight": 0.20,
        "ret_weight": 1.08,
        "vol_penalty": 0.35,
        "dd_penalty": 0.20,
        "momentum_mult": 1.35,
        "debate_caution_shift": 0.015,
        "vol_exponent": 0.50,
        "bl_risk_aversion": 1.50,
    },
}

RISK_PROFILE_ALIASES: dict[str, str] = {
    "risk_neutral": "risk_neutral",
    "balanced": "risk_neutral",
    "neutral": "risk_neutral",
    "risk_averse": "risk_averse",
    "conservative": "risk_averse",
    "averse": "risk_averse",
    "risk_seeking": "risk_seeking",
    "aggressive": "risk_seeking",
    "seeking": "risk_seeking",
}

VALID_RISK_PROFILES: tuple[str, ...] = tuple(RISK_PROFILES.keys())
AGENT_WEIGHTS: dict[str, float] = dict(RISK_PROFILES["risk_neutral"]["weights"])

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_HOLD_DEADBAND = 0.15
DEFAULT_COST_BPS = 15.0
FILING_STALE_DAYS = 120


def normalize_risk_profile(name: str | None) -> str | None:
    if name is None:
        return "risk_neutral"
    return RISK_PROFILE_ALIASES.get(name.strip().lower())


def get_risk_profile(name: str | None) -> tuple[str, dict[str, Any]]:
    key = normalize_risk_profile(name) or "risk_neutral"
    return key, RISK_PROFILES[key]


def get_hold_deadband() -> float:
    raw = os.environ.get("ALPHA_HOLD_DEADBAND")
    if raw is None:
        return DEFAULT_HOLD_DEADBAND
    try:
        val = float(raw)
        return max(0.0, min(0.5, val))
    except ValueError:
        return DEFAULT_HOLD_DEADBAND


def get_gemini_model() -> str:
    val = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    return val or DEFAULT_GEMINI_MODEL


def get_openai_model() -> str:
    val = (os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip()
    return val or DEFAULT_OPENAI_MODEL


def is_dense_rag_enabled() -> bool:
    return os.environ.get("ALPHA_ENABLE_DENSE_RAG", "0").strip().lower() in {"1", "true", "yes"}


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

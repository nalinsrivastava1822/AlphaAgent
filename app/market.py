from __future__ import annotations

import hashlib
import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any

POSITIVE_WORDS = {
    "beat", "beats", "growth", "surge", "surges", "strong", "record", "upgrade",
    "upgrades", "outperform", "profit", "profits", "expansion", "bullish", "rally",
    "gain", "gains", "robust", "raise", "raises", "approval", "momentum",
}

NEGATIVE_WORDS = {
    "miss", "misses", "decline", "declines", "drop", "drops", "weak", "downgrade",
    "downgrades", "underperform", "loss", "losses", "lawsuit", "risk", "risks",
    "bearish", "probe", "warning", "cut", "cuts", "headwind", "delay", "slump",
}


def _seed_for_ticker(ticker: str) -> int:
    digest = hashlib.sha256(ticker.upper().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _generate_synthetic_ohlcv(ticker: str, days: int = 126) -> list[dict[str, Any]]:
    rng = random.Random(_seed_for_ticker(ticker))
    price = 80.0 + (rng.random() * 220.0)
    drift = rng.uniform(-0.0004, 0.0014)
    vol = rng.uniform(0.011, 0.024)

    today = datetime.now(timezone.utc).date()
    series: list[dict[str, Any]] = []
    cur_date = today - timedelta(days=int(days * 1.45))

    while len(series) < days:
        cur_date += timedelta(days=1)
        if cur_date.weekday() >= 5:
            continue
        shock = rng.gauss(drift, vol)
        open_p = price
        close_p = max(5.0, open_p * math.exp(shock))
        high_p = max(open_p, close_p) * (1.0 + rng.uniform(0.001, 0.012))
        low_p = min(open_p, close_p) * (1.0 - rng.uniform(0.001, 0.012))
        volume = int(rng.uniform(1_200_000, 18_000_000))
        series.append(
            {
                "date": cur_date.isoformat(),
                "open": round(open_p, 2),
                "high": round(high_p, 2),
                "low": round(low_p, 2),
                "close": round(close_p, 2),
                "volume": volume,
            }
        )
        price = close_p
    return series


def _generate_sample_news(ticker: str, return_30d: float) -> list[dict[str, Any]]:
    sym = ticker.upper()
    if return_30d >= 0:
        return [
            {
                "title": f"{sym} posts strong quarterly operating margin expansion and steady demand",
                "publisher": "MarketWire",
                "published_at": datetime.now(timezone.utc).isoformat(),
            },
            {
                "title": f"Analysts highlight {sym} cash flow growth while watching valuation multiples",
                "publisher": "EquityBrief",
                "published_at": datetime.now(timezone.utc).isoformat(),
            },
            {
                "title": f"{sym} advances product roadmap amid sector competition risk",
                "publisher": "FinPulse",
                "published_at": datetime.now(timezone.utc).isoformat(),
            },
        ]
    return [
        {
            "title": f"{sym} faces margin headwinds and cautious near-term revenue guidance",
            "publisher": "MarketWire",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        {
            "title": f"Investors weigh {sym} growth slowdown against long-term market expansion",
            "publisher": "EquityBrief",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
        {
            "title": f"{sym} shares volatile following sector cost pressures and analyst debate",
            "publisher": "FinPulse",
            "published_at": datetime.now(timezone.utc).isoformat(),
        },
    ]


def fetch_market_snapshot(ticker: str, allow_live: bool = True) -> dict[str, Any]:
    """Fetch 6M daily OHLCV and news via yfinance, falling back cleanly if offline."""
    sym = ticker.strip().upper()
    ohlcv: list[dict[str, Any]] = []
    news_items: list[dict[str, Any]] = []
    fundamentals_info: dict[str, Any] = {}
    data_source = "synthetic_fallback"

    if allow_live:
        try:
            import yfinance as yf  # local import so tests/offline remain fast

            tk = yf.Ticker(sym)
            hist = tk.history(period="6mo", interval="1d")
            if hist is not None and not hist.empty and len(hist) >= 30:
                for dt_idx, row in hist.iterrows():
                    ohlcv.append(
                        {
                            "date": dt_idx.strftime("%Y-%m-%d"),
                            "open": round(float(row["Open"]), 2),
                            "high": round(float(row["High"]), 2),
                            "low": round(float(row["Low"]), 2),
                            "close": round(float(row["Close"]), 2),
                            "volume": int(row["Volume"]),
                        }
                    )
                data_source = "yfinance_live"

            raw_news = getattr(tk, "news", None) or []
            for item in raw_news[:6]:
                content = item.get("content") if isinstance(item.get("content"), dict) else item
                title = content.get("title") or item.get("title")
                if title:
                    news_items.append(
                        {
                            "title": str(title),
                            "publisher": str(
                                (content.get("provider") or {}).get("displayName")
                                or item.get("publisher")
                                or "Market News"
                            ),
                            "published_at": str(content.get("pubDate") or ""),
                        }
                    )

            info = getattr(tk, "info", None) or {}
            if isinstance(info, dict):
                fundamentals_info = {
                    "sector": info.get("sector"),
                    "trailing_pe": info.get("trailingPE"),
                    "forward_pe": info.get("forwardPE"),
                    "profit_margins": info.get("profitMargins"),
                    "revenue_growth": info.get("revenueGrowth"),
                    "debt_to_equity": info.get("debtToEquity"),
                }
        except Exception:
            pass

    if not ohlcv:
        ohlcv = _generate_synthetic_ohlcv(sym)
        data_source = "synthetic_fallback"

    closes = [bar["close"] for bar in ohlcv]
    valuation = compute_valuation_metrics(closes)
    technicals = compute_technical_indicators(closes)

    if not news_items:
        news_items = _generate_sample_news(sym, valuation["return_30d"])
    sentiment = compute_news_sentiment(news_items)

    return {
        "ticker": sym,
        "data_source": data_source,
        "ohlcv": ohlcv,
        "valuation": valuation,
        "technicals": technicals,
        "sentiment": sentiment,
        "fundamentals_info": fundamentals_info,
    }


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    k = 2.0 / (period + 1)
    emas = [values[0]]
    for val in values[1:]:
        emas.append(val * k + emas[-1] * (1.0 - k))
    return emas


def compute_technical_indicators(closes: list[float]) -> dict[str, Any]:
    last_close = closes[-1]
    sma20 = sum(closes[-20:]) / min(20, len(closes))
    sma50 = sum(closes[-50:]) / min(50, len(closes))
    ema20_vals = _ema_series(closes, 20)
    ema50_vals = _ema_series(closes, 50)
    ema20 = ema20_vals[-1]
    ema50 = ema50_vals[-1]

    # RSI (14-day Wilder smoothing)
    period = 14
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    if len(deltas) < period:
        rsi14 = 50.0
    else:
        gains = [max(d, 0.0) for d in deltas]
        losses = [abs(min(d, 0.0)) for d in deltas]
        avg_gain = sum(gains[:period]) / period
        avg_loss = sum(losses[:period]) / period
        for i in range(period, len(deltas)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            rsi14 = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi14 = 100.0 - (100.0 / (1.0 + rs))

    # MACD (12, 26, 9)
    ema12 = _ema_series(closes, 12)
    ema26 = _ema_series(closes, 26)
    macd_series = [a - b for a, b in zip(ema12, ema26)]
    signal_series = _ema_series(macd_series, 9)
    macd_line = macd_series[-1]
    macd_signal = signal_series[-1]
    macd_hist = macd_line - macd_signal

    trend = "BULLISH" if (last_close >= sma20 and ema20 >= ema50) else "BEARISH"
    if abs(ema20 - ema50) / max(ema50, 1e-9) < 0.003:
        trend = "SIDEWAYS"

    return {
        "last_close": round(last_close, 2),
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "rsi14": round(rsi14, 2),
        "macd": round(macd_line, 4),
        "macd_signal": round(macd_signal, 4),
        "macd_histogram": round(macd_hist, 4),
        "trend": trend,
    }


def compute_valuation_metrics(closes: list[float]) -> dict[str, Any]:
    if len(closes) < 2:
        return {
            "last_price": round(closes[-1], 2) if closes else 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "return_30d": 0.0,
            "period_return": 0.0,
        }

    daily_returns = [
        (closes[i] - closes[i - 1]) / closes[i - 1]
        for i in range(1, len(closes))
        if closes[i - 1] > 0
    ]
    n = len(daily_returns)
    mean_r = sum(daily_returns) / n
    var_r = sum((r - mean_r) ** 2 for r in daily_returns) / max(1, n - 1)
    daily_vol = math.sqrt(var_r)

    ann_vol = daily_vol * math.sqrt(252)
    ann_return = mean_r * 252
    risk_free = 0.04
    sharpe = (ann_return - risk_free) / ann_vol if ann_vol > 1e-9 else 0.0

    peak = closes[0]
    max_dd = 0.0
    for p in closes:
        if p > peak:
            peak = p
        dd = (p - peak) / peak
        if dd < max_dd:
            max_dd = dd

    lookback_30 = closes[-min(22, len(closes))]
    return_30d = (closes[-1] - lookback_30) / lookback_30 if lookback_30 > 0 else 0.0
    period_return = (closes[-1] - closes[0]) / closes[0] if closes[0] > 0 else 0.0

    return {
        "last_price": round(closes[-1], 2),
        "annualized_return": round(ann_return, 4),
        "annualized_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(max_dd, 4),
        "return_30d": round(return_30d, 4),
        "period_return": round(period_return, 4),
    }


def compute_news_sentiment(news_items: list[dict[str, Any]]) -> dict[str, Any]:
    scored_articles: list[dict[str, Any]] = []
    total = 0.0

    for item in news_items:
        words = {w.strip(".,!?:;\"'()").lower() for w in item["title"].split()}
        pos = len(words & POSITIVE_WORDS)
        neg = len(words & NEGATIVE_WORDS)
        raw = (pos - neg) / max(1, pos + neg) if (pos + neg) > 0 else 0.05
        total += raw
        scored_articles.append(
            {
                "title": item["title"],
                "publisher": item.get("publisher", "MarketWire"),
                "published_at": item.get("published_at", ""),
                "polarity": round(raw, 3),
            }
        )

    avg_polarity = total / len(scored_articles) if scored_articles else 0.05
    tone = "POSITIVE" if avg_polarity > 0.1 else ("NEGATIVE" if avg_polarity < -0.1 else "MIXED")
    return {
        "average_polarity": round(avg_polarity, 4),
        "tone": tone,
        "articles": scored_articles,
    }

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


def ticker_currency(ticker: str) -> str:
    return "INR" if ticker.strip().upper().endswith((".NS", ".BO")) else "USD"


def currency_symbol(ticker: str) -> str:
    return "₹" if ticker_currency(ticker) == "INR" else "$"


def benchmark_symbol_for(ticker: str) -> str:
    return "^NSEI" if ticker_currency(ticker) == "INR" else "SPY"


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


def _extract_safe_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        return round(float(val), 4)
    return None


def fetch_benchmark_ohlcv(ticker: str, allow_live: bool = True) -> dict[str, Any]:
    """Fetch SPY or ^NSEI 6M daily history as a market benchmark for backtesting."""
    bench_sym = benchmark_symbol_for(ticker)
    ohlcv: list[dict[str, Any]] = []
    source = "synthetic_fallback"

    if allow_live:
        try:
            import yfinance as yf

            hist = yf.Ticker(bench_sym).history(period="6mo", interval="1d")
            if hist is not None and not hist.empty and len(hist) >= 30:
                for dt_idx, row in hist.iterrows():
                    ohlcv.append(
                        {
                            "date": dt_idx.strftime("%Y-%m-%d"),
                            "close": round(float(row["Close"]), 2),
                        }
                    )
                source = "yfinance_live"
        except Exception:
            pass

    if not ohlcv:
        ohlcv = [{"date": b["date"], "close": b["close"]} for b in _generate_synthetic_ohlcv(bench_sym)]
        source = "synthetic_fallback"

    return {"symbol": bench_sym, "source": source, "ohlcv": ohlcv}


def fetch_fx_returns(pair: str = "USDINR=X", allow_live: bool = True) -> dict[str, Any]:
    """Fetch daily FX returns (e.g. USD/INR) to normalize cross-market portfolio returns to USD."""
    returns: dict[str, float] = {}
    last_rate: float | None = None
    source = "static_zero_drift_fallback"

    if allow_live:
        try:
            import yfinance as yf

            hist = yf.Ticker(pair).history(period="6mo", interval="1d")
            if hist is not None and not hist.empty and len(hist) >= 15:
                closes = [(dt_idx.strftime("%Y-%m-%d"), float(row["Close"])) for dt_idx, row in hist.iterrows()]
                for i in range(1, len(closes)):
                    prev_d, prev_p = closes[i - 1]
                    curr_d, curr_p = closes[i]
                    if prev_p > 0:
                        returns[curr_d] = (curr_p - prev_p) / prev_p
                last_rate = round(closes[-1][1], 4)
                source = "yfinance_live"
        except Exception:
            pass

    return {"pair": pair, "source": source, "last_rate": last_rate, "daily_returns": returns}


def fetch_market_snapshot(ticker: str, allow_live: bool = True) -> dict[str, Any]:
    """Fetch 6M daily OHLCV, valuation multiples, and news via yfinance, falling back cleanly offline."""
    sym = ticker.strip().upper()
    ohlcv: list[dict[str, Any]] = []
    news_items: list[dict[str, Any]] = []
    fundamentals_info: dict[str, Any] = {
        "currency": ticker_currency(sym),
        "multiples_source": "unavailable_offline",
    }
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
                fcf = _extract_safe_float(info.get("freeCashflow"))
                mcap = _extract_safe_float(info.get("marketCap"))
                fcf_yield = round(fcf / mcap, 4) if (fcf is not None and mcap and mcap > 0) else None
                ev_ebitda = _extract_safe_float(info.get("enterpriseToEbitda"))
                trailing_pe = _extract_safe_float(info.get("trailingPE"))
                forward_pe = _extract_safe_float(info.get("forwardPE"))
                price_to_book = _extract_safe_float(info.get("priceToBook"))
                has_multiples = any(
                    v is not None for v in (trailing_pe, forward_pe, price_to_book, ev_ebitda, fcf_yield)
                )
                fundamentals_info = {
                    "currency": str(info.get("currency") or ticker_currency(sym)),
                    "sector": info.get("sector"),
                    "trailing_pe": trailing_pe,
                    "forward_pe": forward_pe,
                    "price_to_book": price_to_book,
                    "ev_to_ebitda": ev_ebitda,
                    "fcf_yield": fcf_yield,
                    "dividend_yield": _extract_safe_float(info.get("dividendYield")),
                    "market_cap": mcap,
                    "profit_margins": _extract_safe_float(info.get("profitMargins")),
                    "revenue_growth": _extract_safe_float(info.get("revenueGrowth")),
                    "debt_to_equity": _extract_safe_float(info.get("debtToEquity")),
                    "multiples_source": "yfinance_live" if has_multiples else "unavailable",
                }
        except Exception:
            pass

    if not ohlcv:
        ohlcv = _generate_synthetic_ohlcv(sym)
        data_source = "synthetic_fallback"

    closes = [bar["close"] for bar in ohlcv]
    valuation = compute_valuation_metrics(closes)
    technicals = compute_technical_indicators(closes, ohlcv=ohlcv)

    if not news_items:
        news_items = _generate_sample_news(sym, valuation["return_30d"])
    sentiment = compute_news_sentiment(news_items)

    return {
        "ticker": sym,
        "currency": fundamentals_info.get("currency") or ticker_currency(sym),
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


def compute_technical_indicators(
    closes: list[float], ohlcv: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    last_close = closes[-1]
    window20 = closes[-min(20, len(closes)) :]
    sma20 = sum(window20) / len(window20)
    sma50 = sum(closes[-min(50, len(closes)) :]) / min(50, len(closes))
    ema20_vals = _ema_series(closes, 20)
    ema50_vals = _ema_series(closes, 50)
    ema20 = ema20_vals[-1]
    ema50 = ema50_vals[-1]

    bb_var = sum((x - sma20) ** 2 for x in window20) / max(1, len(window20))
    bb_std = math.sqrt(bb_var)
    bb_upper = sma20 + 2.0 * bb_std
    bb_lower = sma20 - 2.0 * bb_std

    if ohlcv and len(ohlcv) >= 2:
        trs: list[float] = []
        for i in range(1, len(ohlcv)):
            hi = float(ohlcv[i]["high"])
            lo = float(ohlcv[i]["low"])
            prev_c = float(ohlcv[i - 1]["close"])
            trs.append(max(hi - lo, abs(hi - prev_c), abs(lo - prev_c)))
        atr_slice = trs[-min(14, len(trs)) :]
        atr14 = sum(atr_slice) / len(atr_slice)
    else:
        diffs = [abs(closes[i] - closes[i - 1]) for i in range(1, len(closes))]
        atr_slice = diffs[-min(14, len(diffs)) :] or [0.0]
        atr14 = sum(atr_slice) / len(atr_slice)

    period_high = max(closes)
    period_low = min(closes)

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
        "bb_upper": round(bb_upper, 2),
        "bb_lower": round(bb_lower, 2),
        "atr14": round(atr14, 2),
        "period_high": round(period_high, 2),
        "period_low": round(period_low, 2),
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
            "sortino_ratio": 0.0,
            "var_95": 0.0,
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

    downside_sq = [min(0.0, r) ** 2 for r in daily_returns]
    downside_vol = math.sqrt(sum(downside_sq) / max(1, len(downside_sq))) * math.sqrt(252)
    sortino = (ann_return - risk_free) / downside_vol if downside_vol > 1e-9 else 0.0

    sorted_r = sorted(daily_returns)
    var_idx = max(0, int(0.05 * len(sorted_r)))
    var_95 = sorted_r[var_idx]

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
        "sortino_ratio": round(sortino, 3),
        "var_95": round(var_95, 4),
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

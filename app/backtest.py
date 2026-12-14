from __future__ import annotations

from typing import Any

from app.agents import _analyze_technical, _analyze_valuation
from app.market import compute_technical_indicators, compute_valuation_metrics


def run_walk_forward_backtest(
    ohlcv: list[dict[str, Any]],
    ticker: str,
    window: int = 50,
    horizon: int = 5,
) -> dict[str, Any]:
    """
    Evaluate rolling walk-forward Technical + Valuation signals with zero look-ahead bias.
    """
    closes = [float(b["close"]) for b in ohlcv]
    if len(closes) < window + horizon + 2:
        return {
            "ticker": ticker.upper(),
            "observations": 0,
            "hit_rate_pct": 0.0,
            "strategy_return_pct": 0.0,
            "buy_hold_return_pct": 0.0,
            "horizon_days": horizon,
        }

    correct = 0
    total = 0
    strategy_equity = 1.0
    for idx in range(window, len(closes) - horizon, horizon):
        hist_closes = closes[: idx + 1]
        hist_bars = ohlcv[: idx + 1]
        tech = compute_technical_indicators(hist_closes, ohlcv=hist_bars)
        val = compute_valuation_metrics(hist_closes)

        t_agent = _analyze_technical(ticker, tech)
        v_agent = _analyze_valuation(ticker, val)
        combined = 0.55 * t_agent["score"] + 0.45 * v_agent["score"]
        predicted_up = combined > 0

        fwd_ret = (closes[idx + horizon] - closes[idx]) / closes[idx]
        actual_up = fwd_ret >= 0
        if predicted_up == actual_up:
            correct += 1
        total += 1
        strategy_equity *= 1.0 + (fwd_ret if predicted_up else -fwd_ret)

    buy_hold = (closes[-1] - closes[window]) / closes[window]
    hit_rate = (correct / total * 100.0) if total > 0 else 0.0

    return {
        "ticker": ticker.upper(),
        "observations": total,
        "correct_calls": correct,
        "hit_rate_pct": round(hit_rate, 2),
        "strategy_return_pct": round((strategy_equity - 1.0) * 100.0, 2),
        "buy_hold_return_pct": round(buy_hold * 100.0, 2),
        "horizon_days": horizon,
    }

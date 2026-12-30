from __future__ import annotations

import math
import random
from typing import Any

from app.agents import _analyze_technical, _analyze_valuation
from app.config import DEFAULT_COST_BPS
from app.market import benchmark_symbol_for, compute_technical_indicators, compute_valuation_metrics, fetch_benchmark_ohlcv


def _bootstrap_excess_p_value(excess_rets: list[float], n_boot: int = 400, seed: int = 42) -> float:
    """One-sided bootstrap p-value testing H0: mean(strategy - buy_hold) <= 0."""
    n = len(excess_rets)
    if n < 3:
        return 1.0
    rng = random.Random(seed)
    observed = sum(excess_rets) / n
    if observed <= 0:
        return 1.0
    centered = [x - observed for x in excess_rets]
    exceed = 0
    for _ in range(n_boot):
        sample_mean = sum(rng.choice(centered) for _ in range(n)) / n
        if sample_mean >= observed:
            exceed += 1
    return round(exceed / n_boot, 4)


def run_walk_forward_backtest(
    ohlcv: list[dict[str, Any]],
    ticker: str,
    window: int = 50,
    horizon: int = 5,
    cost_bps: float = DEFAULT_COST_BPS,
    hold_deadband: float = 0.15,
    allow_live_benchmark: bool = False,
    benchmark_ohlcv: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Strict Point-in-Time (PIT) walk-forward backtest using ONLY historical OHLCV up to index `idx`.
    Excludes static RAG filings, live news, and current valuation multiples to prevent look-ahead bias.
    """
    closes = [float(b["close"]) for b in ohlcv]
    dates = [str(b["date"]) for b in ohlcv]
    bench_sym = benchmark_symbol_for(ticker)

    if len(closes) < window + horizon + 2:
        return {
            "ticker": ticker.upper(),
            "pit_mode": True,
            "excluded_lookahead_sources": ["static_rag_filings", "live_news_sentiment", "current_multiples"],
            "benchmark_symbol": bench_sym,
            "observations": 0,
            "active_trades": 0,
            "hit_rate_pct": 0.0,
            "strategy_return_pct": 0.0,
            "gross_strategy_return_pct": 0.0,
            "buy_hold_return_pct": 0.0,
            "benchmark_return_pct": 0.0,
            "cost_bps": cost_bps,
            "turnover_pct": 0.0,
            "net_sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "bootstrap_p_value": 1.0,
            "horizon_days": horizon,
        }

    cost_rate = max(0.0, float(cost_bps)) / 10000.0
    correct = 0
    active_trades = 0
    total = 0
    gross_eq = 1.0
    net_eq = 1.0
    peak_eq = 1.0
    max_dd = 0.0
    prev_pos = 0  # +1 long, 0 flat (HOLD deadband), -1 short
    turnover_sum = 0.0
    net_period_rets: list[float] = []
    bh_period_rets: list[float] = []

    for idx in range(window, len(closes) - horizon, horizon):
        # Point-in-time slice only (zero look-ahead)
        hist_closes = closes[: idx + 1]
        hist_bars = ohlcv[: idx + 1]
        tech = compute_technical_indicators(hist_closes, ohlcv=hist_bars)
        val = compute_valuation_metrics(hist_closes)

        t_agent = _analyze_technical(ticker, tech)
        v_agent = _analyze_valuation(ticker, val, fundamentals_info={})
        combined = 0.55 * t_agent["score"] + 0.45 * v_agent["score"]

        if combined >= hold_deadband:
            pos = 1
        elif combined <= -hold_deadband:
            pos = -1
        else:
            pos = 0

        fwd_ret = (closes[idx + horizon] - closes[idx]) / closes[idx]
        gross_r = pos * fwd_ret
        turn = abs(pos - prev_pos)
        fee = turn * cost_rate
        net_r = gross_r - fee

        turnover_sum += turn
        prev_pos = pos
        if pos != 0:
            active_trades += 1
            actual_up = fwd_ret >= 0
            if (pos > 0) == actual_up:
                correct += 1
        total += 1

        gross_eq *= 1.0 + gross_r
        net_eq *= 1.0 + net_r
        if net_eq > peak_eq:
            peak_eq = net_eq
        dd = (net_eq - peak_eq) / peak_eq
        if dd < max_dd:
            max_dd = dd

        net_period_rets.append(net_r)
        bh_period_rets.append(fwd_ret)

    # Buy & Hold return over matching window
    end_idx = window + (total * horizon) if total > 0 else len(closes) - 1
    end_idx = min(end_idx, len(closes) - 1)
    buy_hold = (closes[end_idx] - closes[window]) / closes[window]

    # Benchmark return (SPY / ^NSEI) aligned by start/end dates
    bench_source = "none"
    bench_ret = 0.0
    if benchmark_ohlcv is None and allow_live_benchmark:
        b_data = fetch_benchmark_ohlcv(ticker, allow_live=True)
        benchmark_ohlcv = b_data["ohlcv"]
        bench_source = b_data["source"]
    elif benchmark_ohlcv is None:
        b_data = fetch_benchmark_ohlcv(ticker, allow_live=False)
        benchmark_ohlcv = b_data["ohlcv"]
        bench_source = b_data["source"]
    else:
        bench_source = "provided"

    if benchmark_ohlcv:
        b_map = {str(b["date"]): float(b["close"]) for b in benchmark_ohlcv}
        start_d, end_d = dates[window], dates[end_idx]
        sorted_b = sorted(b_map.keys())
        s_match = next((d for d in sorted_b if d >= start_d), sorted_b[0])
        e_match = next((d for d in reversed(sorted_b) if d <= end_d), sorted_b[-1])
        if b_map[s_match] > 0:
            bench_ret = (b_map[e_match] - b_map[s_match]) / b_map[s_match]

    hit_rate = (correct / active_trades * 100.0) if active_trades > 0 else 0.0
    periods_per_year = 252.0 / max(1, horizon)
    if net_period_rets:
        mean_p = sum(net_period_rets) / len(net_period_rets)
        var_p = sum((r - mean_p) ** 2 for r in net_period_rets) / max(1, len(net_period_rets) - 1)
        ann_vol = math.sqrt(var_p) * math.sqrt(periods_per_year)
        ann_ret = mean_p * periods_per_year
        net_sharpe = (ann_ret - 0.04) / ann_vol if ann_vol > 1e-9 else 0.0
    else:
        net_sharpe = 0.0

    excess = [s - b for s, b in zip(net_period_rets, bh_period_rets)]
    p_val = _bootstrap_excess_p_value(excess)
    turnover_pct = (turnover_sum / max(1, total)) * 100.0

    return {
        "ticker": ticker.upper(),
        "pit_mode": True,
        "excluded_lookahead_sources": ["static_rag_filings", "live_news_sentiment", "current_multiples"],
        "benchmark_symbol": bench_sym,
        "benchmark_source": bench_source,
        "observations": total,
        "active_trades": active_trades,
        "correct_calls": correct,
        "hit_rate_pct": round(hit_rate, 2),
        "gross_strategy_return_pct": round((gross_eq - 1.0) * 100.0, 2),
        "strategy_return_pct": round((net_eq - 1.0) * 100.0, 2),
        "buy_hold_return_pct": round(buy_hold * 100.0, 2),
        "benchmark_return_pct": round(bench_ret * 100.0, 2),
        "cost_bps": round(float(cost_bps), 1),
        "turnover_pct": round(turnover_pct, 1),
        "net_sharpe": round(net_sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "bootstrap_p_value": p_val,
        "horizon_days": horizon,
        "hold_deadband": hold_deadband,
    }

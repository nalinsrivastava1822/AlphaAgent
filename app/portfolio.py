from __future__ import annotations

import math
import sqlite3
from typing import Any

import numpy as np

from app.agents import run_multi_agent_analysis
from app.config import find_company_filing, get_risk_profile
from app.market import fetch_fx_returns, fetch_market_snapshot, ticker_currency
from app.rag import SemanticRAGIndex


def _daily_returns_map(ohlcv: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for i in range(1, len(ohlcv)):
        prev = float(ohlcv[i - 1]["close"])
        curr = float(ohlcv[i]["close"])
        if prev > 0:
            out[str(ohlcv[i]["date"])] = (curr - prev) / prev
    return out


def _ledoit_wolf_shrinkage(returns_matrix: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """
    Exact Ledoit & Wolf (2004) analytical shrinkage toward scaled identity matrix μI.
    Expects shape (T, N) of daily returns; returns annualized (shrunk_cov, delta, sample_cond, shrunk_cond).
    """
    t_obs, n_assets = returns_matrix.shape
    if t_obs < 5 or n_assets < 2:
        sample = np.cov(returns_matrix, rowvar=False, ddof=1) if t_obs >= 2 else np.eye(n_assets) * 1e-4
        sample = np.atleast_2d(sample)
        ann = sample * 252.0
        cond = float(np.linalg.cond(ann + np.eye(n_assets) * 1e-8))
        return ann, 0.0, round(cond, 2), round(cond, 2)

    x = returns_matrix - np.mean(returns_matrix, axis=0, keepdims=True)
    sample = (x.T @ x) / t_obs
    mu = float(np.trace(sample) / n_assets)
    target = mu * np.eye(n_assets)

    delta_sq = float(np.sum((sample - target) ** 2))
    if delta_sq <= 1e-18:
        ann = target * 252.0
        return ann, 1.0, 1.0, 1.0

    # Asymptotic variance estimate b_bar^2 = (1/T^2) * sum_t || x_t x_t^T - S ||_F^2
    x_sq_norm = np.sum(x ** 2, axis=1)
    b_bar_sq = float(np.sum(x_sq_norm ** 2) - t_obs * np.sum(sample ** 2)) / (t_obs ** 2)
    b_sq = min(max(0.0, b_bar_sq), delta_sq)
    shrink_delta = float(b_sq / delta_sq)

    shrunk = (1.0 - shrink_delta) * sample + shrink_delta * target
    ann_sample = sample * 252.0
    ann_shrunk = shrunk * 252.0
    sample_cond = float(np.linalg.cond(ann_sample + np.eye(n_assets) * 1e-8))
    shrunk_cond = float(np.linalg.cond(ann_shrunk + np.eye(n_assets) * 1e-8))
    return ann_shrunk, round(shrink_delta, 4), round(sample_cond, 2), round(shrunk_cond, 2)


def _black_litterman_weights(
    sigma: np.ndarray,
    scores: np.ndarray,
    confidences: np.ndarray,
    risk_aversion: float,
    tau: float = 0.05,
    view_scale: float = 0.14,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed-form Black-Litterman posterior mapping agent consensus scores as views Q with uncertainty Ω.
    Returns (normalized_weights, posterior_returns).
    """
    n = sigma.shape[0]
    reg_sigma = sigma + np.eye(n) * 1e-6
    w_mkt = np.ones(n) / n
    pi = risk_aversion * (reg_sigma @ w_mkt)  # implied equilibrium prior returns

    # Each agent consensus produces an absolute view on asset i relative to equilibrium prior
    p_mat = np.eye(n)
    q_vec = pi + scores * view_scale
    diag_prior = np.diag(tau * (p_mat @ reg_sigma @ p_mat.T))
    # Lower confidence => larger Ω variance => posterior stays closer to equilibrium prior
    conf_clamped = np.clip(confidences, 0.15, 0.98)
    omega = np.diag(np.maximum(1e-6, diag_prior * ((1.0 - conf_clamped) / conf_clamped)))

    inv_tau_sigma = np.linalg.inv(tau * reg_sigma)
    inv_omega = np.linalg.inv(omega)
    post_precision = inv_tau_sigma + p_mat.T @ inv_omega @ p_mat
    post_mu = np.linalg.inv(post_precision) @ (inv_tau_sigma @ pi + p_mat.T @ inv_omega @ q_vec)

    raw_w = np.linalg.inv(risk_aversion * reg_sigma) @ post_mu
    gross = float(np.sum(np.abs(raw_w))) or 1.0
    norm_w = raw_w / gross
    return norm_w, post_mu


def _normalize_weights(
    tickers: list[str],
    scores: dict[str, float],
    vols: dict[str, float],
    strategy: str,
    vol_exp: float,
) -> dict[str, float]:
    raw: dict[str, float] = {}
    if strategy == "long_short":
        for sym in tickers:
            raw[sym] = scores[sym] / (vols[sym] ** vol_exp)
        gross = sum(abs(v) for v in raw.values()) or 1.0
        return {sym: round(raw[sym] / gross, 4) for sym in tickers}

    bulls = [sym for sym in tickers if scores[sym] > 0]
    if bulls:
        for sym in tickers:
            raw[sym] = (scores[sym] / (vols[sym] ** vol_exp)) if scores[sym] > 0 else 0.0
    else:
        for sym in tickers:
            raw[sym] = max(0.05, 1.0 + scores[sym]) / (vols[sym] ** vol_exp)
    total = sum(raw.values()) or 1.0
    return {sym: round(raw[sym] / total, 4) for sym in tickers}


def _simulate_equity_curve(
    dates: list[str],
    tickers: list[str],
    returns_by_ticker: dict[str, dict[str, float]],
    weights: dict[str, float],
) -> tuple[list[float], list[float], dict[str, float]]:
    if not dates:
        return [], [], {
            "total_return_pct": 0.0,
            "annualized_vol_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "final_equity": 100.0,
        }

    daily_rets: list[float] = []
    equity_curve: list[float] = []
    eq = 100.0
    peak = 100.0
    max_dd = 0.0

    for d in dates:
        r_t = sum(weights[sym] * returns_by_ticker[sym].get(d, 0.0) for sym in tickers)
        daily_rets.append(r_t)
        eq = max(0.01, eq * (1.0 + r_t))
        equity_curve.append(round(eq, 2))
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak
        if dd < max_dd:
            max_dd = dd

    n = len(daily_rets)
    mean_r = sum(daily_rets) / n
    var_r = sum((r - mean_r) ** 2 for r in daily_rets) / max(1, n - 1)
    ann_vol = math.sqrt(var_r) * math.sqrt(252)
    ann_ret = mean_r * 252
    sharpe = (ann_ret - 0.04) / ann_vol if ann_vol > 1e-9 else 0.0

    stats = {
        "total_return_pct": round((eq / 100.0 - 1.0) * 100.0, 2),
        "annualized_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "final_equity": round(eq, 2),
    }
    return equity_curve, daily_rets, stats


def _rolling_sharpe(daily_rets: list[float], window: int = 30) -> list[float | None]:
    if len(daily_rets) < window:
        return [None] * len(daily_rets)
    out: list[float | None] = [None] * (window - 1)
    for i in range(window - 1, len(daily_rets)):
        slice_r = daily_rets[i - window + 1 : i + 1]
        mean_r = sum(slice_r) / window
        var_r = sum((r - mean_r) ** 2 for r in slice_r) / max(1, window - 1)
        ann_vol = math.sqrt(var_r) * math.sqrt(252)
        ann_ret = mean_r * 252
        sr = (ann_ret - 0.04) / ann_vol if ann_vol > 1e-9 else 0.0
        out.append(round(max(-6.0, min(6.0, sr)), 3))
    return out


def construct_alpha_portfolio(
    tickers: list[str],
    conn: sqlite3.Connection | None = None,
    strategy: str = "long_only",
    allow_live_data: bool = True,
    llm_provider: str = "local",
    risk_profile: str = "risk_neutral",
) -> dict[str, Any]:
    """
    Construct cross-market FX-normalized portfolio using Ledoit-Wolf shrinkage and
    supports long_only, long_short, and black_litterman optimization + ablation replay.
    """
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tickers:
        sym = raw.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            cleaned.append(sym)

    if len(cleaned) < 2:
        raise ValueError("Provide at least 2 distinct tickers to construct a portfolio.")
    if len(cleaned) > 12:
        raise ValueError("Portfolio builder supports up to 12 tickers per run.")

    profile_key, profile = get_risk_profile(risk_profile)
    vol_exp = float(profile["vol_exponent"])
    risk_aversion = float(profile["bl_risk_aversion"])

    currencies = {ticker_currency(sym) for sym in cleaned}
    is_mixed_fx = len(currencies) > 1
    base_currency = "USD" if is_mixed_fx else next(iter(currencies))
    fx_info = fetch_fx_returns("USDINR=X", allow_live=allow_live_data) if is_mixed_fx else {
        "pair": None,
        "source": "not_needed",
        "last_rate": None,
        "daily_returns": {},
    }
    fx_rets: dict[str, float] = fx_info["daily_returns"]

    analyses: dict[str, dict[str, Any]] = {}
    returns_by_ticker: dict[str, dict[str, float]] = {}
    vols: dict[str, float] = {}
    ann_returns: dict[str, float] = {}

    for sym in cleaned:
        filing = find_company_filing(sym)
        if filing is not None:
            rag = (
                SemanticRAGIndex.from_file_cached(filing, conn=conn, doc_id=filing.name)
                if conn is not None
                else SemanticRAGIndex.from_file(filing, doc_id=filing.name)
            )
            doc_name = f"{filing.name} (Official Filing)"
        else:
            rag = SemanticRAGIndex.from_ticker_fallback(sym)
            doc_name = "Built-in Brief"

        market = fetch_market_snapshot(sym, allow_live=allow_live_data)
        res = run_multi_agent_analysis(
            ticker=sym,
            market=market,
            rag_index=rag,
            llm_provider=llm_provider,
            risk_profile=profile_key,
        )
        res["document_name"] = doc_name
        analyses[sym] = res

        raw_rets = _daily_returns_map(market["ohlcv"])
        # FX-normalize INR returns into USD when constructing a mixed US+India basket
        if is_mixed_fx and ticker_currency(sym) == "INR":
            norm_rets = {
                d: ((1.0 + r) / (1.0 + fx_rets.get(d, 0.0))) - 1.0
                for d, r in raw_rets.items()
            }
        else:
            norm_rets = raw_rets

        returns_by_ticker[sym] = norm_rets
        if norm_rets:
            vals = list(norm_rets.values())
            mean_r = sum(vals) / len(vals)
            var_r = sum((x - mean_r) ** 2 for x in vals) / max(1, len(vals) - 1)
            vols[sym] = max(0.05, math.sqrt(var_r) * math.sqrt(252))
            ann_returns[sym] = mean_r * 252
        else:
            vols[sym] = max(0.05, float(market["valuation"]["annualized_volatility"]))
            ann_returns[sym] = float(market["valuation"]["annualized_return"])

    # Align trading dates across basket
    date_sets = [set(returns_by_ticker[sym].keys()) for sym in cleaned]
    aligned_dates = sorted(set.intersection(*date_sets)) if date_sets else []
    alignment_mode = "inner_intersection"
    if len(aligned_dates) < 20 and date_sets:
        aligned_dates = sorted(set.union(*date_sets))
        alignment_mode = "union_zero_filled"

    # Build aligned (T, N) returns matrix for Ledoit-Wolf covariance shrinkage
    ret_matrix = np.array(
        [[returns_by_ticker[sym].get(d, 0.0) for sym in cleaned] for d in aligned_dates],
        dtype=float,
    ) if aligned_dates else np.zeros((2, len(cleaned)))

    lw_cov, shrink_delta, sample_cond, shrunk_cond = _ledoit_wolf_shrinkage(ret_matrix)
    stds = np.sqrt(np.maximum(1e-10, np.diag(lw_cov)))
    corr_mat = np.clip(lw_cov / np.outer(stds, stds), -0.99, 0.99)
    np.fill_diagonal(corr_mat, 1.0)
    corr = [[round(float(corr_mat[i, j]), 3) for j in range(len(cleaned))] for i in range(len(cleaned))]

    clean_strategy = strategy if strategy in {"long_only", "long_short", "black_litterman"} else "long_only"
    consensus_scores = {sym: float(analyses[sym]["consensus"]["score"]) for sym in cleaned}
    bl_posterior_returns: dict[str, float] | None = None

    if clean_strategy == "black_litterman":
        score_vec = np.array([consensus_scores[sym] for sym in cleaned], dtype=float)
        conf_vec = np.array(
            [max(0.2, float(analyses[sym]["consensus"]["agreement_pct"]) / 100.0) for sym in cleaned],
            dtype=float,
        )
        norm_w, post_mu = _black_litterman_weights(lw_cov, score_vec, conf_vec, risk_aversion=risk_aversion)
        weights = {cleaned[i]: round(float(norm_w[i]), 4) for i in range(len(cleaned))}
        bl_posterior_returns = {cleaned[i]: round(float(post_mu[i]) * 100.0, 2) for i in range(len(cleaned))}
    else:
        weights = _normalize_weights(cleaned, consensus_scores, vols, clean_strategy, vol_exp)

    # Single-agent ablation weight sets (inspired by AlphaAgents §3.2 & §4.3)
    base_ablation_strat = "long_short" if clean_strategy in {"long_short", "black_litterman"} else "long_only"
    fund_scores = {
        sym: float(next(a["post_debate_score"] for a in analyses[sym]["analysts"] if a["agent"] == "fundamental"))
        for sym in cleaned
    }
    val_scores = {
        sym: float(next(a["post_debate_score"] for a in analyses[sym]["analysts"] if a["agent"] == "valuation"))
        for sym in cleaned
    }
    ew_weights = {sym: round(1.0 / len(cleaned), 4) for sym in cleaned}
    fund_weights = _normalize_weights(cleaned, fund_scores, vols, base_ablation_strat, vol_exp)
    val_weights = _normalize_weights(cleaned, val_scores, vols, base_ablation_strat, vol_exp)

    w_vec = np.array([weights[s] for s in cleaned], dtype=float)
    mu_vec = np.array([ann_returns[s] for s in cleaned], dtype=float)
    port_return = float(w_vec @ mu_vec)
    port_vol = float(np.sqrt(max(0.0, float(w_vec @ lw_cov @ w_vec))))
    port_sharpe = (port_return - 0.04) / port_vol if port_vol > 1e-9 else 0.0

    ma_curve, ma_rets, ma_stats = _simulate_equity_curve(aligned_dates, cleaned, returns_by_ticker, weights)
    ew_curve, ew_rets, ew_stats = _simulate_equity_curve(aligned_dates, cleaned, returns_by_ticker, ew_weights)
    fn_curve, _fn_rets, fn_stats = _simulate_equity_curve(aligned_dates, cleaned, returns_by_ticker, fund_weights)
    vl_curve, _vl_rets, vl_stats = _simulate_equity_curve(aligned_dates, cleaned, returns_by_ticker, val_weights)

    roll_win = min(30, max(10, len(aligned_dates) // 3)) if aligned_dates else 30
    rolling_ma = _rolling_sharpe(ma_rets, window=roll_win)
    rolling_ew = _rolling_sharpe(ew_rets, window=roll_win)

    allocations = [
        {
            "ticker": sym,
            "weight": weights[sym],
            "weight_pct": round(weights[sym] * 100.0, 2),
            "side": "LONG" if weights[sym] > 0 else ("SHORT" if weights[sym] < 0 else "HOLD"),
            "recommendation": analyses[sym]["consensus"]["recommendation"],
            "consensus_score": analyses[sym]["consensus"]["score"],
            "annualized_return_pct": round(ann_returns[sym] * 100.0, 2),
            "annualized_volatility_pct": round(vols[sym] * 100.0, 2),
            "bl_posterior_return_pct": bl_posterior_returns[sym] if bl_posterior_returns else None,
            "document_name": analyses[sym]["document_name"],
        }
        for sym in cleaned
    ]
    allocations.sort(key=lambda a: abs(a["weight"]), reverse=True)

    return {
        "strategy": clean_strategy,
        "risk_profile": profile_key,
        "risk_profile_label": profile["label"],
        "base_currency": base_currency,
        "fx_normalization": {
            "applied": is_mixed_fx,
            "pair": fx_info["pair"],
            "source": fx_info["source"],
            "last_rate": fx_info["last_rate"],
        },
        "covariance_shrinkage": {
            "method": "ledoit_wolf_scaled_identity",
            "shrinkage_intensity": shrink_delta,
            "sample_condition_number": sample_cond,
            "shrunk_condition_number": shrunk_cond,
        },
        "tickers": cleaned,
        "allocations": allocations,
        "portfolio_metrics": {
            "expected_annual_return_pct": round(port_return * 100.0, 2),
            "annualized_volatility_pct": round(port_vol * 100.0, 2),
            "sharpe_ratio": round(port_sharpe, 3),
            "gross_exposure_pct": round(sum(abs(w) for w in w_vec) * 100.0, 2),
            "net_exposure_pct": round(sum(w_vec) * 100.0, 2),
        },
        "correlation_matrix": corr,
        "ablation_backtest": {
            "dates": aligned_dates,
            "alignment_mode": alignment_mode,
            "rolling_window_days": roll_win,
            "note": "Fixed-weight historical replay using current analyst scores (in-sample ablation, not live forward returns).",
            "equity_curves": {
                "multi_agent": ma_curve,
                "equal_weight": ew_curve,
                "fundamental_only": fn_curve,
                "valuation_only": vl_curve,
            },
            "rolling_sharpe": {
                "multi_agent": rolling_ma,
                "equal_weight": rolling_ew,
            },
            "summary": [
                {"key": "multi_agent", "label": f"Multi-Agent ({clean_strategy.replace('_', '-')})", **ma_stats},
                {"key": "equal_weight", "label": "Equal-Weight Benchmark", **ew_stats},
                {"key": "fundamental_only", "label": "Fundamental-Only", **fn_stats},
                {"key": "valuation_only", "label": "Valuation-Only", **vl_stats},
            ],
        },
    }

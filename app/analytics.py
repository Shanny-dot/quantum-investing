"""Financial analytics engine for O-UVC (SRS Section 5).

Computes aligned returns, O-UVC calculated Financial Beta against a chosen
benchmark, volatility, downside deviation, covariance/correlation matrices,
Sharpe ratio, max drawdown, and liquidity metrics, alongside explicit formula
and assumption disclosures.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.config import settings
from app.schemas import ReturnMethod


METRIC_DEFINITIONS: dict[str, dict[str, str]] = {
    "financial_beta": {
        "name": "Financial Beta (O-UVC Calculated)",
        "formula": "Cov(R_i, R_m) / Var(R_m) on aligned return series (sample ddof=1)",
        "units": "Dimensionless ratio",
        "assumptions": "Computed strictly from aligned trading sessions over the selected window; separated from provider-supplied beta and QAOA beta angle.",
    },
    "annualized_return": {
        "name": "Annualized Mean Return",
        "formula": "mean(R_daily) * 252 (simple) or exp(mean(r_log) * 252) - 1",
        "units": "Decimal / % per annum",
        "assumptions": "Assumes 252 trading sessions per year; historical mean is not a forecast of future returns.",
    },
    "annualized_volatility": {
        "name": "Annualized Volatility",
        "formula": "std(R_daily, ddof=1) * sqrt(252)",
        "units": "Decimal / % per annum",
        "assumptions": "Assumes i.i.d. daily returns across 252 trading sessions per year.",
    },
    "downside_deviation": {
        "name": "Annualized Downside Deviation",
        "formula": "sqrt(mean(min(R_daily, 0)^2)) * sqrt(252)",
        "units": "Decimal / % per annum",
        "assumptions": "Target minimum acceptable daily return MAR = 0%.",
    },
    "sharpe_ratio": {
        "name": "Sharpe Ratio",
        "formula": "(Annualized_Return - Risk_Free_Rate) / Annualized_Volatility",
        "units": "Dimensionless",
        "assumptions": "Uses explicitly configured annual risk-free rate.",
    },
    "max_drawdown": {
        "name": "Maximum Drawdown",
        "formula": "min_t (Value_t / max_{s <= t} Value_s - 1)",
        "units": "Decimal / % (non-positive)",
        "assumptions": "Measured peak-to-trough on aligned adjusted prices over the selected window.",
    },
}


def compute_returns(prices: pd.DataFrame | pd.Series, method: ReturnMethod) -> pd.DataFrame | pd.Series:
    if method == ReturnMethod.LOG:
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()


def max_drawdown_from_prices(price_series: pd.Series) -> float:
    if len(price_series) < 2:
        return 0.0
    running_max = price_series.cummax()
    drawdown = (price_series / running_max) - 1.0
    return float(drawdown.min())


def calculate_financial_beta(stock_returns: pd.Series, bench_returns: pd.Series) -> tuple[float | None, str | None]:
    """Compute beta_i = Cov(R_i, R_m) / Var(R_m) with safe edge-case handling."""
    aligned = pd.concat([stock_returns, bench_returns], axis=1).dropna()
    if len(aligned) < 3:
        return None, "Insufficient return observations (< 3) to estimate beta reliably."
    r_i = aligned.iloc[:, 0].to_numpy(dtype=float)
    r_m = aligned.iloc[:, 1].to_numpy(dtype=float)
    var_m = float(np.var(r_m, ddof=1))
    if var_m <= 1e-14:
        return None, "Benchmark return variance is zero over selected window; beta undefined."
    cov_im = float(np.cov(r_i, r_m, ddof=1)[0, 1])
    return cov_im / var_m, None


def compute_universe_analytics(
    market_bundle: dict[str, Any],
    return_method: ReturnMethod = ReturnMethod.SIMPLE,
    risk_free_rate: float = 0.04,
) -> dict[str, Any]:
    """Compute stock-level and cross-asset analytics from aligned market data."""
    prices_df: pd.DataFrame = market_bundle["prices_df"]
    volumes_df: pd.DataFrame = market_bundle["volumes_df"]
    bench_series: pd.Series = market_bundle["benchmark_series"]
    tickers: list[str] = market_bundle["included_tickers"]
    meta_map: dict[str, dict[str, Any]] = market_bundle["stock_metadata"]

    stock_rets: pd.DataFrame = compute_returns(prices_df[tickers], return_method)  # type: ignore[assignment]
    bench_rets: pd.Series = compute_returns(bench_series, return_method)  # type: ignore[assignment]

    # Align return indices
    common_idx = stock_rets.index.intersection(bench_rets.index)
    stock_rets = stock_rets.loc[common_idx]
    bench_rets = bench_rets.loc[common_idx]
    n_ret = len(stock_rets)
    td = settings.trading_days_per_year
    calc_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if n_ret < 2:
        raise ValueError(
            f"Need at least 2 return observations (3 price sessions) after alignment; got {n_ret} return observations."
        )

    # Annualized expected returns vector mu and covariance matrix Sigma
    mean_daily = stock_rets.mean(axis=0)
    if return_method == ReturnMethod.LOG:
        ann_returns = np.exp(mean_daily * td) - 1.0
    else:
        ann_returns = mean_daily * td

    cov_daily = stock_rets.cov(ddof=1)
    cov_annual = cov_daily * td
    corr_matrix = stock_rets.corr()

    # Benchmark metrics
    bench_cum = float((bench_series.iloc[-1] / bench_series.iloc[0]) - 1.0)
    bench_mean_d = float(bench_rets.mean())
    bench_ann_ret = float(np.exp(bench_mean_d * td) - 1.0) if return_method == ReturnMethod.LOG else float(bench_mean_d * td)
    bench_ann_vol = float(bench_rets.std(ddof=1) * np.sqrt(td))
    bench_sharpe = ((bench_ann_ret - risk_free_rate) / bench_ann_vol) if bench_ann_vol > 1e-12 else None
    bench_mdd = max_drawdown_from_prices(bench_series)

    stock_metrics: list[dict[str, Any]] = []
    betas_map: dict[str, float] = {}

    for t in tickers:
        s_price = prices_df[t]
        s_ret = stock_rets[t]
        cum_ret = float((s_price.iloc[-1] / s_price.iloc[0]) - 1.0)
        ann_ret = float(ann_returns[t])
        ann_vol = float(s_ret.std(ddof=1) * np.sqrt(td))
        downside = float(np.sqrt(np.mean(np.minimum(s_ret.to_numpy(dtype=float), 0.0) ** 2)) * np.sqrt(td))
        sharpe = ((ann_ret - risk_free_rate) / ann_vol) if ann_vol > 1e-12 else None
        mdd = max_drawdown_from_prices(s_price)
        beta_val, beta_warn = calculate_financial_beta(s_ret, bench_rets)
        betas_map[t] = float(beta_val) if beta_val is not None else 1.0

        avg_vol_shares = float(volumes_df[t].mean()) if t in volumes_df.columns else 0.0
        avg_dollar_vol_m = float((volumes_df[t] * s_price).mean() / 1_000_000.0) if t in volumes_df.columns else 0.0

        meta = meta_map.get(t, {})
        stock_metrics.append(
            {
                "ticker": t,
                "company": meta.get("company", t),
                "sector": meta.get("sector", "Unknown"),
                "exchange": meta.get("exchange", "Unknown"),
                "currency": meta.get("currency", "USD"),
                "latest_price": round(float(s_price.iloc[-1]), 4),
                "cumulative_return": round(cum_ret, 6),
                "annualized_return": round(ann_ret, 6),
                "annualized_volatility": round(ann_vol, 6),
                "downside_deviation": round(downside, 6),
                "sharpe_ratio": round(sharpe, 4) if sharpe is not None else None,
                "max_drawdown": round(mdd, 6),
                "calculated_beta": round(beta_val, 4) if beta_val is not None else None,
                "beta_warning": beta_warn,
                "provider_beta": meta.get("provider_beta"),
                "avg_daily_volume_shares": round(avg_vol_shares, 0),
                "avg_daily_dollar_vol_m": round(avg_dollar_vol_m, 3),
                "market_cap_usd_b": meta.get("market_cap_usd_b"),
            }
        )

    valid_betas = [m["calculated_beta"] for m in stock_metrics if m["calculated_beta"] is not None]
    avg_beta = float(np.mean(valid_betas)) if valid_betas else None
    # Equal-weight universe portfolio volatility estimate
    n_stocks = len(tickers)
    w_eq = np.ones(n_stocks) / n_stocks
    universe_eq_vol = float(np.sqrt(w_eq @ cov_annual.to_numpy(dtype=float) @ w_eq))

    # Normalized cumulative price series (base 100) for clean visual charts
    norm_prices = (prices_df[tickers] / prices_df[tickers].iloc[0]) * 100.0
    norm_bench = (bench_series / bench_series.iloc[0]) * 100.0
    price_chart = [
        {
            "date": idx.date().isoformat(),
            "benchmark": round(float(norm_bench.loc[idx]), 3),
            "stocks": {t: round(float(norm_prices.loc[idx, t]), 3) for t in tickers},
        }
        for idx in prices_df.index
    ]

    return {
        "calculation_timestamp": calc_ts,
        "return_method": return_method.value,
        "risk_free_rate": risk_free_rate,
        "trading_days_per_year": td,
        "return_observation_count": int(n_ret),
        "price_observation_count": int(len(prices_df)),
        "actual_start_date": market_bundle["actual_start_date"],
        "actual_end_date": market_bundle["actual_end_date"],
        "benchmark": {
            "ticker": market_bundle["benchmark"],
            "cumulative_return": round(bench_cum, 6),
            "annualized_return": round(bench_ann_ret, 6),
            "annualized_volatility": round(bench_ann_vol, 6),
            "sharpe_ratio": round(bench_sharpe, 4) if bench_sharpe is not None else None,
            "max_drawdown": round(bench_mdd, 6),
        },
        "universe_summary": {
            "selected_count": len(tickers),
            "average_calculated_beta": round(avg_beta, 4) if avg_beta is not None else None,
            "equal_weight_volatility": round(universe_eq_vol, 6),
        },
        "tickers": tickers,
        "mu": [float(ann_returns[t]) for t in tickers],
        "sigma": cov_annual.to_numpy(dtype=float).tolist(),
        "correlation_matrix": corr_matrix.round(4).to_numpy(dtype=float).tolist(),
        "betas_map": betas_map,
        "stock_metrics": stock_metrics,
        "price_chart": price_chart,
        "metric_definitions": METRIC_DEFINITIONS,
    }


def evaluate_portfolio_metrics(
    weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    betas: np.ndarray,
    risk_free_rate: float,
    stock_returns_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute portfolio-level expected return, volatility, beta, Sharpe, and historical drawdown."""
    w = np.asarray(weights, dtype=float)
    exp_ret = float(w @ mu)
    var = float(w @ sigma @ w)
    vol = float(np.sqrt(max(0.0, var)))
    sharpe = ((exp_ret - risk_free_rate) / vol) if vol > 1e-12 else None
    port_beta = float(w @ betas)

    mdd = None
    if stock_returns_df is not None and len(stock_returns_df) > 1:
        port_daily = stock_returns_df.to_numpy(dtype=float) @ w
        cum_curve = pd.Series(np.cumprod(1.0 + port_daily))
        mdd = max_drawdown_from_prices(cum_curve)

    return {
        "expected_return": round(exp_ret, 6),
        "volatility": round(vol, 6),
        "sharpe_ratio": round(sharpe, 4) if sharpe is not None else None,
        "financial_beta": round(port_beta, 4),
        "max_drawdown": round(mdd, 6) if mdd is not None else None,
    }

"""Time-aware walk-forward historical backtesting engine (SRS Sec 11).

Avoids look-ahead bias by computing allocation weights at each rebalance date t
strictly from historical returns observed up to t - 1, applies transaction costs
and slippage on portfolio turnover, and compares against both the chosen benchmark
and an equal-weight universe baseline.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.allocation import compute_weights
from app.analytics import max_drawdown_from_prices
from app.config import settings
from app.market_data import fetch_aligned_market_data
from app.schemas import AllocationMethod, BacktestRequest, MarketDataRequest, ReturnMethod


def _is_rebalance_day(prev_dt: pd.Timestamp, curr_dt: pd.Timestamp, freq: str) -> bool:
    if freq == "weekly":
        return curr_dt.isocalendar().week != prev_dt.isocalendar().week
    if freq == "quarterly":
        return (curr_dt.year, (curr_dt.month - 1) // 3) != (prev_dt.year, (prev_dt.month - 1) // 3)
    return (curr_dt.year, curr_dt.month) != (prev_dt.year, prev_dt.month)


def _compute_perf_summary(equity_curve: pd.Series, risk_free_rate: float = 0.04) -> dict[str, Any]:
    rets = equity_curve.pct_change().dropna()
    if len(rets) < 2:
        return {"cumulative_return": 0.0, "annualized_return": 0.0, "annualized_volatility": 0.0, "sharpe_ratio": None, "max_drawdown": 0.0}
    td = settings.trading_days_per_year
    cum_ret = float((equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0)
    ann_ret = float((1.0 + cum_ret) ** (td / len(rets)) - 1.0)
    ann_vol = float(rets.std(ddof=1) * np.sqrt(td))
    sharpe = ((ann_ret - risk_free_rate) / ann_vol) if ann_vol > 1e-12 else None
    mdd = max_drawdown_from_prices(equity_curve)
    return {
        "cumulative_return": round(cum_ret, 6),
        "annualized_return": round(ann_ret, 6),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4) if sharpe is not None else None,
        "max_drawdown": round(mdd, 6),
    }


def run_backtest(req: BacktestRequest, universe_tickers: list[str] | None = None) -> dict[str, Any]:
    """Run a walk-forward historical backtest without look-ahead bias."""
    selected = list(dict.fromkeys(t.strip().upper() for t in req.selected_tickers if t.strip()))
    baseline_universe = list(dict.fromkeys((universe_tickers or []) + selected))

    mkt_req = MarketDataRequest(
        tickers=baseline_universe,
        benchmark=req.benchmark,
        provider=req.provider,
        period=req.period,
        start_date=req.start_date,
        end_date=req.end_date,
        return_method=ReturnMethod.SIMPLE,
    )
    bundle = fetch_aligned_market_data(mkt_req)
    prices_df: pd.DataFrame = bundle["prices_df"]
    bench_series: pd.Series = bundle["benchmark_series"]

    available_selected = [t for t in selected if t in prices_df.columns]
    if not available_selected:
        raise ValueError("None of the selected tickers have valid aligned prices for backtesting.")

    rets_df = prices_df.pct_change().dropna()
    bench_rets = bench_series.pct_change().dropna()
    common_idx = rets_df.index.intersection(bench_rets.index)
    rets_df = rets_df.loc[common_idx]
    bench_rets = bench_rets.loc[common_idx]

    if len(rets_df) <= req.train_lookback_days + 5:
        raise ValueError(
            f"Backtest window has {len(rets_df)} return sessions, which is too short for "
            f"train_lookback_days={req.train_lookback_days}. Choose a longer period or smaller lookback."
        )

    eval_dates = rets_df.index[req.train_lookback_days :]
    total_cost_rate = (req.transaction_cost_bps + req.slippage_bps) / 10_000.0
    td = settings.trading_days_per_year

    # Track strategy equity, equal-weight baseline equity, and benchmark equity
    strat_val = req.initial_capital
    base_val = req.initial_capital
    bench_val = req.initial_capital

    n_sel = len(available_selected)
    n_base = len(prices_df.columns)
    curr_w = np.zeros(n_sel, dtype=float)
    base_w = np.ones(n_base, dtype=float) / n_base
    total_turnover = 0.0
    total_cost_dollars = 0.0
    rebalance_events: list[dict[str, Any]] = []

    def _compute_target_weights(train_end_pos: int) -> np.ndarray:
        if req.weights:
            raw = np.array([max(0.0, float(req.weights.get(t, 0.0))) for t in available_selected], dtype=float)
            s = float(np.sum(raw))
            if s > 1e-12:
                return raw / s
        if req.allocation_method == AllocationMethod.EQUAL_WEIGHT:
            return np.ones(n_sel, dtype=float) / n_sel
        # Strictly trailing window [train_end_pos - lookback : train_end_pos] -> zero look-ahead
        train_slice = rets_df[available_selected].iloc[max(0, train_end_pos - req.train_lookback_days) : train_end_pos]
        mu_train = train_slice.mean(axis=0).to_numpy(dtype=float) * td
        sigma_train = train_slice.cov(ddof=1).to_numpy(dtype=float) * td
        return compute_weights(list(range(n_sel)), mu_train, sigma_train, req.allocation_method)

    # Initial allocation at start of out-of-sample evaluation window
    start_pos = req.train_lookback_days
    target_w = _compute_target_weights(start_pos)
    init_turnover = float(np.sum(np.abs(target_w - curr_w)))
    init_cost = strat_val * init_turnover * total_cost_rate
    strat_val -= init_cost
    total_turnover += init_turnover
    total_cost_dollars += init_cost
    curr_w = target_w
    rebalance_events.append(
        {
            "date": eval_dates[0].date().isoformat(),
            "turnover": round(init_turnover, 4),
            "cost_usd": round(init_cost, 2),
            "weights": {available_selected[i]: round(float(curr_w[i]), 4) for i in range(n_sel)},
        }
    )

    strat_curve: list[float] = []
    base_curve: list[float] = []
    bench_curve: list[float] = []
    date_labels: list[str] = []

    for offset, dt in enumerate(eval_dates):
        pos = start_pos + offset
        if offset > 0 and _is_rebalance_day(eval_dates[offset - 1], dt, req.rebalance_frequency):
            new_w = _compute_target_weights(pos)
            turnover = float(np.sum(np.abs(new_w - curr_w)))
            cost = strat_val * turnover * total_cost_rate
            strat_val -= cost
            total_turnover += turnover
            total_cost_dollars += cost
            curr_w = new_w
            rebalance_events.append(
                {
                    "date": dt.date().isoformat(),
                    "turnover": round(turnover, 4),
                    "cost_usd": round(cost, 2),
                    "weights": {available_selected[i]: round(float(curr_w[i]), 4) for i in range(n_sel)},
                }
            )

        day_sel_rets = rets_df[available_selected].iloc[pos].to_numpy(dtype=float)
        port_ret = float(curr_w @ day_sel_rets)
        strat_val *= 1.0 + port_ret
        # Drift weights naturally between rebalances
        if 1.0 + port_ret > 1e-9:
            curr_w = (curr_w * (1.0 + day_sel_rets)) / (1.0 + port_ret)

        base_ret = float(base_w @ rets_df.iloc[pos].to_numpy(dtype=float))
        base_val *= 1.0 + base_ret
        bench_val *= 1.0 + float(bench_rets.iloc[pos])

        date_labels.append(dt.date().isoformat())
        strat_curve.append(round(strat_val, 2))
        base_curve.append(round(base_val, 2))
        bench_curve.append(round(bench_val, 2))

    strat_series = pd.Series(strat_curve, index=eval_dates)
    base_series = pd.Series(base_curve, index=eval_dates)
    bench_eq_series = pd.Series(bench_curve, index=eval_dates)

    return {
        "backtest_id": f"bt_{uuid.uuid4().hex[:10]}",
        "project_id": req.project_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": "HYPOTHETICAL HISTORICAL SIMULATION ONLY — Look-ahead bias avoided via trailing estimation windows; past results do not guarantee future performance.",
        "selected_tickers": available_selected,
        "benchmark": bundle["benchmark"],
        "provider": bundle["provider"],
        "data_delay_status": bundle["data_delay_status"],
        "evaluation_start_date": date_labels[0],
        "evaluation_end_date": date_labels[-1],
        "evaluation_sessions": len(date_labels),
        "train_lookback_days": req.train_lookback_days,
        "rebalance_frequency": req.rebalance_frequency,
        "transaction_cost_bps": req.transaction_cost_bps,
        "slippage_bps": req.slippage_bps,
        "total_turnover": round(total_turnover, 4),
        "total_cost_usd": round(total_cost_dollars, 2),
        "rebalance_count": len(rebalance_events),
        "rebalance_events": rebalance_events[:30],
        "strategy_metrics": _compute_perf_summary(strat_series),
        "equal_weight_universe_metrics": _compute_perf_summary(base_series),
        "benchmark_metrics": _compute_perf_summary(bench_eq_series),
        "equity_curve": [
            {
                "date": date_labels[i],
                "strategy": strat_curve[i],
                "universe_baseline": base_curve[i],
                "benchmark": bench_curve[i],
            }
            for i in range(len(date_labels))
        ],
    }

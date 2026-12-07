"""Stage 2 capital allocation layer (SRS Sec 6.1 & Sec 18.5).

Separates discrete binary stock selection x_i in {0, 1} from continuous capital
weights w_i >= 0 (sum w_i = 1) and discretized integer share quantities.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from app.schemas import AllocationMethod


def compute_weights(
    selected_indices: list[int],
    mu: np.ndarray,
    sigma: np.ndarray,
    method: AllocationMethod,
    risk_aversion_lambda: float = 0.5,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> np.ndarray:
    """Compute capital allocation weights over the selected subset of tickers."""
    n = len(mu)
    weights = np.zeros(n, dtype=float)
    k = len(selected_indices)
    if k == 0:
        return weights
    if k == 1:
        weights[selected_indices[0]] = 1.0
        return weights

    if method == AllocationMethod.EQUAL_WEIGHT:
        for idx in selected_indices:
            weights[idx] = 1.0 / k
        return weights

    if method == AllocationMethod.INVERSE_VOLATILITY:
        vols = np.array([math.sqrt(max(1e-10, float(sigma[i, i]))) for i in selected_indices], dtype=float)
        inv_vols = 1.0 / vols
        sub_w = inv_vols / np.sum(inv_vols)
        for pos, idx in enumerate(selected_indices):
            weights[idx] = float(sub_w[pos])
        return weights

    # Markowitz MVO over the selected sub-universe
    sub_mu = mu[selected_indices]
    sub_sigma = sigma[np.ix_(selected_indices, selected_indices)]
    w0 = np.ones(k, dtype=float) / k
    eff_min = min(min_weight, 1.0 / k)
    eff_max = max(max_weight, 1.0 / k)
    bounds = [(eff_min, eff_max) for _ in range(k)]

    def objective(w: np.ndarray) -> float:
        return float(risk_aversion_lambda * (w @ sub_sigma @ w) - (sub_mu @ w))

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 200, "ftol": 1e-9},
    )
    sub_w = np.clip(res.x if res.success else w0, 0.0, 1.0)
    total = float(np.sum(sub_w))
    sub_w = (sub_w / total) if total > 1e-12 else w0
    for pos, idx in enumerate(selected_indices):
        weights[idx] = float(sub_w[pos])
    return weights


def discretize_shares(
    tickers: list[str],
    weights: np.ndarray,
    latest_prices: dict[str, float],
    capital_usd: float,
) -> dict[str, Any]:
    """Convert continuous portfolio weights into integer share counts and cash remainder."""
    allocations: list[dict[str, Any]] = []
    invested = 0.0
    for i, t in enumerate(tickers):
        w = float(weights[i])
        if w <= 1e-8:
            continue
        price = float(latest_prices.get(t, 0.0))
        target_dollars = w * capital_usd
        shares = int(math.floor(target_dollars / price)) if price > 0 else 0
        actual_dollars = shares * price
        invested += actual_dollars
        allocations.append(
            {
                "ticker": t,
                "target_weight": round(w, 6),
                "latest_price": round(price, 4),
                "target_dollars": round(target_dollars, 2),
                "integer_shares": shares,
                "actual_dollars": round(actual_dollars, 2),
                "actual_weight": round(actual_dollars / capital_usd, 6) if capital_usd > 0 else 0.0,
            }
        )
    return {
        "capital_usd": round(capital_usd, 2),
        "invested_usd": round(invested, 2),
        "uninvested_cash_usd": round(max(0.0, capital_usd - invested), 2),
        "positions": allocations,
    }

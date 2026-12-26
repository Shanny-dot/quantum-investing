"""Portfolio constraint validation and candidate feasibility checks (SRS Sec 6.2 & 8)."""

from __future__ import annotations

from typing import Any

from app.schemas import PortfolioConstraints


def validate_constraints_feasibility(
    constraints: PortfolioConstraints,
    stock_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check whether constraints are mutually feasible on the validated stock universe."""
    errors: list[str] = []
    warnings: list[str] = []
    eligible_tickers: list[str] = []
    ineligible_reasons: dict[str, str] = {}

    excluded_set = {t.strip().upper() for t in constraints.excluded_tickers}
    mandatory_set = {t.strip().upper() for t in constraints.mandatory_tickers}
    available_tickers = {m["ticker"] for m in stock_metrics}

    missing_mandatory = sorted(mandatory_set - available_tickers)
    if missing_mandatory:
        errors.append(f"Mandatory tickers not in validated market dataset: {', '.join(missing_mandatory)}")

    for m in stock_metrics:
        t = m["ticker"]
        reasons: list[str] = []
        beta_val = m.get("calculated_beta")
        # First constraint: only include stocks with 0 <= Financial Beta <= 1
        if constraints.require_stock_beta_0_to_1:
            if beta_val is None or beta_val < 0.0 or beta_val > 1.0:
                b_str = f"{beta_val:.4f}" if beta_val is not None else "undefined"
                reasons.append(f"Financial Beta ({b_str}) is not between 0 and 1")
        if t in excluded_set:
            reasons.append("In excluded tickers list")
        if constraints.max_stock_volatility is not None and m["annualized_volatility"] > constraints.max_stock_volatility:
            reasons.append(
                f"Volatility {m['annualized_volatility']:.2%} > max_stock_volatility {constraints.max_stock_volatility:.2%}"
            )
        if constraints.min_avg_daily_volume_m is not None:
            adv = m.get("avg_daily_dollar_vol_m") or 0.0
            if adv < constraints.min_avg_daily_volume_m:
                reasons.append(f"Avg daily dollar volume ${adv:.2f}M < min ${constraints.min_avg_daily_volume_m:.2f}M")
        if constraints.min_market_cap_b is not None:
            mc = m.get("market_cap_usd_b")
            if mc is None or mc < constraints.min_market_cap_b:
                reasons.append(f"Market cap ${mc or 0:.1f}B < min ${constraints.min_market_cap_b:.1f}B")

        if reasons:
            ineligible_reasons[t] = "; ".join(reasons)
            if t in mandatory_set:
                errors.append(f"Mandatory ticker {t} fails eligibility filters: {ineligible_reasons[t]}")
        else:
            eligible_tickers.append(t)

    k_min = constraints.exact_k if constraints.exact_k is not None else (constraints.min_k or 1)
    k_max = constraints.exact_k if constraints.exact_k is not None else (constraints.max_k or len(eligible_tickers))

    if len(eligible_tickers) < k_min:
        errors.append(
            f"Only {len(eligible_tickers)} eligible stocks remain after filters, fewer than minimum required K={k_min}."
        )
    if len(mandatory_set) > k_max:
        errors.append(f"Mandatory ticker count ({len(mandatory_set)}) exceeds maximum portfolio size ({k_max}).")

    # Check sector capacity feasibility
    sector_counts: dict[str, int] = {}
    mandatory_sector_counts: dict[str, int] = {}
    for m in stock_metrics:
        t = m["ticker"]
        if t not in eligible_tickers:
            continue
        sec = m.get("sector", "Unknown")
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if t in mandatory_set:
            mandatory_sector_counts[sec] = mandatory_sector_counts.get(sec, 0) + 1

    max_allowed_across_sectors = 0
    for sec, avail in sector_counts.items():
        cap = constraints.sector_caps.get(sec, constraints.max_per_sector)
        if cap is not None:
            if mandatory_sector_counts.get(sec, 0) > cap:
                errors.append(
                    f"Mandatory picks in sector '{sec}' ({mandatory_sector_counts[sec]}) exceed sector cap ({cap})."
                )
            max_allowed_across_sectors += min(avail, cap)
        else:
            max_allowed_across_sectors += avail

    if max_allowed_across_sectors < k_min:
        errors.append(
            f"Sector caps restrict maximum selectable stocks to {max_allowed_across_sectors}, below required K={k_min}."
        )

    # Check best-case achievable portfolio beta if max_portfolio_beta is set
    if constraints.max_portfolio_beta is not None and len(eligible_tickers) >= k_min:
        eligible_betas = sorted(
            m["calculated_beta"] if m["calculated_beta"] is not None else 1.0
            for m in stock_metrics
            if m["ticker"] in eligible_tickers
        )
        lowest_possible_avg_beta = sum(eligible_betas[:k_min]) / k_min
        if lowest_possible_avg_beta > constraints.max_portfolio_beta + 1e-9:
            errors.append(
                f"Lowest achievable {k_min}-stock average financial beta is {lowest_possible_avg_beta:.3f}, "
                f"exceeding max_portfolio_beta={constraints.max_portfolio_beta:.3f}."
            )

    if len(eligible_tickers) < len(stock_metrics):
        warnings.append(
            f"{len(stock_metrics) - len(eligible_tickers)} ticker(s) filtered before optimization due to exclusion/liquidity/volatility rules."
        )

    return {
        "is_feasible": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "eligible_tickers": eligible_tickers,
        "ineligible_reasons": ineligible_reasons,
        "k_min": k_min,
        "k_max": k_max,
    }


def evaluate_candidate_feasibility(
    bits: list[int],
    tickers: list[str],
    stock_metrics_map: dict[str, dict[str, Any]],
    constraints: PortfolioConstraints,
) -> tuple[bool, list[str]]:
    """Evaluate all hard portfolio constraints for a decoded binary selection vector."""
    violations: list[str] = []
    selected = [tickers[i] for i, b in enumerate(bits) if b == 1]
    k_sel = len(selected)

    if constraints.exact_k is not None:
        if k_sel != constraints.exact_k:
            violations.append(f"Cardinality: selected {k_sel} stocks != required exact K={constraints.exact_k}")
    else:
        if constraints.min_k is not None and k_sel < constraints.min_k:
            violations.append(f"Cardinality: selected {k_sel} stocks < min_k={constraints.min_k}")
        if constraints.max_k is not None and k_sel > constraints.max_k:
            violations.append(f"Cardinality: selected {k_sel} stocks > max_k={constraints.max_k}")

    mandatory_set = {t.strip().upper() for t in constraints.mandatory_tickers}
    excluded_set = {t.strip().upper() for t in constraints.excluded_tickers}
    selected_set = set(selected)

    missing_mand = sorted(mandatory_set - selected_set)
    if missing_mand:
        violations.append(f"Missing mandatory ticker(s): {', '.join(missing_mand)}")
    bad_excl = sorted(excluded_set & selected_set)
    if bad_excl:
        violations.append(f"Included excluded ticker(s): {', '.join(bad_excl)}")

    # Sector caps
    sec_counts: dict[str, int] = {}
    for t in selected:
        sec = stock_metrics_map[t].get("sector", "Unknown")
        sec_counts[sec] = sec_counts.get(sec, 0) + 1
    for sec, cnt in sec_counts.items():
        cap = constraints.sector_caps.get(sec, constraints.max_per_sector)
        if cap is not None and cnt > cap:
            violations.append(f"Sector '{sec}' has {cnt} stocks > cap {cap}")

    # Single-stock risk / liquidity checks & portfolio average financial beta
    if k_sel > 0:
        betas: list[float] = []
        for t in selected:
            m = stock_metrics_map[t]
            b_val = m.get("calculated_beta")
            if constraints.require_stock_beta_0_to_1 and (b_val is None or b_val < 0.0 or b_val > 1.0):
                b_str = f"{b_val:.4f}" if b_val is not None else "undefined"
                violations.append(f"{t} Financial Beta ({b_str}) is not in [0, 1]")
            if constraints.max_stock_volatility is not None and m["annualized_volatility"] > constraints.max_stock_volatility:
                violations.append(f"{t} volatility {m['annualized_volatility']:.2%} > {constraints.max_stock_volatility:.2%}")
            if constraints.min_avg_daily_volume_m is not None and (m.get("avg_daily_dollar_vol_m") or 0.0) < constraints.min_avg_daily_volume_m:
                violations.append(f"{t} liquidity below min ${constraints.min_avg_daily_volume_m:.2f}M")
            if constraints.min_market_cap_b is not None and (m.get("market_cap_usd_b") or 0.0) < constraints.min_market_cap_b:
                violations.append(f"{t} market cap below min ${constraints.min_market_cap_b:.1f}B")
            betas.append(float(b_val) if b_val is not None else 1.0)
        avg_beta = sum(betas) / k_sel
        if constraints.max_portfolio_beta is not None and avg_beta > constraints.max_portfolio_beta + 1e-9:
            violations.append(f"Portfolio Financial Beta {avg_beta:.3f} > max_portfolio_beta={constraints.max_portfolio_beta:.3f}")

    return len(violations) == 0, violations

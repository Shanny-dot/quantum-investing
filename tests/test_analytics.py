"""Unit tests for market-data alignment, all 8 historical windows, and Financial Beta."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.analytics import calculate_financial_beta, compute_universe_analytics
from app.market_data import fetch_aligned_market_data, parse_and_validate_tickers, parse_ticker_csv
from app.schemas import HistoricalPeriod, MarketDataRequest, ReturnMethod


def test_all_eight_historical_period_windows():
    base = ["AAPL", "MSFT", "JPM", "PG"]
    for period in [
        HistoricalPeriod.ONE_WEEK,
        HistoricalPeriod.ONE_MONTH,
        HistoricalPeriod.THREE_MONTHS,
        HistoricalPeriod.SIX_MONTHS,
        HistoricalPeriod.ONE_YEAR,
        HistoricalPeriod.TWO_YEARS,
        HistoricalPeriod.FIVE_YEARS,
    ]:
        bundle = fetch_aligned_market_data(MarketDataRequest(tickers=base, benchmark="SPY", period=period))
        assert bundle["observation_count"] >= 4
        if period == HistoricalPeriod.ONE_WEEK:
            # SRS Sec 4.2: 1w must reflect actual trading sessions (~4-6), never assume 7 trading days
            assert 3 <= bundle["observation_count"] <= 6

    custom_bundle = fetch_aligned_market_data(
        MarketDataRequest(
            tickers=base,
            benchmark="SPY",
            period=HistoricalPeriod.CUSTOM,
            start_date=date(2025, 1, 2),
            end_date=date(2025, 6, 30),
        )
    )
    assert custom_bundle["actual_start_date"] >= "2025-01-02"
    assert custom_bundle["actual_end_date"] <= "2025-06-30"
    assert custom_bundle["observation_count"] > 100


def test_ticker_validation_and_missing_data_exclusions():
    res = parse_and_validate_tickers(["AAPL", "AAPL", "OLDCO", "FB", "UNKNOWNXYZ"])
    assert res["tickers"] == ["AAPL", "OLDCO", "FB", "UNKNOWNXYZ"]
    warning_types = {w["type"] for w in res["warnings"]}
    assert {"duplicate", "delisted", "renamed", "unsupported"} <= warning_types

    # NEWCO has partial history (~220 sessions) so 5y window should exclude it at 80% coverage threshold
    bundle = fetch_aligned_market_data(
        MarketDataRequest(tickers=["AAPL", "MSFT", "NEWCO"], benchmark="SPY", period=HistoricalPeriod.FIVE_YEARS)
    )
    assert bundle["included_tickers"] == ["AAPL", "MSFT"]
    assert any(item["ticker"] == "NEWCO" for item in bundle["excluded_tickers"])


def test_csv_ticker_import():
    csv_text = "ticker,notes\naapl,tech\nMSFT,software\npg,staples\n"
    assert parse_ticker_csv(csv_text) == ["AAPL", "MSFT", "PG"]


def test_financial_beta_exact_formula_and_edge_cases():
    r_m = pd.Series([0.01, -0.02, 0.015, 0.005, -0.01])
    # Exact linear relationship R_i = 1.5 * R_m + 0.002 -> beta must be exactly 1.5
    r_i = 1.5 * r_m + 0.002
    beta, warn = calculate_financial_beta(r_i, r_m)
    assert warn is None
    assert beta == pytest.approx(1.5, abs=1e-9)

    # Zero benchmark variance must be handled safely without ZeroDivisionError
    r_zero = pd.Series([0.0, 0.0, 0.0, 0.0])
    beta_zero, warn_zero = calculate_financial_beta(r_i.iloc[:4], r_zero)
    assert beta_zero is None
    assert warn_zero is not None and "zero" in warn_zero.lower()


def test_analytics_separates_calculated_and_provider_beta():
    bundle = fetch_aligned_market_data(
        MarketDataRequest(tickers=["AAPL", "PG"], benchmark="SPY", period=HistoricalPeriod.ONE_YEAR)
    )
    analytics = compute_universe_analytics(bundle, return_method=ReturnMethod.SIMPLE, risk_free_rate=0.04)
    assert len(analytics["stock_metrics"]) == 2
    for row in analytics["stock_metrics"]:
        assert "calculated_beta" in row and "provider_beta" in row
        assert row["calculated_beta"] is not None

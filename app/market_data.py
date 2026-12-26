"""Market-data provider abstraction, universe search/validation, and period alignment.

Implements SRS Section 3.1 & Section 4:
- Multi-provider architecture (built-in deterministic research dataset + optional live yfinance adapter)
- Server-side caching with TTL and rate-limit awareness
- Ticker validation with duplicate, delisted, renamed, and unsupported warnings
- All 8 required historical period windows (1w, 1m, 3m, 6m, 1y, 2y, 5y, custom)
- Benchmark-aligned trading calendars with explicit missing-observation reporting
"""

from __future__ import annotations

import csv
import io
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.config import runtime_secrets, settings
from app.schemas import DataDelayStatus, HistoricalPeriod, MarketDataRequest, StockInfo


@dataclass
class UniverseSecurity:
    ticker: str
    company: str
    exchange: str
    currency: str
    sector: str
    industry: str
    market_cap_usd_b: float
    avg_daily_volume_m: float
    provider_beta: float | None
    annual_drift: float
    annual_vol: float
    market_loading: float
    sector_loading: float
    status: str = "active"
    status_note: str | None = None
    listing_offset_days: int = 0  # >0 simulates recent IPO with partial 5y history


# Curated multi-sector research universe + benchmarks + edge-case symbols
RESEARCH_CATALOG: dict[str, UniverseSecurity] = {
    # Benchmarks
    "SPY": UniverseSecurity("SPY", "SPDR S&P 500 ETF Trust", "NYSE Arca", "USD", "Benchmark", "Broad Equity ETF", 580.0, 62.0, 1.00, 0.115, 0.16, 1.00, 0.00),
    "QQQ": UniverseSecurity("QQQ", "Invesco QQQ Trust", "NASDAQ", "USD", "Benchmark", "Large-Cap Growth ETF", 295.0, 41.0, 1.18, 0.145, 0.21, 1.18, 0.45),
    "IWM": UniverseSecurity("IWM", "iShares Russell 2000 ETF", "NYSE Arca", "USD", "Benchmark", "Small-Cap Equity ETF", 72.0, 29.0, 1.12, 0.085, 0.22, 1.10, -0.15),
    "DIA": UniverseSecurity("DIA", "SPDR Dow Jones Industrial Average ETF", "NYSE Arca", "USD", "Benchmark", "Large-Cap Value ETF", 38.0, 4.2, 0.92, 0.102, 0.15, 0.92, 0.10),
    "VTI": UniverseSecurity("VTI", "Vanguard Total Stock Market ETF", "NYSE Arca", "USD", "Benchmark", "Total US Market ETF", 455.0, 3.8, 1.01, 0.114, 0.16, 1.01, 0.00),
    # Technology
    "AAPL": UniverseSecurity("AAPL", "Apple Inc.", "NASDAQ", "USD", "Technology", "Consumer Hardware", 3450.0, 54.2, 1.19, 0.165, 0.24, 1.18, 0.55),
    "MSFT": UniverseSecurity("MSFT", "Microsoft Corporation", "NASDAQ", "USD", "Technology", "Enterprise Software", 3180.0, 23.8, 1.08, 0.175, 0.23, 1.10, 0.58),
    "NVDA": UniverseSecurity("NVDA", "NVIDIA Corporation", "NASDAQ", "USD", "Technology", "Semiconductors", 3320.0, 48.5, 1.68, 0.310, 0.42, 1.62, 0.72),
    "AVGO": UniverseSecurity("AVGO", "Broadcom Inc.", "NASDAQ", "USD", "Technology", "Semiconductors", 820.0, 18.4, 1.32, 0.230, 0.31, 1.30, 0.62),
    # Financials
    "JPM": UniverseSecurity("JPM", "JPMorgan Chase & Co.", "NYSE", "USD", "Financials", "Diversified Banking", 640.0, 9.6, 1.04, 0.125, 0.22, 1.05, 0.60),
    "V": UniverseSecurity("V", "Visa Inc.", "NYSE", "USD", "Financials", "Payment Networks", 575.0, 6.8, 0.94, 0.130, 0.20, 0.95, 0.48),
    "BRK.B": UniverseSecurity("BRK.B", "Berkshire Hathaway Inc. Class B", "NYSE", "USD", "Financials", "Multi-Sector Holdings", 960.0, 3.9, 0.84, 0.118, 0.17, 0.85, 0.42),
    # Healthcare
    "LLY": UniverseSecurity("LLY", "Eli Lilly and Company", "NYSE", "USD", "Healthcare", "Pharmaceuticals", 780.0, 3.7, 0.68, 0.220, 0.28, 0.68, 0.55),
    "UNH": UniverseSecurity("UNH", "UnitedHealth Group Incorporated", "NYSE", "USD", "Healthcare", "Managed Care", 520.0, 3.4, 0.62, 0.110, 0.20, 0.64, 0.52),
    "JNJ": UniverseSecurity("JNJ", "Johnson & Johnson", "NYSE", "USD", "Healthcare", "Pharmaceuticals", 375.0, 7.1, 0.54, 0.065, 0.15, 0.55, 0.46),
    # Consumer & Industrials & Energy
    "AMZN": UniverseSecurity("AMZN", "Amazon.com, Inc.", "NASDAQ", "USD", "Consumer Discretionary", "E-Commerce & Cloud", 2150.0, 40.1, 1.24, 0.185, 0.29, 1.22, 0.48),
    "PG": UniverseSecurity("PG", "The Procter & Gamble Company", "NYSE", "USD", "Consumer Staples", "Household Products", 395.0, 6.4, 0.48, 0.075, 0.14, 0.49, 0.50),
    "KO": UniverseSecurity("KO", "The Coca-Cola Company", "NYSE", "USD", "Consumer Staples", "Beverages", 285.0, 13.5, 0.52, 0.070, 0.14, 0.53, 0.48),
    "XOM": UniverseSecurity("XOM", "Exxon Mobil Corporation", "NYSE", "USD", "Energy", "Integrated Oil & Gas", 510.0, 15.2, 0.78, 0.105, 0.24, 0.76, 0.68),
    "CAT": UniverseSecurity("CAT", "Caterpillar Inc.", "NYSE", "USD", "Industrials", "Heavy Machinery", 185.0, 2.8, 1.09, 0.135, 0.25, 1.08, 0.54),
    "NEE": UniverseSecurity("NEE", "NextEra Energy, Inc.", "NYSE", "USD", "Utilities", "Electric Utilities", 155.0, 9.1, 0.61, 0.082, 0.21, 0.60, 0.58),
    # Edge-case securities for SRS Sec 3.1 / 4.2 validation & missing-data demonstrations
    "NEWCO": UniverseSecurity("NEWCO", "NovaEdge Robotics Corp. (Recent IPO)", "NASDAQ", "USD", "Industrials", "Automation", 14.5, 1.2, None, 0.190, 0.39, 1.35, 0.40, status="limited_history", status_note="Recently listed (~170 trading sessions available); excluded on longer windows if below coverage threshold.", listing_offset_days=1100),
    "OLDCO": UniverseSecurity("OLDCO", "Legacy Telecom Holdings (Delisted)", "NYSE", "USD", "Communication Services", "Telecom", 0.0, 0.0, None, 0.0, 0.0, 0.0, 0.0, status="delisted", status_note="Delisted security: no active historical feed in provider catalog."),
    "FB": UniverseSecurity("FB", "Meta Platforms, Inc. (Renamed from FB -> META)", "NASDAQ", "USD", "Communication Services", "Interactive Media", 1420.0, 16.0, 1.28, 0.195, 0.34, 1.26, 0.50, status="renamed", status_note="Ticker FB was renamed to META; mapped or flagged for review."),
}

BENCHMARKS = {"SPY", "QQQ", "IWM", "DIA", "VTI"}


def _generate_trading_calendar(end_day: date, num_sessions: int = 1320) -> pd.DatetimeIndex:
    """Generate ~5.25 years of US weekday trading sessions excluding major fixed holidays."""
    days = pd.bdate_range(end=pd.Timestamp(end_day), periods=num_sessions + 45)
    # Remove US fixed-ish holidays (Jan 1, Jul 4, Dec 25) for realistic trading calendar
    filtered = [d for d in days if not ((d.month == 1 and d.day == 1) or (d.month == 7 and d.day == 4) or (d.month == 12 and d.day == 25))]
    return pd.DatetimeIndex(filtered[-num_sessions:])


def _build_local_research_panel() -> dict[str, pd.DataFrame]:
    """Deterministically generate correlated multi-sector daily OHLCV/Adjusted Close series."""
    anchor_date = date(2026, 12, 4)
    calendar = _generate_trading_calendar(anchor_date, num_sessions=1320)
    n = len(calendar)
    rng = np.random.default_rng(20261116)

    # Common market factor + regime cycles (volatility clustering + drawdown window)
    regime_vol = np.ones(n)
    regime_vol[220:420] = 1.45  # elevated vol regime
    regime_drift_adj = np.zeros(n)
    regime_drift_adj[240:380] = -0.0011  # historical correction regime

    mkt_shocks = rng.normal(0.0, 1.0, size=n)
    sector_names = sorted({sec.sector for sec in RESEARCH_CATALOG.values()})
    sector_shocks = {sec: rng.normal(0.0, 1.0, size=n) for sec in sector_names}

    panel: dict[str, pd.DataFrame] = {}
    dt = 1.0 / settings.trading_days_per_year

    for idx, (ticker, spec) in enumerate(RESEARCH_CATALOG.items()):
        if spec.status == "delisted":
            continue

        idio_shocks = rng.normal(0.0, 1.0, size=n)
        # Blend market, sector, and idiosyncratic components preserving target total volatility
        m_w = spec.market_loading * (0.16 / max(spec.annual_vol, 0.05))
        s_w = spec.sector_loading * 0.45
        norm_sq = m_w ** 2 + s_w ** 2
        if norm_sq >= 0.88:
            scale = math.sqrt(0.88 / norm_sq)
            m_w *= scale
            s_w *= scale
        i_w = math.sqrt(max(0.05, 1.0 - m_w ** 2 - s_w ** 2))

        daily_z = m_w * mkt_shocks + s_w * sector_shocks[spec.sector] + i_w * idio_shocks
        daily_drift = (spec.annual_drift - 0.5 * spec.annual_vol ** 2) * dt + regime_drift_adj * spec.market_loading
        daily_ret = daily_drift + spec.annual_vol * math.sqrt(dt) * regime_vol * daily_z

        base_price = 55.0 + (idx * 17.0) % 240.0
        adj_close = base_price * np.exp(np.cumsum(daily_ret))
        # Simulate corporate-action dividend adjustment factor (~1.5% annual yield drift on raw vs adj)
        adj_factor = np.exp(-0.012 * np.arange(n)[::-1] * dt)
        raw_close = adj_close / np.where(ticker in ("AAPL", "MSFT", "JPM", "JNJ", "PG", "KO", "XOM", "SPY"), adj_factor, 1.0)

        vol_noise = np.exp(rng.normal(0.0, 0.25, size=n))
        volume = np.round(spec.avg_daily_volume_m * 1_000_000 * vol_noise).astype(int)

        df = pd.DataFrame(
            {
                "adj_close": np.round(adj_close, 4),
                "raw_close": np.round(raw_close, 4),
                "volume": volume,
                "corp_action_factor": np.round(adj_factor, 6),
            },
            index=calendar,
        )
        if spec.listing_offset_days > 0:
            df = df.iloc[spec.listing_offset_days:].copy()
        panel[ticker] = df
    return panel


_LOCAL_PANEL: dict[str, pd.DataFrame] = _build_local_research_panel()
_LIVE_CACHE: dict[str, tuple[float, pd.DataFrame, dict[str, Any]]] = {}


def search_universe(query: str = "", include_benchmarks: bool = False) -> list[StockInfo]:
    """Search stock universe by ticker or company name."""
    q = query.strip().upper()
    results: list[StockInfo] = []
    for ticker, spec in RESEARCH_CATALOG.items():
        if not include_benchmarks and ticker in BENCHMARKS:
            continue
        if not q or q in ticker.upper() or q in spec.company.upper() or q in spec.sector.upper():
            results.append(
                StockInfo(
                    ticker=spec.ticker,
                    company=spec.company,
                    exchange=spec.exchange,
                    currency=spec.currency,
                    sector=spec.sector,
                    industry=spec.industry,
                    market_cap_usd_b=spec.market_cap_usd_b,
                    avg_daily_volume_m=spec.avg_daily_volume_m,
                    provider_beta=spec.provider_beta,
                    status=spec.status,
                    status_note=spec.status_note,
                    has_data=spec.status != "delisted",
                )
            )
    return results


def parse_and_validate_tickers(raw_tickers: list[str], provider: str = "local_research") -> dict[str, Any]:
    """Validate symbols and emit warnings for duplicates, delisted, renamed, or unsupported tickers."""
    seen: set[str] = set()
    duplicates: list[str] = []
    cleaned: list[str] = []
    warnings: list[dict[str, str]] = []
    metadata: list[StockInfo] = []

    for raw in raw_tickers:
        t = raw.strip().upper()
        if not t:
            continue
        if t in seen:
            duplicates.append(t)
            continue
        seen.add(t)
        cleaned.append(t)

        spec = RESEARCH_CATALOG.get(t)
        if spec:
            if spec.status == "delisted":
                warnings.append({"ticker": t, "type": "delisted", "message": spec.status_note or f"{t} is delisted."})
            elif spec.status == "renamed":
                warnings.append({"ticker": t, "type": "renamed", "message": spec.status_note or f"{t} was renamed (consider META)."})
            elif spec.status == "limited_history":
                warnings.append({"ticker": t, "type": "limited_history", "message": spec.status_note or f"{t} has partial history."})
            metadata.append(
                StockInfo(
                    ticker=spec.ticker,
                    company=spec.company,
                    exchange=spec.exchange,
                    currency=spec.currency,
                    sector=spec.sector,
                    industry=spec.industry,
                    market_cap_usd_b=spec.market_cap_usd_b,
                    avg_daily_volume_m=spec.avg_daily_volume_m,
                    provider_beta=spec.provider_beta,
                    status=spec.status,
                    status_note=spec.status_note,
                    has_data=spec.status != "delisted",
                )
            )
        else:
            if provider == "local_research":
                warnings.append(
                    {
                        "ticker": t,
                        "type": "unsupported",
                        "message": f"{t} is not in the built-in local research catalog; switch provider to Yahoo Finance or remove {t}.",
                    }
                )
            metadata.append(
                StockInfo(
                    ticker=t,
                    company=f"{t} (External Symbol)",
                    exchange="External",
                    currency="USD",
                    sector="Unknown",
                    status="external" if provider != "local_research" else "unsupported",
                    has_data=provider != "local_research",
                )
            )

    if duplicates:
        warnings.append(
            {
                "ticker": ", ".join(duplicates),
                "type": "duplicate",
                "message": f"Removed duplicate ticker entries: {', '.join(duplicates)}",
            }
        )

    return {"tickers": cleaned, "metadata": [m.model_dump() for m in metadata], "warnings": warnings}


def parse_ticker_csv(csv_text: str) -> list[str]:
    """Parse tickers from uploaded CSV content (supports headered or single-column lists)."""
    reader = csv.reader(io.StringIO(csv_text.strip()))
    rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    if not rows:
        return []

    first_row = [c.strip().lower() for c in rows[0]]
    col_idx = 0
    start_row = 0
    for header_name in ("ticker", "symbol", "tickers", "symbols"):
        if header_name in first_row:
            col_idx = first_row.index(header_name)
            start_row = 1
            break

    tickers: list[str] = []
    for r in rows[start_row:]:
        if col_idx < len(r):
            val = r[col_idx].strip().upper()
            if val and val not in ("TICKER", "SYMBOL"):
                tickers.append(val)
    return tickers


def resolve_window_dates(
    period: HistoricalPeriod,
    latest_available: date,
    custom_start: date | None = None,
    custom_end: date | None = None,
) -> tuple[date, date]:
    """Map SRS Section 4.2 historical period selector options to calendar bounds."""
    if period == HistoricalPeriod.CUSTOM:
        assert custom_start is not None and custom_end is not None
        return custom_start, custom_end

    offsets = {
        HistoricalPeriod.ONE_WEEK: timedelta(days=7),
        HistoricalPeriod.ONE_MONTH: timedelta(days=30),
        HistoricalPeriod.THREE_MONTHS: timedelta(days=91),
        HistoricalPeriod.SIX_MONTHS: timedelta(days=182),
        HistoricalPeriod.ONE_YEAR: timedelta(days=365),
        HistoricalPeriod.TWO_YEARS: timedelta(days=730),
        HistoricalPeriod.FIVE_YEARS: timedelta(days=1826),
    }
    return latest_available - offsets[period], latest_available


def _fetch_yfinance_series(ticker: str, start: date, end: date, force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch delayed/EOD historical bars via yfinance with server-side caching."""
    cache_key = f"yf:{ticker}:{start}:{end}"
    now = time.time()
    if not force_refresh and cache_key in _LIVE_CACHE:
        ts, cached_df, cached_meta = _LIVE_CACHE[cache_key]
        if now - ts < settings.cache_ttl_seconds:
            return cached_df.copy(), cached_meta

    import yfinance as yf  # lazy import so offline tests never require network

    yf_ticker = ticker.replace(".", "-")
    hist = yf.Ticker(yf_ticker).history(start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(), auto_adjust=False)
    if hist.empty:
        raise ValueError(f"No Yahoo Finance data returned for {ticker}")
    hist.index = pd.to_datetime(hist.index).tz_localize(None).normalize()
    adj_col = "Adj Close" if "Adj Close" in hist.columns else "Close"
    df = pd.DataFrame(
        {
            "adj_close": hist[adj_col].astype(float),
            "raw_close": hist["Close"].astype(float),
            "volume": hist["Volume"].fillna(0).astype(int),
        },
        index=hist.index,
    )
    meta = {
        "provider": "yahoo_finance",
        "data_delay_status": DataDelayStatus.DELAYED.value,
        "delay_note": "Delayed / End-of-Day research feed via Yahoo Finance (not real-time; subject to provider terms).",
    }
    _LIVE_CACHE[cache_key] = (now, df.copy(), meta)
    return df, meta


def _fetch_polygon_series(ticker: str, start: date, end: date, force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch adjusted daily bars from Polygon.io using server-side API key."""
    api_key = str(runtime_secrets.get("polygon_api_key") or runtime_secrets.get("market_data_api_key") or "")
    if not api_key:
        raise ValueError("Polygon.io API key not configured on server (set POLYGON_API_KEY or configure in Server Credentials).")

    cache_key = f"poly:{ticker}:{start}:{end}"
    now = time.time()
    if not force_refresh and cache_key in _LIVE_CACHE:
        ts, cached_df, cached_meta = _LIVE_CACHE[cache_key]
        if now - ts < settings.cache_ttl_seconds:
            return cached_df.copy(), cached_meta

    import httpx

    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day/{start.isoformat()}/{end.isoformat()}"
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url, params={"adjusted": "true", "sort": "asc", "limit": 5000, "apiKey": api_key})
        if resp.status_code == 429:
            raise ValueError("Polygon.io rate limit exceeded (HTTP 429). Retry shortly or use cached window.")
        if resp.status_code in (401, 403):
            raise ValueError("Polygon.io authentication failed (check POLYGON_API_KEY and plan permissions).")
        resp.raise_for_status()
        payload = resp.json()

    results = payload.get("results") or []
    if not results:
        raise ValueError(f"No Polygon.io price bars returned for {ticker} in {start}..{end}.")

    dates = pd.to_datetime([r["t"] for r in results], unit="ms").tz_localize(None).normalize()
    df = pd.DataFrame(
        {
            "adj_close": [float(r["c"]) for r in results],
            "raw_close": [float(r["c"]) for r in results],
            "volume": [int(r.get("v", 0)) for r in results],
        },
        index=dates,
    )
    is_rt = bool(runtime_secrets.get("polygon_realtime_licensed"))
    delay_status = DataDelayStatus.REAL_TIME.value if is_rt else DataDelayStatus.DELAYED.value
    meta = {
        "provider": "polygon",
        "data_delay_status": delay_status,
        "delay_note": (
            "Polygon.io Aggregates API (real-time licensed)."
            if is_rt
            else "Polygon.io Aggregates API (labeled delayed/EOD unless OUVC_POLYGON_REALTIME=true)."
        ),
    }
    _LIVE_CACHE[cache_key] = (now, df.copy(), meta)
    return df, meta


def _fetch_tiingo_series(ticker: str, start: date, end: date, force_refresh: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch corporate-action adjusted daily bars from Tiingo REST API."""
    api_key = str(runtime_secrets.get("tiingo_api_key") or runtime_secrets.get("market_data_api_key") or "")
    if not api_key:
        raise ValueError("Tiingo API key not configured on server (set TIINGO_API_KEY or configure in Server Credentials).")

    cache_key = f"tiingo:{ticker}:{start}:{end}"
    now = time.time()
    if not force_refresh and cache_key in _LIVE_CACHE:
        ts, cached_df, cached_meta = _LIVE_CACHE[cache_key]
        if now - ts < settings.cache_ttl_seconds:
            return cached_df.copy(), cached_meta

    import httpx

    headers = {"Content-Type": "application/json", "Authorization": f"Token {api_key}"}
    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url, params={"startDate": start.isoformat(), "endDate": end.isoformat()}, headers=headers)
        if resp.status_code == 429:
            raise ValueError("Tiingo API rate limit exceeded (HTTP 429).")
        if resp.status_code in (401, 403):
            raise ValueError("Tiingo authentication failed (check TIINGO_API_KEY).")
        resp.raise_for_status()
        rows = resp.json()

    if not rows:
        raise ValueError(f"No Tiingo price bars returned for {ticker} in {start}..{end}.")

    dates = pd.to_datetime([r["date"][:10] for r in rows]).normalize()
    df = pd.DataFrame(
        {
            "adj_close": [float(r.get("adjClose", r["close"])) for r in rows],
            "raw_close": [float(r["close"]) for r in rows],
            "volume": [int(r.get("volume", 0)) for r in rows],
        },
        index=dates,
    )
    meta = {
        "provider": "tiingo",
        "data_delay_status": DataDelayStatus.END_OF_DAY.value,
        "delay_note": "Tiingo End-of-Day corporate-action adjusted prices (not real-time).",
    }
    _LIVE_CACHE[cache_key] = (now, df.copy(), meta)
    return df, meta


def fetch_aligned_market_data(req: MarketDataRequest) -> dict[str, Any]:
    """Fetch and align adjusted prices & volumes against the selected benchmark calendar."""
    validation = parse_and_validate_tickers(req.tickers, provider=req.provider)
    requested_tickers = validation["tickers"]
    benchmark = req.benchmark.strip().upper()
    refresh_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    live_fetchers = {
        "yahoo_finance": _fetch_yfinance_series,
        "polygon": _fetch_polygon_series,
        "tiingo": _fetch_tiingo_series,
    }

    if req.provider == "local_research":
        if benchmark not in _LOCAL_PANEL:
            raise ValueError(f"Benchmark {benchmark} is not available in local_research provider.")
        bench_full = _LOCAL_PANEL[benchmark]
        latest_day = bench_full.index.max().date()
        req_start, req_end = resolve_window_dates(req.period, latest_day, req.start_date, req.end_date)
        bench_slice = bench_full.loc[(bench_full.index.date >= req_start) & (bench_full.index.date <= req_end)].copy()
        data_delay_status = DataDelayStatus.HISTORICAL.value
        provider_note = "Deterministic multi-sector research dataset (historical simulation feed; not live market prices)."
    elif req.provider in live_fetchers:
        latest_day = date.today()
        req_start, req_end = resolve_window_dates(req.period, latest_day, req.start_date, req.end_date)
        bench_slice, live_meta = live_fetchers[req.provider](benchmark, req_start, req_end, force_refresh=req.force_refresh)
        data_delay_status = live_meta["data_delay_status"]
        provider_note = live_meta["delay_note"]
    else:
        raise ValueError(f"Unsupported provider '{req.provider}'.")

    if bench_slice.empty:
        raise ValueError(f"No benchmark observations found for {benchmark} between {req_start} and {req_end}.")

    bench_dates = bench_slice.index
    total_sessions = len(bench_dates)

    aligned_prices = pd.DataFrame(index=bench_dates)
    aligned_raw = pd.DataFrame(index=bench_dates)
    aligned_volumes = pd.DataFrame(index=bench_dates)

    missing_report: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    included_tickers: list[str] = []

    for ticker in requested_tickers:
        if req.provider == "local_research":
            if ticker not in _LOCAL_PANEL:
                spec = RESEARCH_CATALOG.get(ticker)
                reason = spec.status_note if spec and spec.status_note else "No historical series available in local_research catalog."
                excluded.append({"ticker": ticker, "reason": reason})
                missing_report.append({"ticker": ticker, "available_sessions": 0, "expected_sessions": total_sessions, "coverage_pct": 0.0, "included": False, "note": reason})
                continue
            raw_df = _LOCAL_PANEL[ticker]
        else:
            try:
                raw_df, _ = live_fetchers[req.provider](ticker, req_start, req_end, force_refresh=req.force_refresh)
            except Exception as exc:
                excluded.append({"ticker": ticker, "reason": str(exc)})
                missing_report.append({"ticker": ticker, "available_sessions": 0, "expected_sessions": total_sessions, "coverage_pct": 0.0, "included": False, "note": str(exc)})
                continue

        reindexed = raw_df.reindex(bench_dates)
        avail_count = int(reindexed["adj_close"].notna().sum())
        coverage = avail_count / total_sessions if total_sessions > 0 else 0.0

        if coverage < req.min_coverage_ratio or avail_count < 2:
            reason = (
                f"Insufficient trading sessions ({avail_count}/{total_sessions}, "
                f"{coverage * 100:.1f}% < {req.min_coverage_ratio * 100:.0f}% threshold)."
            )
            excluded.append({"ticker": ticker, "reason": reason})
            missing_report.append({"ticker": ticker, "available_sessions": avail_count, "expected_sessions": total_sessions, "coverage_pct": round(coverage * 100, 2), "included": False, "note": reason})
            continue

        included_tickers.append(ticker)
        aligned_prices[ticker] = reindexed["adj_close"]
        aligned_raw[ticker] = reindexed["raw_close"]
        aligned_volumes[ticker] = reindexed["volume"]
        note = "Full benchmark calendar alignment." if avail_count == total_sessions else f"Partial overlap ({avail_count}/{total_sessions} sessions); aligned on common valid dates."
        missing_report.append({"ticker": ticker, "available_sessions": avail_count, "expected_sessions": total_sessions, "coverage_pct": round(coverage * 100, 2), "included": True, "note": note})

    if not included_tickers:
        raise ValueError("No tickers survived alignment and coverage validation for the requested period.")

    # Align strictly to dates where all included stocks and benchmark have valid prices (no synthetic forward-fill)
    valid_mask = aligned_prices[included_tickers].notna().all(axis=1) & bench_slice["adj_close"].notna()
    aligned_prices = aligned_prices.loc[valid_mask]
    aligned_raw = aligned_raw.loc[valid_mask]
    aligned_volumes = aligned_volumes.loc[valid_mask]
    bench_aligned = bench_slice.loc[valid_mask, "adj_close"]

    actual_start = aligned_prices.index.min().date().isoformat()
    actual_end = aligned_prices.index.max().date().isoformat()

    metadata_map = {m["ticker"]: m for m in validation["metadata"]}

    return {
        "provider": req.provider,
        "provider_note": provider_note,
        "data_delay_status": data_delay_status,
        "last_refresh_at": refresh_ts,
        "benchmark": benchmark,
        "requested_period": req.period.value,
        "requested_start_date": req_start.isoformat(),
        "requested_end_date": req_end.isoformat(),
        "actual_start_date": actual_start,
        "actual_end_date": actual_end,
        "observation_count": int(len(aligned_prices)),
        "included_tickers": included_tickers,
        "excluded_tickers": excluded,
        "warnings": validation["warnings"],
        "missing_data_report": missing_report,
        "stock_metadata": {t: metadata_map.get(t, {"ticker": t, "sector": "Unknown"}) for t in included_tickers},
        "prices_df": aligned_prices,
        "raw_prices_df": aligned_raw,
        "volumes_df": aligned_volumes,
        "benchmark_series": bench_aligned,
    }

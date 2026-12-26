"""FastAPI backend entrypoint for the O-UVC platform."""

from __future__ import annotations

import base64
import hashlib
import hmac
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from app.allocation import compute_weights, discretize_shares
from app.analytics import METRIC_DEFINITIONS, compute_returns, compute_universe_analytics
from app.backtester import run_backtest
from app.circuit_lab import run_circuit_lab
from app.config import get_access_password, is_ui_credentials_allowed, runtime_secrets, settings
from app.constraints import validate_constraints_feasibility
from app.exports import export_candidates_csv, export_run_pdf, export_stocks_csv
from app.ibm_runtime import fetch_ibm_job_status, list_ibm_backends
from app.market_data import (
    fetch_aligned_market_data,
    parse_and_validate_tickers,
    parse_ticker_csv,
    search_universe,
)
from app.schemas import (
    AllocationRequest,
    BacktestRequest,
    BetaSweepRequest,
    CircuitLabRequest,
    CredentialsUpdateRequest,
    MarketDataRequest,
    OptimizationRequest,
    PortfolioConstraints,
    ProjectCreate,
    ProjectUpdate,
)
from app.solvers import finalize_ibm_run_from_counts, run_optimization_job, run_qaoa_beta_sweep
from app.storage import storage

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Research and decision-support platform combining market-data analytics, classical portfolio optimization, and Qiskit QAOA.",
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )
elif not settings.access_password:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )


LOGIN_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>O-UVC | Sign In</title>
  <style>
    body { margin:0; min-height:100vh; display:grid; place-items:center; background:#0b111b; color:#e6edf7; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
    .card { width:min(400px,92vw); background:#121a28; border:1px solid #26344b; border-radius:12px; padding:24px; }
    .badge { display:inline-block; background:linear-gradient(135deg,#3b82f6,#14b8a6); color:#fff; font-weight:800; padding:6px 10px; border-radius:8px; font-size:13px; margin-bottom:10px; }
    h1 { margin:0 0 6px; font-size:18px; }
    p { margin:0 0 16px; color:#93a4bd; font-size:13px; }
    input { width:100%; box-sizing:border-box; padding:10px 12px; background:#182234; border:1px solid #26344b; color:#e6edf7; border-radius:8px; margin-bottom:12px; font-size:14px; }
    button { width:100%; padding:10px 14px; background:#3b82f6; color:#fff; border:none; border-radius:8px; font-weight:600; font-size:14px; cursor:pointer; }
    button:hover { background:#2563eb; }
    .err { color:#fca5a5; font-size:12.5px; margin-top:10px; min-height:18px; }
  </style>
</head>
<body>
  <form class="card" id="loginForm">
    <div class="badge">O-UVC</div>
    <h1>Hybrid Quantum Portfolio Platform</h1>
    <p>Enter the server access passcode (<code>OUVC_ACCESS_PASSWORD</code>) to unlock the research dashboard.</p>
    <input id="pw" type="password" placeholder="Access password" required autofocus />
    <button type="submit">Unlock Dashboard</button>
    <div class="err" id="err"></div>
  </form>
  <script>
    document.getElementById("loginForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const pw = document.getElementById("pw").value;
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password: pw }),
      });
      if (res.ok) {
        window.location.href = "/";
      } else {
        document.getElementById("err").textContent = "Invalid password. Please try again.";
      }
    });
  </script>
</body>
</html>"""


def _cookie_signing_key(password: str) -> bytes:
    return hmac.new(password.encode("utf-8"), b"ouvc-session-v1", hashlib.sha256).digest()


def _make_session_token(password: str, ttl_seconds: int = 86400) -> str:
    exp = str(int(time.time()) + ttl_seconds)
    sig = hmac.new(_cookie_signing_key(password), exp.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _verify_session_token(token: str, password: str) -> bool:
    try:
        exp_str, sig = token.split(".", 1)
        if int(exp_str) < int(time.time()):
            return False
        expected_sig = hmac.new(_cookie_signing_key(password), exp_str.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected_sig)
    except Exception:
        return False


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Protect live deployments via signed session cookie (for HF Spaces iframes) or HTTP Basic Auth."""
    if request.url.path in ("/api/health", "/api/auth/login", "/api/auth/logout"):
        return await call_next(request)

    expected_pw = get_access_password()
    if expected_pw:
        authorized = False
        session_cookie = request.cookies.get("ouvc_session")
        if session_cookie and _verify_session_token(session_cookie, expected_pw):
            authorized = True
        else:
            auth_header = request.headers.get("authorization", "")
            if auth_header.lower().startswith("basic "):
                try:
                    decoded = base64.b64decode(auth_header.split(" ", 1)[1].strip()).decode("utf-8")
                    _, supplied_pw = decoded.split(":", 1)
                    authorized = hmac.compare_digest(supplied_pw.encode("utf-8"), expected_pw.encode("utf-8"))
                except Exception:
                    authorized = False
        if not authorized:
            if request.url.path.startswith("/api/"):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Authentication required for O-UVC."},
                    headers={"WWW-Authenticate": 'Basic realm="O-UVC Platform"'},
                )
            return HTMLResponse(content=LOGIN_PAGE_HTML, status_code=401)
    return await call_next(request)


@app.post("/api/auth/login")
def api_auth_login(payload: dict[str, Any], request: Request) -> JSONResponse:
    expected_pw = get_access_password()
    supplied = str(payload.get("password", ""))
    if expected_pw and not hmac.compare_digest(supplied.encode("utf-8"), expected_pw.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid password.")
    resp = JSONResponse({"status": "ok"})
    if expected_pw:
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        resp.set_cookie(
            key="ouvc_session",
            value=_make_session_token(expected_pw),
            httponly=True,
            max_age=86400,
            samesite="none" if is_https else "lax",
            secure=is_https,
        )
    return resp


@app.post("/api/auth/logout")
def api_auth_logout() -> JSONResponse:
    resp = JSONResponse({"status": "logged_out"})
    resp.delete_cookie("ouvc_session")
    return resp


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    cred_status = runtime_secrets.status()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "limits": {
            "max_exact_enum_qubits": settings.max_exact_enum_qubits,
            "max_sim_qubits": settings.max_sim_qubits,
            "max_universe_size": settings.max_universe_size,
        },
        "credentials": cred_status,
        "ibm_quantum_configured": cred_status["ibm_quantum_configured"],
        "disclaimer": "Informational research & decision-support only. Does not place live trades or constitute financial advice.",
    }


@app.get("/api/settings/credentials/status")
def api_credentials_status() -> dict[str, Any]:
    return runtime_secrets.status()


@app.post("/api/settings/credentials")
def api_update_credentials(body: CredentialsUpdateRequest) -> dict[str, Any]:
    if not is_ui_credentials_allowed():
        raise HTTPException(
            status_code=403,
            detail="UI credential overrides are disabled; configure API keys via server environment variables.",
        )
    runtime_secrets.update(
        ibm_quantum_token=body.ibm_quantum_token,
        ibm_quantum_instance=body.ibm_quantum_instance,
        ibm_quantum_channel=body.ibm_quantum_channel,
        polygon_api_key=body.polygon_api_key,
        polygon_realtime_licensed=body.polygon_realtime_licensed,
        tiingo_api_key=body.tiingo_api_key,
    )
    storage.log_event("credentials_updated", None, runtime_secrets.status())
    return runtime_secrets.status()


@app.delete("/api/settings/credentials")
def api_clear_credentials() -> dict[str, Any]:
    if not is_ui_credentials_allowed():
        raise HTTPException(
            status_code=403,
            detail="UI credential overrides are disabled; configure API keys via server environment variables.",
        )
    runtime_secrets.clear()
    return runtime_secrets.status()


@app.get("/api/ibm/backends")
def api_list_ibm_backends(min_qubits: int = Query(default=1, ge=1)) -> dict[str, Any]:
    try:
        items = list_ibm_backends(min_qubits=min_qubits)
        return {"count": len(items), "backends": items}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"IBM Quantum connection error: {exc}") from exc


@app.get("/api/ibm/jobs/{job_id}")
def api_poll_ibm_job(job_id: str, run_id: str | None = None) -> dict[str, Any]:
    try:
        job_info = fetch_ibm_job_status(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"IBM Quantum job poll failed: {exc}") from exc

    if job_info["is_done"] and job_info["counts"] and run_id:
        stored = storage.get_run(run_id)
        if stored:
            req = OptimizationRequest(**stored["request"])
            bundle = fetch_aligned_market_data(req.market_request)
            analytics = compute_universe_analytics(
                bundle,
                return_method=req.market_request.return_method,
                risk_free_rate=req.market_request.risk_free_rate,
            )
            stock_returns_df: pd.DataFrame = compute_returns(bundle["prices_df"], req.market_request.return_method)  # type: ignore[assignment]
            finalized = finalize_ibm_run_from_counts(
                stored["result"],
                req,
                bundle,
                analytics,
                stock_returns_df,
                job_info["counts"],
                usage_seconds=job_info.get("usage_seconds"),
            )
            storage.update_run_result(run_id, finalized)
            job_info["finalized_run"] = finalized
    return job_info


@app.post("/api/qaoa/beta-sweep")
def api_qaoa_beta_sweep(req: BetaSweepRequest) -> dict[str, Any]:
    try:
        bundle = fetch_aligned_market_data(req.market_request)
        analytics = compute_universe_analytics(
            bundle,
            return_method=req.market_request.return_method,
            risk_free_rate=req.market_request.risk_free_rate,
        )
        return run_qaoa_beta_sweep(req, analytics)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Beta sweep failed: {exc}") from exc


@app.post("/api/circuit-lab/run")
def api_run_circuit_lab(req: CircuitLabRequest) -> dict[str, Any]:
    try:
        bundle = fetch_aligned_market_data(req.market_request)
        analytics = compute_universe_analytics(
            bundle,
            return_method=req.market_request.return_method,
            risk_free_rate=req.market_request.risk_free_rate,
        )
        stock_returns_df: pd.DataFrame = compute_returns(bundle["prices_df"], req.market_request.return_method)  # type: ignore[assignment]
        res = run_circuit_lab(req, bundle, analytics, stock_returns_df)
        storage.log_event(
            "circuit_lab_run",
            None,
            {
                "template": req.circuit_template.value,
                "beta_mode": req.beta_encoding_mode.value,
                "backend": res["backend_name"],
                "tickers": analytics["tickers"],
            },
        )
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Circuit Lab execution failed: {exc}") from exc


@app.get("/api/metrics/definitions")
def get_metric_definitions() -> dict[str, Any]:
    return METRIC_DEFINITIONS


# --- Universe & Ticker Validation ---
@app.get("/api/stocks/search")
def api_search_stocks(q: str = Query(default=""), include_benchmarks: bool = False) -> dict[str, Any]:
    items = search_universe(q, include_benchmarks=include_benchmarks)
    return {"count": len(items), "items": [i.model_dump() for i in items]}


@app.post("/api/stocks/validate")
def api_validate_stocks(payload: dict[str, Any]) -> dict[str, Any]:
    tickers = payload.get("tickers", [])
    provider = payload.get("provider", "local_research")
    if not isinstance(tickers, list):
        raise HTTPException(status_code=400, detail="'tickers' must be a list of symbols.")
    return parse_and_validate_tickers(tickers, provider=provider)


@app.post("/api/stocks/import-csv")
async def api_import_stocks_csv(file: UploadFile = File(...), provider: str = "local_research") -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")
    parsed = parse_ticker_csv(text)
    if not parsed:
        raise HTTPException(status_code=400, detail="No valid ticker symbols found in CSV.")
    return parse_and_validate_tickers(parsed, provider=provider)


# --- Projects ---
@app.get("/api/projects")
def api_list_projects() -> list[dict[str, Any]]:
    projects = storage.list_projects()
    if not projects:
        # Seed one default starter project for first-time evaluation
        default = storage.create_project(
            name="Core Multi-Sector Research Universe",
            benchmark="SPY",
            currency="USD",
            provider="local_research",
            tickers=["AAPL", "MSFT", "NVDA", "JPM", "LLY", "PG", "XOM", "CAT"],
            description="Default 8-stock cross-sector research project.",
        )
        return [default]
    return projects


@app.post("/api/projects")
def api_create_project(body: ProjectCreate) -> dict[str, Any]:
    return storage.create_project(
        name=body.name,
        benchmark=body.benchmark,
        currency=body.currency,
        provider=body.provider,
        tickers=body.tickers,
        description=body.description,
    )


@app.put("/api/projects/{project_id}")
def api_update_project(project_id: str, body: ProjectUpdate) -> dict[str, Any]:
    updated = storage.update_project(project_id, body.model_dump())
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found.")
    return updated


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> dict[str, str]:
    if not storage.delete_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"status": "deleted"}


# --- Market Data & Analytics ---
@app.post("/api/analytics")
def api_compute_analytics(req: MarketDataRequest) -> dict[str, Any]:
    try:
        bundle = fetch_aligned_market_data(req)
        analytics = compute_universe_analytics(
            bundle,
            return_method=req.return_method,
            risk_free_rate=req.risk_free_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Market-data provider error: {exc}") from exc

    storage.log_event(
        "market_data_refreshed",
        None,
        {
            "provider": bundle["provider"],
            "period": req.period.value,
            "benchmark": bundle["benchmark"],
            "included": bundle["included_tickers"],
            "observations": bundle["observation_count"],
        },
    )

    return {
        "provider": bundle["provider"],
        "provider_note": bundle["provider_note"],
        "data_delay_status": bundle["data_delay_status"],
        "last_refresh_at": bundle["last_refresh_at"],
        "benchmark_symbol": bundle["benchmark"],
        "requested_period": bundle["requested_period"],
        "requested_start_date": bundle["requested_start_date"],
        "requested_end_date": bundle["requested_end_date"],
        "actual_start_date": bundle["actual_start_date"],
        "actual_end_date": bundle["actual_end_date"],
        "observation_count": bundle["observation_count"],
        "included_tickers": bundle["included_tickers"],
        "excluded_tickers": bundle["excluded_tickers"],
        "warnings": bundle["warnings"],
        "missing_data_report": bundle["missing_data_report"],
        "analytics": analytics,
    }


@app.post("/api/analytics/export-csv")
def api_export_stocks_csv(req: MarketDataRequest) -> PlainTextResponse:
    try:
        bundle = fetch_aligned_market_data(req)
        analytics = compute_universe_analytics(bundle, return_method=req.return_method, risk_free_rate=req.risk_free_rate)
        csv_text = export_stocks_csv(analytics)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="ouvc_stock_analytics.csv"'},
    )


# --- Constraints Validation ---
@app.post("/api/constraints/validate")
def api_validate_constraints(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        mkt_req = MarketDataRequest(**payload["market_request"])
        constraints = PortfolioConstraints(**payload["constraints"])
        bundle = fetch_aligned_market_data(mkt_req)
        analytics = compute_universe_analytics(bundle, return_method=mkt_req.return_method, risk_free_rate=mkt_req.risk_free_rate)
        return validate_constraints_feasibility(constraints, analytics["stock_metrics"])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Optimization (Classical & QAOA) ---
@app.post("/api/optimize")
def api_run_optimization(req: OptimizationRequest) -> dict[str, Any]:
    try:
        bundle = fetch_aligned_market_data(req.market_request)
        analytics = compute_universe_analytics(
            bundle,
            return_method=req.market_request.return_method,
            risk_free_rate=req.market_request.risk_free_rate,
        )
        stock_returns_df: pd.DataFrame = compute_returns(bundle["prices_df"], req.market_request.return_method)  # type: ignore[assignment]
        result = run_optimization_job(req, bundle, analytics, stock_returns_df)
        storage.save_run(result, req.model_dump())
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {exc}") from exc


@app.get("/api/runs")
def api_list_runs(project_id: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
    return storage.list_runs(project_id=project_id, limit=limit)


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> dict[str, Any]:
    rec = storage.get_run(run_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Run not found.")
    return rec["result"]


@app.get("/api/runs/{run_id}/export/csv")
def api_export_run_csv(run_id: str) -> PlainTextResponse:
    rec = storage.get_run(run_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Run not found.")
    csv_text = export_candidates_csv(rec["result"])
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="ouvc_candidates_{run_id}.csv"'},
    )


@app.get("/api/runs/{run_id}/export/pdf")
def api_export_run_pdf(run_id: str) -> Response:
    rec = storage.get_run(run_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Run not found.")
    pdf_bytes = export_run_pdf(rec["result"])
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="ouvc_report_{run_id}.pdf"'},
    )


# --- Stage 2 Capital Allocation ---
@app.post("/api/allocate")
def api_allocate_capital(req: AllocationRequest) -> dict[str, Any]:
    try:
        bundle = fetch_aligned_market_data(req.market_request)
        analytics = compute_universe_analytics(
            bundle,
            return_method=req.market_request.return_method,
            risk_free_rate=req.market_request.risk_free_rate,
        )
        all_tickers = analytics["tickers"]
        selected_indices = [all_tickers.index(t) for t in req.tickers if t in all_tickers]
        if not selected_indices:
            raise ValueError("None of the requested tickers exist in the aligned analytics universe.")
        import numpy as np

        mu = np.array(analytics["mu"], dtype=float)
        sigma = np.array(analytics["sigma"], dtype=float)
        weights = compute_weights(
            selected_indices,
            mu,
            sigma,
            req.method,
            risk_aversion_lambda=req.risk_aversion_lambda,
            min_weight=req.min_weight,
            max_weight=req.max_weight,
        )
        latest_prices = {m["ticker"]: m["latest_price"] for m in analytics["stock_metrics"]}
        return discretize_shares(all_tickers, weights, latest_prices, req.capital_usd)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Walk-Forward Historical Backtesting ---
@app.post("/api/backtest")
def api_run_backtest(req: BacktestRequest) -> dict[str, Any]:
    try:
        universe_tickers = None
        if req.project_id:
            proj = storage.get_project(req.project_id)
            if proj:
                universe_tickers = proj.get("tickers")
        result = run_backtest(req, universe_tickers=universe_tickers)
        storage.save_backtest(result, req.model_dump())
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/audit-logs")
def api_audit_logs(limit: int = 40) -> list[dict[str, Any]]:
    return storage.list_audit_logs(limit=limit)


# --- Static Frontend ---
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))

"""Integration tests for FastAPI endpoints, exports (CSV/PDF), and walk-forward backtester."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_and_projects_lifecycle():
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    created = client.post(
        "/api/projects",
        json={
            "name": "Test Quant Universe",
            "benchmark": "SPY",
            "currency": "USD",
            "provider": "local_research",
            "tickers": ["AAPL", "MSFT", "PG", "JPM"],
        },
    )
    assert created.status_code == 200
    pid = created.json()["project_id"]

    listed = client.get("/api/projects")
    assert any(p["project_id"] == pid for p in listed.json())


def test_optimize_export_csv_pdf_and_backtest():
    opt_res = client.post(
        "/api/optimize",
        json={
            "market_request": {
                "tickers": ["AAPL", "MSFT", "PG", "JPM"],
                "benchmark": "SPY",
                "provider": "local_research",
                "period": "1y",
            },
            "constraints": {
                "exact_k": 2,
                "risk_aversion_lambda": 0.5,
            },
            "solver_type": "qaoa_statevector",
            "qaoa_depth_p": 1,
            "shots": 256,
            "max_iterations": 15,
            "seed": 7,
        },
    )
    assert opt_res.status_code == 200
    body = opt_res.json()
    run_id = body["run_id"]
    assert body["feasible_count"] > 0

    # Re-fetch run record
    fetched = client.get(f"/api/runs/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["run_id"] == run_id

    # CSV export
    csv_res = client.get(f"/api/runs/{run_id}/export/csv")
    assert csv_res.status_code == 200
    assert "objective_score_lower_is_better" in csv_res.text

    # PDF export
    pdf_res = client.get(f"/api/runs/{run_id}/export/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.content[:4] == b"%PDF"

    # Walk-forward backtest
    bt_res = client.post(
        "/api/backtest",
        json={
            "selected_tickers": body["best_observed_candidate"]["selected_tickers"],
            "allocation_method": "inverse_volatility",
            "benchmark": "SPY",
            "provider": "local_research",
            "period": "2y",
            "rebalance_frequency": "monthly",
            "transaction_cost_bps": 10,
            "slippage_bps": 5,
            "train_lookback_days": 60,
        },
    )
    assert bt_res.status_code == 200
    bt_body = bt_res.json()
    assert "HYPOTHETICAL" in bt_body["disclaimer"]
    assert len(bt_body["equity_curve"]) > 100


def test_frontend_static_and_allocation_and_noisy_sa():
    idx_res = client.get("/")
    assert idx_res.status_code == 200
    assert "O-UVC" in idx_res.text

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200

    alloc_res = client.post(
        "/api/allocate",
        json={
            "tickers": ["AAPL", "MSFT", "PG"],
            "market_request": {
                "tickers": ["AAPL", "MSFT", "PG", "JPM"],
                "benchmark": "SPY",
                "provider": "local_research",
                "period": "1y",
            },
            "method": "markowitz_mvo",
            "capital_usd": 50000.0,
        },
    )
    assert alloc_res.status_code == 200
    alloc_body = alloc_res.json()
    assert alloc_body["invested_usd"] <= 50000.0
    assert len(alloc_body["positions"]) == 3

    # Range cardinality [2, 3] with slack qubits on Noisy QAOA & Simulated Annealing
    for solver in ("qaoa_noisy_sim", "simulated_annealing"):
        res = client.post(
            "/api/optimize",
            json={
                "market_request": {
                    "tickers": ["AAPL", "MSFT", "PG", "JPM"],
                    "benchmark": "SPY",
                    "provider": "local_research",
                    "period": "1y",
                },
                "constraints": {
                    "exact_k": None,
                    "min_k": 2,
                    "max_k": 3,
                    "risk_aversion_lambda": 0.5,
                },
                "solver_type": solver,
                "qaoa_depth_p": 1,
                "shots": 256,
                "max_iterations": 10,
                "sa_steps": 300,
                "sa_restarts": 4,
            },
        )
        assert res.status_code == 200
        assert res.json()["qubo_summary"]["num_slack_qubits"] >= 1
        assert res.json()["feasible_count"] > 0

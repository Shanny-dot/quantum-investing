"""Mocked integration tests for IBM Quantum Runtime, Polygon/Tiingo providers, and QAOA beta sweep."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from qiskit.providers.fake_provider import GenericBackendV2

from app.config import runtime_secrets
from app.main import app


client = TestClient(app)


def test_credentials_vault_never_exposes_raw_secrets():
    runtime_secrets.clear()
    res = client.post(
        "/api/settings/credentials",
        json={
            "ibm_quantum_token": "secret_ibm_tok_12345",
            "polygon_api_key": "secret_poly_key_67890",
            "tiingo_api_key": "secret_tiingo_key_abcde",
            "polygon_realtime_licensed": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ibm_quantum_configured"] is True
    assert body["polygon_configured"] is True
    assert body["tiingo_configured"] is True
    assert "secret_ibm_tok_12345" not in res.text
    assert "secret_poly_key_67890" not in res.text
    assert "secret_tiingo_key_abcde" not in res.text

    health = client.get("/api/health")
    assert "secret_ibm_tok_12345" not in health.text
    runtime_secrets.clear()


def test_polygon_and_tiingo_mocked_analytics(monkeypatch):
    import httpx

    runtime_secrets.update(polygon_api_key="poly_test", tiingo_api_key="tiingo_test", polygon_realtime_licensed=False)
    base_dt = datetime(2026, 11, 1, tzinfo=timezone.utc)
    poly_bars = [
        {"t": int((base_dt + timedelta(days=i)).timestamp() * 1000), "c": 100.0 + i * 0.8, "v": 1_000_000}
        for i in range(15)
    ]
    tiingo_bars = [
        {"date": (base_dt + timedelta(days=i)).date().isoformat() + "T00:00:00Z", "adjClose": 100.0 + i * 0.6, "close": 100.0 + i * 0.6, "volume": 500_000}
        for i in range(15)
    ]

    class FakeResp:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kwargs):
            if "api.polygon.io" in url:
                return FakeResp({"results": poly_bars})
            if "api.tiingo.com" in url:
                return FakeResp(tiingo_bars)
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx, "Client", FakeClient)

    poly_res = client.post(
        "/api/analytics",
        json={"tickers": ["AAPL", "MSFT"], "benchmark": "SPY", "provider": "polygon", "period": "1m", "force_refresh": True},
    )
    assert poly_res.status_code == 200
    assert poly_res.json()["provider"] == "polygon"
    assert poly_res.json()["data_delay_status"] == "delayed"

    tiingo_res = client.post(
        "/api/analytics",
        json={"tickers": ["AAPL", "MSFT"], "benchmark": "SPY", "provider": "tiingo", "period": "1m", "force_refresh": True},
    )
    assert tiingo_res.status_code == 200
    assert tiingo_res.json()["provider"] == "tiingo"
    assert tiingo_res.json()["data_delay_status"] == "end_of_day"
    runtime_secrets.clear()


def test_qaoa_beta_sweep_local_simulator():
    res = client.post(
        "/api/qaoa/beta-sweep",
        json={
            "market_request": {"tickers": ["AAPL", "MSFT", "PG", "JPM"], "benchmark": "SPY", "provider": "local_research", "period": "1y"},
            "constraints": {"exact_k": 2, "risk_aversion_lambda": 0.5},
            "qaoa_depth_p": 1,
            "gamma_value": 0.5,
            "beta_min": 0.0,
            "beta_max": 3.14,
            "num_points": 5,
            "shots": 256,
            "use_ibm_runtime": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["points"]) == 5
    assert body["points"][0]["qaoa_beta_angle"] == 0.0


def test_ibm_runtime_mocked_backend_async_poll_and_custom_beta(monkeypatch):
    import app.ibm_runtime as ibm_mod

    runtime_secrets.update(ibm_quantum_token="ibm_test_tok")
    fake_backend = GenericBackendV2(num_qubits=5, seed=11)
    fake_backend.status = lambda: SimpleNamespace(pending_jobs=2, status_msg="active")

    class FakeBitArray:
        def __init__(self, counts):
            self._counts = counts

        def get_counts(self):
            return self._counts

    class FakeJob:
        def __init__(self, job_id, counts, status_text="DONE"):
            self._id = job_id
            self._counts = counts
            self._status = status_text

        def job_id(self):
            return self._id

        def status(self):
            return self._status

        def usage(self):
            return 1.25

        def result(self):
            return [SimpleNamespace(data=SimpleNamespace(meas=FakeBitArray(self._counts)))]

    fake_counts = {"0011": 180, "0101": 60, "1010": 16}
    job_store = {"ibm_job_async_1": FakeJob("ibm_job_async_1", fake_counts, status_text="DONE")}

    class FakeSamplerV2:
        def __init__(self, mode=None):
            self.mode = mode

        def run(self, pubs, shots=256):
            return FakeJob("ibm_job_sync_1", fake_counts, status_text="DONE")

    class FakeSession:
        def __init__(self, backend=None):
            self.backend = backend

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeService:
        def backends(self, **kwargs):
            return [fake_backend]

        def backend(self, name):
            return fake_backend

        def least_busy(self, **kwargs):
            return fake_backend

        def job(self, job_id):
            return job_store[job_id]

    monkeypatch.setattr(ibm_mod, "get_ibm_service", lambda: FakeService())
    monkeypatch.setattr(ibm_mod, "_import_ibm_runtime", lambda: (FakeService, FakeSamplerV2, FakeSession))

    # 1. List backends
    b_res = client.get("/api/ibm/backends?min_qubits=4")
    assert b_res.status_code == 200
    assert b_res.json()["count"] == 1

    # 2. Run QAOA on IBM Runtime with explicit custom QAOA beta/gamma angles
    opt_res = client.post(
        "/api/optimize",
        json={
            "market_request": {"tickers": ["AAPL", "MSFT", "PG", "JPM"], "benchmark": "SPY", "provider": "local_research", "period": "1y"},
            "constraints": {"exact_k": 2, "risk_aversion_lambda": 0.5},
            "solver_type": "qaoa_ibm_runtime",
            "qaoa_depth_p": 1,
            "shots": 256,
            "custom_qaoa_gamma": [0.42],
            "custom_qaoa_beta": [0.78],
            "ibm_execution_mode": "warm_start_hardware",
            "wait_for_ibm_result": True,
        },
    )
    assert opt_res.status_code == 200
    opt_body = opt_res.json()
    assert opt_body["qaoa_details"]["optimal_qaoa_beta_angles"] == [0.78]
    assert opt_body["qaoa_details"]["ibm_runtime"]["job_id"] == "ibm_job_sync_1"
    assert opt_body["feasible_count"] > 0

    # 3. Async submit + poll
    class AsyncSamplerV2:
        def __init__(self, mode=None):
            pass

        def run(self, pubs, shots=256):
            return FakeJob("ibm_job_async_1", fake_counts, status_text="QUEUED")

    monkeypatch.setattr(ibm_mod, "_import_ibm_runtime", lambda: (FakeService, AsyncSamplerV2, FakeSession))
    async_res = client.post(
        "/api/optimize",
        json={
            "market_request": {"tickers": ["AAPL", "MSFT", "PG", "JPM"], "benchmark": "SPY", "provider": "local_research", "period": "1y"},
            "constraints": {"exact_k": 2, "risk_aversion_lambda": 0.5},
            "solver_type": "qaoa_ibm_runtime",
            "qaoa_depth_p": 1,
            "shots": 256,
            "wait_for_ibm_result": False,
        },
    )
    assert async_res.status_code == 200
    async_body = async_res.json()
    assert async_body["status"] == "queued"

    poll_res = client.get(f"/api/ibm/jobs/ibm_job_async_1?run_id={async_body['run_id']}")
    assert poll_res.status_code == 200
    poll_body = poll_res.json()
    assert poll_body["is_done"] is True
    assert poll_body["finalized_run"]["status"] == "completed"
    assert poll_body["finalized_run"]["feasible_count"] > 0
    runtime_secrets.clear()


def test_live_password_auth_and_ui_credential_lock(monkeypatch):
    monkeypatch.setenv("OUVC_ACCESS_PASSWORD", "super-secret-pass")
    monkeypatch.delenv("OUVC_ALLOW_UI_CREDENTIALS", raising=False)

    # Render health probe must stay open without auth
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["credentials"]["auth_enabled"] is True
    assert health.json()["credentials"]["allow_ui_credentials"] is False

    # Protected routes reject unauthenticated or wrong-password requests
    unauth_page = client.get("/")
    assert unauth_page.status_code == 401
    assert "Unlock Dashboard" in unauth_page.text
    assert client.get("/api/projects", auth=("admin", "wrong")).status_code == 401

    # Cookie login flow (used inside Hugging Face Spaces iframe)
    bad_login = client.post("/api/auth/login", json={"password": "wrong"})
    assert bad_login.status_code == 401
    good_login = client.post("/api/auth/login", json={"password": "super-secret-pass"})
    assert good_login.status_code == 200
    assert "ouvc_session" in good_login.cookies
    assert client.get("/api/projects").status_code == 200
    assert client.get("/").status_code == 200
    client.post("/api/auth/logout")

    # Correct HTTP Basic Auth also succeeds
    ok = client.get("/api/projects", auth=("manager", "super-secret-pass"))
    assert ok.status_code == 200

    # UI credential override endpoints are locked in production mode
    locked_post = client.post(
        "/api/settings/credentials",
        auth=("manager", "super-secret-pass"),
        json={"ibm_quantum_token": "should_be_rejected"},
    )
    assert locked_post.status_code == 403
    locked_del = client.delete("/api/settings/credentials", auth=("manager", "super-secret-pass"))
    assert locked_del.status_code == 403


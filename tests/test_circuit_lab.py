"""Tests for Circuit Lab: selecting circuits, injecting Financial Beta, custom OpenQASM 3, and stock estimates."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_circuit_lab_composer_and_risk_coupled_and_qaoa(monkeypatch):
    monkeypatch.delenv("OUVC_ACCESS_PASSWORD", raising=False)
    for template in ("ry_cnot_composer", "beta_risk_coupled", "qaoa_portfolio"):
        res = client.post(
            "/api/circuit-lab/run",
            json={
                "market_request": {
                    "tickers": ["AAPL", "MSFT", "PG"],
                    "benchmark": "SPY",
                    "provider": "local_research",
                    "period": "1y",
                },
                "circuit_template": template,
                "beta_encoding_mode": "target_beta_tilt",
                "target_financial_beta": 1.0,
                "beta_scale": 0.6,
                "shots": 256,
                "backend_target": "local_statevector",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["qubit_count"] == 3
        assert len(body["basis_probabilities"]) == 8  # all 2^3 = 8 basis states 000..111
        assert len(body["stock_predictions"]) == 3
        assert len(body["gates"]) > 0
        assert "OPENQASM 3" in body["qasm3_export"]
        assert "OPENQASM 2" in body["qasm2_export"]
        for sp in body["stock_predictions"]:
            assert sp["financial_beta"] is not None
            assert sp["est_5d_band_low"] <= sp["est_5d_mid_price"] <= sp["est_5d_band_high"]
            assert 0.0 <= sp["quantum_selection_prob"] <= 1.0

        if template == "ry_cnot_composer":
            # Only middle qubit q[1] has RY to the left of blue CNOT; q[0] and q[2] have RY to the right
            gates = body["gates"]
            assert body["gate_counts"].get("ry") == 3
            assert gates[0]["name"] == "RY" and gates[0]["qubits"] == [1]
            cx_pos = {g["qubits"][1]: idx for idx, g in enumerate(gates) if g["name"] == "CX"}
            ry_pos = {g["qubits"][0]: idx for idx, g in enumerate(gates) if g["name"] == "RY"}
            assert ry_pos[1] < cx_pos[0]
            assert ry_pos[0] > cx_pos[0]
            assert ry_pos[2] > cx_pos[2]


def test_circuit_lab_custom_qasm3_and_theta_override(monkeypatch):
    monkeypatch.delenv("OUVC_ACCESS_PASSWORD", raising=False)
    qasm3_code = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
ry(1.7) q[1];
cx q[1], q[0];
ry(1.428) q[0];
cx q[1], q[2];
ry(2.4) q[2];"""

    res = client.post(
        "/api/circuit-lab/run",
        json={
            "market_request": {
                "tickers": ["AAPL", "MSFT", "PG"],
                "benchmark": "SPY",
                "provider": "local_research",
                "period": "1y",
            },
            "circuit_template": "custom_qasm",
            "custom_qasm": qasm3_code,
            "inject_beta_layer_on_custom": True,
            "custom_thetas": {"AAPL": 2.4},
            "shots": 512,
            "backend_target": "local_noisy",
            "noise_rate": 0.02,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["backend_name"] == "qiskit_noisy_simulator"
    assert body["qubit_encodings"][0]["ticker"] == "AAPL"
    assert body["qubit_encodings"][0]["theta_rad"] == 2.4
    assert body["qubit_encodings"][0]["is_overridden"] is True
    assert len(body["ranked_portfolios"]) > 0
    scores = [p["objective_score"] for p in body["ranked_portfolios"]]
    assert scores == sorted(scores)


def test_even_stocks_plus_market_index_hub_circuit(monkeypatch):
    monkeypatch.delenv("OUVC_ACCESS_PASSWORD", raising=False)

    # Odd number of stocks must be rejected with a clear message
    odd_res = client.post(
        "/api/circuit-lab/run",
        json={
            "market_request": {"tickers": ["AAPL", "MSFT", "NVDA"], "benchmark": "SPY", "provider": "local_research", "period": "1y"},
            "circuit_template": "even_stocks_market_index",
        },
    )
    assert odd_res.status_code == 400
    assert "EVEN" in odd_res.json()["detail"]

    # Even number of stocks (4 stocks) + 1 Market Index (SPY) => 5 qubits, SPY at middle q[2]
    ok_res = client.post(
        "/api/circuit-lab/run",
        json={
            "market_request": {"tickers": ["AAPL", "MSFT", "PG", "JPM"], "benchmark": "SPY", "provider": "local_research", "period": "1y"},
            "circuit_template": "even_stocks_market_index",
            "shots": 512,
        },
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["qubit_count"] == 5
    assert body["market_index_qubit"] == 2
    assert body["market_index_position_1based"] == 3  # (4/2) + 1 = 3rd qubit
    assert body["qubit_labels"] == ["AAPL", "MSFT", "SPY (Index)", "PG", "JPM"]
    assert len(body["basis_probabilities"]) == 32  # 2^5 = 32 basis states
    assert len(body["stock_predictions"]) == 5
    assert body["stock_predictions"][2]["role"] == "market_index"
    # Verify SPY q[2] has RY on left of CNOTs and all 4 stock qubits have RY strictly to the right of their CNOT
    gates = body["gates"]
    assert gates[0]["name"] == "RY" and gates[0]["qubits"] == [2]
    cx_pos = {g["qubits"][1]: idx for idx, g in enumerate(gates) if g["name"] == "CX"}
    ry_pos = {g["qubits"][0]: idx for idx, g in enumerate(gates) if g["name"] == "RY"}
    for stock_q in (0, 1, 3, 4):
        assert ry_pos[stock_q] > cx_pos[stock_q]

    # Also verify DIA benchmark works as middle Market Index for 2 stocks => 3 qubits, pos (2/2)+1 = 2 (q[1])
    dia_res = client.post(
        "/api/circuit-lab/run",
        json={
            "market_request": {"tickers": ["AAPL", "NVDA"], "benchmark": "DIA", "provider": "local_research", "period": "1y"},
            "circuit_template": "even_stocks_market_index",
            "shots": 256,
        },
    )
    assert dia_res.status_code == 200
    dia_body = dia_res.json()
    assert dia_body["qubit_count"] == 3
    assert dia_body["market_index_qubit"] == 1
    assert dia_body["market_index_position_1based"] == 2
    assert dia_body["qubit_labels"] == ["AAPL", "DIA (Index)", "NVDA"]


def test_first_constraint_excludes_beta_outside_0_to_1_from_circuit(monkeypatch):
    monkeypatch.delenv("OUVC_ACCESS_PASSWORD", raising=False)
    import math

    # AAPL and NVDA have Beta > 1; PG and LLY have Beta in [0, 1].
    # With require_stock_beta_0_to_1=True, AAPL and NVDA must NOT enter the circuit or calculations.
    # Market Index SPY uses market_index_rise_prob=0.60 directly (no Beta) -> theta = 2*asin(sqrt(0.60)).
    res = client.post(
        "/api/circuit-lab/run",
        json={
            "market_request": {"tickers": ["AAPL", "NVDA", "PG", "LLY"], "benchmark": "SPY", "provider": "local_research", "period": "1y"},
            "require_stock_beta_0_to_1": True,
            "circuit_template": "even_stocks_market_index",
            "market_index_rise_prob": 0.60,
            "shots": 256,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["qubit_count"] == 3  # 2 eligible stocks (PG, LLY) + 1 SPY index
    assert body["qubit_labels"] == ["PG", "SPY (Index)", "LLY"]
    assert len(body["basis_probabilities"]) == 8  # 2^3 = 8 basis states
    excluded_tickers = {e["ticker"] for e in body["excluded_by_beta_constraint"]}
    assert excluded_tickers == {"AAPL", "NVDA"}
    for sp in body["stock_predictions"]:
        if sp["role"] == "market_index":
            assert sp["financial_beta"] is None
            assert sp["prior_prob_p"] == pytest.approx(0.60, abs=1e-4)
            assert sp["ry_theta_rad"] == pytest.approx(2.0 * math.asin(math.sqrt(0.60)), abs=1e-3)
        else:
            assert sp["ticker"] not in {"AAPL", "NVDA"}
            assert 0.0 <= sp["financial_beta"] <= 1.0
            assert sp["prior_prob_p"] == pytest.approx(1.0 - sp["financial_beta"], abs=1e-3)
            assert sp["ry_theta_rad"] == pytest.approx(2.0 * math.asin(math.sqrt(1.0 - sp["financial_beta"])), abs=1e-3)

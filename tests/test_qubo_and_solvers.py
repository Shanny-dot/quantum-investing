"""Unit tests for constraints, QUBO->Ising exactness, Qiskit QAOA, and classical baselines."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from app.analytics import compute_returns, compute_universe_analytics
from app.constraints import validate_constraints_feasibility
from app.market_data import fetch_aligned_market_data
from app.qubo import build_qubo_and_ising
from app.schemas import (
    AllocationMethod,
    HistoricalPeriod,
    MarketDataRequest,
    OptimizationRequest,
    PortfolioConstraints,
    QAOAOptimizer,
    ReturnMethod,
    SolverType,
)
from app.solvers import run_optimization_job


def test_qubo_ising_equivalence_for_all_bitstrings():
    tickers = ["A", "B", "C", "D"]
    mu = np.array([0.14, 0.10, 0.18, 0.07])
    sigma = np.array(
        [
            [0.04, 0.01, 0.02, 0.005],
            [0.01, 0.03, 0.008, 0.004],
            [0.02, 0.008, 0.09, 0.01],
            [0.005, 0.004, 0.01, 0.02],
        ]
    )
    betas = np.array([1.1, 0.9, 1.5, 0.6])
    sectors = ["Tech", "Tech", "Health", "Staples"]
    constraints = PortfolioConstraints(exact_k=2, max_per_sector=1, risk_aversion_lambda=0.5)

    qubo_res = build_qubo_and_ising(tickers, mu, sigma, betas, sectors, constraints, max_qubits_for_slack=12)
    diag = np.real(qubo_res.hamiltonian.to_matrix().diagonal()) + qubo_res.ising_offset

    # Verify QUBO energy matches Ising diagonal across all 2^N basis states (little-endian index check)
    for bits in itertools.product((0, 1), repeat=qubo_res.total_qubits):
        qubo_e = qubo_res.evaluate_qubo_energy(np.array(bits))
        # Basis index where qubit i has bit bits[i]: sum_i bits[i] * 2^i
        basis_idx = sum(b << i for i, b in enumerate(bits))
        assert qubo_e == pytest.approx(float(diag[basis_idx]), abs=1e-7)


def test_constraints_mutual_feasibility_detection():
    bundle = fetch_aligned_market_data(
        MarketDataRequest(tickers=["AAPL", "MSFT", "NVDA"], benchmark="SPY", period=HistoricalPeriod.SIX_MONTHS)
    )
    analytics = compute_universe_analytics(bundle)
    # Require K=2 with max_per_sector=1 when all 3 stocks are Technology -> infeasible
    infeasible_c = PortfolioConstraints(exact_k=2, max_per_sector=1)
    res = validate_constraints_feasibility(infeasible_c, analytics["stock_metrics"])
    assert not res["is_feasible"]
    assert any("Sector caps" in e for e in res["errors"])


def test_exact_enumeration_and_qaoa_statevector_pipeline():
    mkt_req = MarketDataRequest(
        tickers=["AAPL", "MSFT", "PG", "JPM", "LLY"],
        benchmark="SPY",
        period=HistoricalPeriod.ONE_YEAR,
    )
    bundle = fetch_aligned_market_data(mkt_req)
    analytics = compute_universe_analytics(bundle, return_method=ReturnMethod.SIMPLE, risk_free_rate=0.04)
    stock_rets = compute_returns(bundle["prices_df"], ReturnMethod.SIMPLE)
    constraints = PortfolioConstraints(exact_k=2, max_per_sector=1, risk_aversion_lambda=0.5)

    exact_req = OptimizationRequest(
        market_request=mkt_req,
        constraints=constraints,
        solver_type=SolverType.EXACT_ENUMERATION,
        allocation_method=AllocationMethod.EQUAL_WEIGHT,
    )
    exact_res = run_optimization_job(exact_req, bundle, analytics, stock_rets)
    assert exact_res["global_optimum_status"] == "PROVEN_BY_EXHAUSTIVE_ENUMERATION"
    assert exact_res["quantum_advantage_claimed"] is False
    assert exact_res["feasible_count"] > 0
    best_exact = exact_res["best_observed_candidate"]

    # Verify candidates are sorted ascending by objective_score
    scores = [c["objective_score"] for c in exact_res["feasible_candidates"]]
    assert scores == sorted(scores)

    # Run QAOA Statevector on the exact same problem
    qaoa_req = OptimizationRequest(
        market_request=mkt_req,
        constraints=constraints,
        solver_type=SolverType.QAOA_STATEVECTOR,
        qaoa_depth_p=2,
        shots=1024,
        optimizer=QAOAOptimizer.COBYLA,
        max_iterations=30,
        seed=42,
    )
    qaoa_res = run_optimization_job(qaoa_req, bundle, analytics, stock_rets)
    assert qaoa_res["global_optimum_status"] == "UNKNOWN_HEURISTIC_OR_SAMPLED"
    assert qaoa_res["quantum_advantage_claimed"] is False
    assert qaoa_res["qaoa_details"] is not None
    assert len(qaoa_res["qaoa_details"]["iteration_history"]) > 0
    assert len(qaoa_res["qaoa_details"]["optimal_qaoa_gamma_angles"]) == 2
    assert len(qaoa_res["qaoa_details"]["optimal_qaoa_beta_angles"]) == 2
    assert qaoa_res["feasible_count"] > 0
    # QAOA best objective cannot beat proven global optimum
    assert qaoa_res["best_observed_candidate"]["objective_score"] >= best_exact["objective_score"] - 1e-6

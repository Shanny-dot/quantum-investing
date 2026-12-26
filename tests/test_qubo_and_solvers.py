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


def test_qaoa_with_middle_market_index_qubit_even_stocks():
    mkt_req = MarketDataRequest(
        tickers=["AAPL", "MSFT", "PG", "JPM"],
        benchmark="SPY",
        period=HistoricalPeriod.ONE_YEAR,
    )
    bundle = fetch_aligned_market_data(mkt_req)
    analytics = compute_universe_analytics(bundle, return_method=ReturnMethod.SIMPLE, risk_free_rate=0.04)
    stock_rets = compute_returns(bundle["prices_df"], ReturnMethod.SIMPLE)
    constraints = PortfolioConstraints(exact_k=2, risk_aversion_lambda=0.5)

    # 4 even stocks + 1 middle Market Index (SPY) -> 5 qubits q[0]..q[4] with SPY at q[2] (pos 3)
    qaoa_req = OptimizationRequest(
        market_request=mkt_req,
        constraints=constraints,
        solver_type=SolverType.QAOA_STATEVECTOR,
        qaoa_depth_p=1,
        shots=512,
        max_iterations=15,
        include_market_index_qubit=True,
        seed=42,
    )
    res = run_optimization_job(qaoa_req, bundle, analytics, stock_rets)
    assert res["qubo_summary"]["total_qubits"] == 5
    assert res["qubo_summary"]["market_index_qubit"] == 2
    assert res["qubo_summary"]["market_index_position_1based"] == 3
    assert res["qubo_summary"]["qubit_labels"] == ["AAPL", "MSFT", "SPY (Index)", "PG", "JPM"]
    assert res["qaoa_details"]["qubit_count"] == 5
    assert "qreg q[5];" in res["qaoa_details"]["qasm_export"]
    assert res["feasible_count"] > 0
    for c in res["feasible_candidates"]:
        assert len(c["bitstring"]) == 4
        assert "SPY" not in c["selected_tickers"]

    # Odd number of stocks with include_market_index_qubit=True must fail cleanly
    odd_req = MarketDataRequest(tickers=["AAPL", "MSFT", "PG"], benchmark="SPY", period=HistoricalPeriod.ONE_YEAR)
    odd_bundle = fetch_aligned_market_data(odd_req)
    odd_analytics = compute_universe_analytics(odd_bundle)
    odd_rets = compute_returns(odd_bundle["prices_df"], ReturnMethod.SIMPLE)
    with pytest.raises(ValueError, match="EVEN"):
        run_optimization_job(
            OptimizationRequest(
                market_request=odd_req,
                constraints=constraints,
                solver_type=SolverType.QAOA_STATEVECTOR,
                include_market_index_qubit=True,
            ),
            odd_bundle,
            odd_analytics,
            odd_rets,
        )


def test_qaoa_first_constraint_beta_0_to_1_excludes_high_beta_from_circuit():
    mkt_req = MarketDataRequest(
        tickers=["AAPL", "NVDA", "PG", "LLY"],
        benchmark="SPY",
        period=HistoricalPeriod.ONE_YEAR,
    )
    bundle = fetch_aligned_market_data(mkt_req)
    analytics = compute_universe_analytics(bundle, return_method=ReturnMethod.SIMPLE, risk_free_rate=0.04)
    stock_rets = compute_returns(bundle["prices_df"], ReturnMethod.SIMPLE)
    constraints = PortfolioConstraints(require_stock_beta_0_to_1=True, exact_k=2, risk_aversion_lambda=0.5)

    res = run_optimization_job(
        OptimizationRequest(
            market_request=mkt_req,
            constraints=constraints,
            solver_type=SolverType.QAOA_STATEVECTOR,
            qaoa_depth_p=1,
            shots=256,
            include_market_index_qubit=True,
        ),
        bundle,
        analytics,
        stock_rets,
    )
    # Only PG & LLY pass 0 <= beta <= 1 (+1 SPY index = 3 qubits); AAPL & NVDA excluded before circuit build
    assert res["provenance"]["eligible_tickers"] == ["PG", "LLY"]
    assert "AAPL" in res["provenance"]["ineligible_by_constraints"]
    assert "NVDA" in res["provenance"]["ineligible_by_constraints"]
    assert res["qubo_summary"]["total_qubits"] == 3
    assert res["qubo_summary"]["qubit_labels"] == ["PG", "SPY (Index)", "LLY"]
    assert res["best_observed_candidate"]["selected_tickers"] == ["PG", "LLY"]

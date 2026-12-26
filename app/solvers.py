"""Classical and Quantum (QAOA) optimization solvers for O-UVC (SRS Sec 7, 8, 9).

Implements:
1. Exact Enumeration (exhaustive 2^N or C(N,K) search; proves global optimum when run)
2. Simulated Annealing (seeded classical metaheuristic for larger universes)
3. Qiskit QAOA (StatevectorSampler & Noisy Simulator) with explicit gamma/beta
   angle tracking, circuit diagrams, OpenQASM export, little-endian bitstring
   decoding, objective-first candidate ranking, and honest provenance flags.
"""

from __future__ import annotations

import itertools
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from app.allocation import compute_weights, discretize_shares
from app.analytics import evaluate_portfolio_metrics
from app.config import settings
from app.constraints import evaluate_candidate_feasibility, validate_constraints_feasibility
from app.ibm_runtime import execute_ibm_qaoa, submit_ibm_beta_sweep
from app.qubo import QuboBuildResult, build_qubo_and_ising
from app.schemas import (
    AllocationMethod,
    BetaSweepRequest,
    IBMExecutionMode,
    OptimizationRequest,
    QAOAOptimizer,
    SolverType,
)


def build_qaoa_circuit(qubo_res: QuboBuildResult, depth_p: int) -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    """Construct an explicit parameterized QAOA QuantumCircuit from an Ising model."""
    n = qubo_res.total_qubits
    gammas = ParameterVector("gamma", depth_p)
    betas = ParameterVector("beta", depth_p)

    qc = QuantumCircuit(n, name=f"O-UVC_QAOA_p{depth_p}")
    qc.h(range(n))

    h = qubo_res.ising_linear
    J = qubo_res.ising_couplings

    for layer in range(depth_p):
        gamma_l = gammas[layer]
        beta_l = betas[layer]
        # Cost unitary exp(-i * gamma * H_C)
        for i in range(n):
            if abs(h[i]) > 1e-12:
                qc.rz(2.0 * float(h[i]) * gamma_l, i)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(J[i, j]) > 1e-12:
                    qc.rzz(2.0 * float(J[i, j]) * gamma_l, i, j)
        qc.barrier()
        # Mixer unitary exp(-i * beta * sum_i X_i)
        for i in range(n):
            qc.rx(2.0 * beta_l, i)
        if layer < depth_p - 1:
            qc.barrier()

    return qc, gammas, betas


def _spsa_minimize(
    fn,
    x0: np.ndarray,
    max_iter: int,
    seed: int,
) -> np.ndarray:
    """Lightweight deterministic SPSA optimizer for noisy QAOA landscapes."""
    rng = np.random.default_rng(seed)
    theta = x0.copy()
    best_theta = theta.copy()
    best_val = float(fn(theta))
    a = 0.25
    c = 0.12
    A = max(1.0, 0.1 * max_iter)
    alpha = 0.602
    gamma_exp = 0.101

    for k in range(1, max_iter + 1):
        ak = a / ((k + A) ** alpha)
        ck = c / (k ** gamma_exp)
        delta = rng.choice([-1.0, 1.0], size=len(theta))
        y_plus = float(fn(theta + ck * delta))
        y_minus = float(fn(theta - ck * delta))
        grad = (y_plus - y_minus) / (2.0 * ck * delta)
        theta = theta - ak * grad
        val = float(fn(theta))
        if val < best_val:
            best_val = val
            best_theta = theta.copy()
    return best_theta


def _extract_stock_bitstring(raw_qiskit_bs: str, stock_qubit_indices: list[int]) -> str:
    """Reverse Qiskit little-endian bitstring and project onto stock qubits (skipping market index/slack qubits)."""
    little_to_big = raw_qiskit_bs.replace(" ", "")[::-1]
    return "".join(little_to_big[q] for q in stock_qubit_indices)


def _decode_and_score_candidates(
    counts: dict[str, int],
    total_shots: int,
    eligible_tickers: list[str],
    num_asset_bits: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    betas_arr: np.ndarray,
    stock_metrics_map: dict[str, dict[str, Any]],
    stock_returns_df: pd.DataFrame,
    latest_prices: dict[str, float],
    req: OptimizationRequest,
    qubo_res: QuboBuildResult,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode Qiskit little-endian bitstrings, deduplicate asset selections, validate & rank by objective."""
    stock_q_indices = qubo_res.stock_qubit_indices or list(range(num_asset_bits))
    dedup_asset_counts: dict[str, int] = {}
    for raw_bitstring, cnt in counts.items():
        asset_bitstring = _extract_stock_bitstring(raw_bitstring, stock_q_indices)
        dedup_asset_counts[asset_bitstring] = dedup_asset_counts.get(asset_bitstring, 0) + int(cnt)

    candidates: list[dict[str, Any]] = []
    risk_lambda = req.constraints.risk_aversion_lambda
    rf = req.market_request.risk_free_rate

    for asset_bs, count in dedup_asset_counts.items():
        bits = [int(ch) for ch in asset_bs]
        selected_indices = [i for i, b in enumerate(bits) if b == 1]
        selected_tickers = [eligible_tickers[i] for i in selected_indices]
        is_feasible, violations = evaluate_candidate_feasibility(
            bits, eligible_tickers, stock_metrics_map, req.constraints
        )
        obj_score = qubo_res.evaluate_financial_objective(np.array(bits), mu, sigma, risk_lambda)

        if selected_indices:
            weights = compute_weights(
                selected_indices,
                mu,
                sigma,
                req.allocation_method,
                risk_aversion_lambda=risk_lambda,
            )
            fin_metrics = evaluate_portfolio_metrics(
                weights,
                mu,
                sigma,
                betas_arr,
                rf,
                stock_returns_df[eligible_tickers],
            )
            share_plan = discretize_shares(eligible_tickers, weights, latest_prices, req.capital_usd)
            weights_dict = {eligible_tickers[i]: round(float(weights[i]), 6) for i in selected_indices}
        else:
            fin_metrics = {
                "expected_return": 0.0,
                "volatility": 0.0,
                "sharpe_ratio": None,
                "financial_beta": 0.0,
                "max_drawdown": 0.0,
            }
            share_plan = {"capital_usd": req.capital_usd, "invested_usd": 0.0, "uninvested_cash_usd": req.capital_usd, "positions": []}
            weights_dict = {}

        candidates.append(
            {
                "bitstring": asset_bs,
                "selected_tickers": selected_tickers,
                "selected_count": len(selected_tickers),
                "measurement_count": count,
                "measurement_frequency": round(count / max(1, total_shots), 6),
                "objective_score": round(obj_score, 6),
                "is_feasible": is_feasible,
                "violations": violations,
                "weights": weights_dict,
                "share_allocation": share_plan,
                **fin_metrics,
            }
        )

    # SRS Sec 8: Rank feasible candidates strictly by objective score (lower is better), NOT measurement frequency!
    feasible = [c for c in candidates if c["is_feasible"]]
    infeasible = [c for c in candidates if not c["is_feasible"]]
    feasible.sort(key=lambda c: (c["objective_score"], -c["measurement_count"]))
    infeasible.sort(key=lambda c: (len(c["violations"]), c["objective_score"], -c["measurement_count"]))

    for idx, c in enumerate(feasible, start=1):
        c["rank"] = idx
    for c in infeasible:
        c["rank"] = None

    return feasible[: req.top_n], infeasible[: min(25, len(infeasible))]


def run_optimization_job(
    req: OptimizationRequest,
    market_bundle: dict[str, Any],
    analytics_bundle: dict[str, Any],
    stock_returns_df: pd.DataFrame,
) -> dict[str, Any]:
    """Execute classical or QAOA optimization and produce full reproducibility record."""
    t0 = time.perf_counter()
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    stock_metrics = analytics_bundle["stock_metrics"]
    stock_metrics_map = {m["ticker"]: m for m in stock_metrics}
    feasibility_check = validate_constraints_feasibility(req.constraints, stock_metrics)
    if not feasibility_check["is_feasible"]:
        raise ValueError("Infeasible constraints: " + " | ".join(feasibility_check["errors"]))

    eligible_tickers: list[str] = feasibility_check["eligible_tickers"]
    n_elig = len(eligible_tickers)
    if n_elig > settings.max_universe_size:
        raise ValueError(f"Eligible universe ({n_elig}) exceeds configured max_universe_size={settings.max_universe_size}.")

    # Slice mu, sigma, betas, sectors to eligible_tickers
    all_tickers = analytics_bundle["tickers"]
    idx_map = [all_tickers.index(t) for t in eligible_tickers]
    mu = np.array(analytics_bundle["mu"], dtype=float)[idx_map]
    sigma = np.array(analytics_bundle["sigma"], dtype=float)[np.ix_(idx_map, idx_map)]
    betas_arr = np.array([stock_metrics_map[t]["calculated_beta"] or 1.0 for t in eligible_tickers], dtype=float)
    sectors = [stock_metrics_map[t].get("sector", "Unknown") for t in eligible_tickers]
    latest_prices = {t: float(stock_metrics_map[t]["latest_price"]) for t in eligible_tickers}

    qubo_res = build_qubo_and_ising(
        eligible_tickers,
        mu,
        sigma,
        betas_arr,
        sectors,
        req.constraints,
        max_qubits_for_slack=settings.max_sim_qubits,
        include_market_index_qubit=req.include_market_index_qubit,
        benchmark_ticker=analytics_bundle["benchmark"]["ticker"],
    )

    counts: dict[str, int] = {}
    total_shots = 1
    run_status = "completed"
    qaoa_details: dict[str, Any] | None = None
    global_optimum_status = "UNKNOWN_HEURISTIC_OR_SAMPLED"
    sampling_disclaimer = (
        f"Binary space has 2^{n_elig} = {2 ** n_elig:,} possible subsets. "
        "Unless exhaustive enumeration is used, optimization explores a sample or heuristic trajectory and does not prove a global optimum."
    )

    if req.solver_type == SolverType.EXACT_ENUMERATION:
        if n_elig > settings.max_exact_enum_qubits:
            raise ValueError(
                f"Exact enumeration limited to <= {settings.max_exact_enum_qubits} eligible stocks "
                f"(got {n_elig}); use simulated_annealing or QAOA."
            )
        # Enumerate all 2^n stock bitstrings mapped into qubo_res qubit layout (little-endian Qiskit format)
        base_len = len(qubo_res.stock_qubit_indices) + (1 if qubo_res.market_index_qubit is not None else 0)
        for bits_tuple in itertools.product((0, 1), repeat=n_elig):
            vec = ["0"] * max(base_len, qubo_res.total_qubits)
            for s_i, q_idx in enumerate(qubo_res.stock_qubit_indices):
                vec[q_idx] = str(bits_tuple[s_i])
            qiskit_bs = "".join(vec)[::-1]
            counts[qiskit_bs] = 1
        total_shots = len(counts)
        global_optimum_status = "PROVEN_BY_EXHAUSTIVE_ENUMERATION"
        sampling_disclaimer = (
            f"Exhaustive classical enumeration evaluated all 2^{n_elig} = {2 ** n_elig:,} subsets. "
            "The top-ranked feasible candidate is the proven global optimum for the specified objective and constraints."
        )

    elif req.solver_type == SolverType.SIMULATED_ANNEALING:
        rng = np.random.default_rng(req.seed)
        visited_counts: dict[str, int] = {}
        stock_q_arr = np.array(qubo_res.stock_qubit_indices, dtype=int)
        # Build initial valid-cardinality state when exact_k is set
        k_init = req.constraints.exact_k or req.constraints.min_k or max(1, n_elig // 2)
        for _restart in range(req.sa_restarts):
            state = np.zeros(qubo_res.total_qubits, dtype=int)
            chosen = rng.choice(stock_q_arr, size=min(k_init, n_elig), replace=False)
            state[chosen] = 1
            energy = qubo_res.evaluate_qubo_energy(state)
            t_start, t_end = max(1.0, abs(qubo_res.penalty_card) * 0.5), 1e-3

            for step in range(req.sa_steps):
                frac = step / max(1, req.sa_steps - 1)
                temp = t_start * ((t_end / t_start) ** frac)
                cand = state.copy()
                # Mix single bit-flip and swap moves so cardinality subspaces mix rapidly
                if n_elig >= 2 and rng.random() < 0.65:
                    i, j = rng.choice(stock_q_arr, size=2, replace=False)
                    cand[i], cand[j] = cand[j], cand[i]
                else:
                    flip_idx = int(rng.integers(0, qubo_res.total_qubits))
                    cand[flip_idx] = 1 - cand[flip_idx]
                cand_energy = qubo_res.evaluate_qubo_energy(cand)
                delta = cand_energy - energy
                if delta <= 0 or rng.random() < math.exp(-delta / max(1e-9, temp)):
                    state = cand
                    energy = cand_energy
                if step % 15 == 0 or step == req.sa_steps - 1:
                    qiskit_bs = "".join(str(b) for b in state)[::-1]
                    visited_counts[qiskit_bs] = visited_counts.get(qiskit_bs, 0) + 1
        counts = visited_counts
        total_shots = sum(counts.values())
        global_optimum_status = "UNKNOWN_CLASSICAL_HEURISTIC"

    else:
        # QAOA_STATEVECTOR, QAOA_NOISY_SIM, or QAOA_IBM_RUNTIME
        is_ibm = req.solver_type == SolverType.QAOA_IBM_RUNTIME
        is_noisy = req.solver_type == SolverType.QAOA_NOISY_SIM
        if not is_ibm and qubo_res.total_qubits > settings.max_sim_qubits:
            raise ValueError(
                f"QAOA simulator requires {qubo_res.total_qubits} qubits ({n_elig} assets + {qubo_res.num_slack_bits} slack), "
                f"exceeding max_sim_qubits={settings.max_sim_qubits}."
            )

        qc, gammas, betas = build_qaoa_circuit(qubo_res, req.qaoa_depth_p)
        rng = np.random.default_rng(req.seed)
        p = req.qaoa_depth_p
        init_gammas = np.linspace(0.25, 0.75, p) + rng.normal(0.0, 0.03, size=p)
        init_betas = np.linspace(0.55, 0.20, p) + rng.normal(0.0, 0.03, size=p)

        has_custom_angles = bool(req.custom_qaoa_gamma and req.custom_qaoa_beta)
        if has_custom_angles:
            if len(req.custom_qaoa_gamma or []) != p or len(req.custom_qaoa_beta or []) != p:
                raise ValueError(f"custom_qaoa_gamma and custom_qaoa_beta must each have length depth_p={p}.")
            opt_gammas = np.array(req.custom_qaoa_gamma, dtype=float)
            opt_betas = np.array(req.custom_qaoa_beta, dtype=float)
            iteration_history: list[dict[str, Any]] = []
        elif is_ibm and req.ibm_execution_mode == IBMExecutionMode.SESSION_CLOSED_LOOP:
            opt_gammas = init_gammas
            opt_betas = init_betas
            iteration_history = []
        else:
            # Classical-simulator expectation optimization (also serves as warm-start for IBM hardware)
            if qubo_res.total_qubits > settings.max_sim_qubits:
                opt_gammas = init_gammas
                opt_betas = init_betas
                iteration_history = []
            else:
                theta0 = np.concatenate([init_gammas, init_betas])
                iteration_history = []

                def evaluate_params(theta: np.ndarray) -> float:
                    g_vals = theta[:p]
                    b_vals = theta[p:]
                    bind_map = {gammas[i]: float(g_vals[i]) for i in range(p)}
                    bind_map.update({betas[i]: float(b_vals[i]) for i in range(p)})
                    bound_qc = qc.assign_parameters(bind_map)
                    sv = Statevector.from_instruction(bound_qc)
                    exp_val = float(np.real(sv.expectation_value(qubo_res.hamiltonian)) + qubo_res.ising_offset)
                    if is_noisy and req.noise_rate > 0:
                        eff_noise = min(0.85, req.noise_rate * p)
                        exp_val = (1.0 - eff_noise) * exp_val + eff_noise * qubo_res.ising_offset
                    iteration_history.append(
                        {
                            "iteration": len(iteration_history) + 1,
                            "objective": round(exp_val, 6),
                            "qaoa_gamma_angles": [round(float(v), 6) for v in g_vals],
                            "qaoa_beta_angles": [round(float(v), 6) for v in b_vals],
                        }
                    )
                    return exp_val

                if req.optimizer == QAOAOptimizer.SPSA:
                    best_theta = _spsa_minimize(evaluate_params, theta0, req.max_iterations, req.seed)
                else:
                    opt_res = minimize(
                        evaluate_params,
                        theta0,
                        method=req.optimizer.value,
                        options={"maxiter": req.max_iterations},
                    )
                    best_theta = opt_res.x

                opt_gammas = best_theta[:p]
                opt_betas = best_theta[p:]

        ibm_meta: dict[str, Any] | None = None
        run_status = "completed"

        if is_ibm:
            ibm_res = execute_ibm_qaoa(
                qc=qc,
                gammas=gammas,
                betas=betas,
                qubo_res=qubo_res,
                init_gammas=opt_gammas,
                init_betas=opt_betas,
                shots=req.shots,
                backend_name=req.ibm_backend_name,
                execution_mode=req.ibm_execution_mode,
                wait_for_result=req.wait_for_ibm_result,
                optimizer=req.optimizer,
                max_iterations=req.max_iterations,
                seed=req.seed,
            )
            opt_gammas = ibm_res["optimal_gammas"]
            opt_betas = ibm_res["optimal_betas"]
            if ibm_res["iteration_history"]:
                iteration_history = ibm_res["iteration_history"]
            counts = ibm_res["counts"]
            backend_label = ibm_res["backend_name"]
            transpiled_depth = ibm_res["isa_depth"]
            transpiled_gates = ibm_res["isa_gate_counts"]
            ibm_meta = {
                "job_id": ibm_res["job_id"],
                "all_job_ids": ibm_res["all_job_ids"],
                "job_status": ibm_res["job_status"],
                "execution_mode": req.ibm_execution_mode.value,
                "usage_seconds": ibm_res["usage_seconds"],
            }
            if not req.wait_for_ibm_result and not counts:
                run_status = "queued"

        final_bind = {gammas[i]: float(opt_gammas[i]) for i in range(p)}
        final_bind.update({betas[i]: float(opt_betas[i]) for i in range(p)})
        final_qc = qc.assign_parameters(final_bind)

        if not is_ibm:
            meas_qc = final_qc.copy()
            meas_qc.measure_all()

            if is_noisy and req.noise_rate > 0:
                sv = Statevector.from_instruction(final_qc)
                ideal_probs = sv.probabilities()
                dim = len(ideal_probs)
                eff_noise = min(0.85, req.noise_rate * p)
                noisy_probs = (1.0 - eff_noise) * ideal_probs + eff_noise / dim
                noisy_probs = noisy_probs / np.sum(noisy_probs)
                sampled_indices = rng.choice(dim, size=req.shots, p=noisy_probs)
                for idx_val in sampled_indices:
                    bs = format(int(idx_val), f"0{qubo_res.total_qubits}b")
                    counts[bs] = counts.get(bs, 0) + 1
            else:
                sampler = StatevectorSampler(seed=req.seed)
                pub_res = sampler.run([meas_qc], shots=req.shots).result()[0]
                counts = {k: int(v) for k, v in pub_res.data.meas.get_counts().items()}

            backend_label = "qiskit_noisy_simulator" if is_noisy else "qiskit_statevector_sampler"
            transpiled_qc = transpile(final_qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1)
            transpiled_depth = transpiled_qc.depth()
            transpiled_gates = {str(k): int(v) for k, v in transpiled_qc.count_ops().items()}

        total_shots = req.shots
        try:
            from qiskit import qasm2

            qasm_str = qasm2.dumps(final_qc)
        except Exception:
            qasm_str = str(final_qc)

        qaoa_details = {
            "backend_name": backend_label,
            "shots": req.shots,
            "depth_p": p,
            "optimizer": req.optimizer.value if not has_custom_angles else "MANUAL_ANGLE_OVERRIDE",
            "max_iterations": req.max_iterations,
            "actual_evaluations": len(iteration_history),
            "noise_rate": req.noise_rate if is_noisy else 0.0,
            "optimal_qaoa_gamma_angles": [round(float(v), 6) for v in opt_gammas],
            "optimal_qaoa_beta_angles": [round(float(v), 6) for v in opt_betas],
            "iteration_history": iteration_history,
            "qubit_count": final_qc.num_qubits,
            "abstract_circuit_depth": final_qc.depth(),
            "abstract_gate_counts": {str(k): int(v) for k, v in final_qc.count_ops().items()},
            "transpiled_basis_gates": ["cx", "rz", "sx", "x"] if not is_ibm else list(transpiled_gates.keys()),
            "transpiled_depth": transpiled_depth,
            "transpiled_gate_counts": transpiled_gates,
            "circuit_diagram_text": str(final_qc.draw(output="text", fold=100)),
            "qasm_export": qasm_str,
            "ibm_runtime": ibm_meta,
            "naming_note": "QAOA beta angle is a quantum mixer rotation angle; Financial beta is a stock-vs-benchmark risk sensitivity.",
        }
        sampling_disclaimer = (
            f"Universe of {n_elig} eligible stocks defines 2^{n_elig} = {2 ** n_elig:,} binary portfolios. "
            f"QAOA collected {req.shots} measurement shots yielding {len(counts)} distinct sampled bitstrings; "
            "it returns a sample distribution and does NOT evaluate or enumerate every possible portfolio."
        )

    feasible_candidates, infeasible_candidates = _decode_and_score_candidates(
        counts=counts,
        total_shots=total_shots,
        eligible_tickers=eligible_tickers,
        num_asset_bits=n_elig,
        mu=mu,
        sigma=sigma,
        betas_arr=betas_arr,
        stock_metrics_map=stock_metrics_map,
        stock_returns_df=stock_returns_df,
        latest_prices=latest_prices,
        req=req,
        qubo_res=qubo_res,
    )

    # Top observed bitstrings histogram (sorted by measurement count for distribution inspection)
    raw_histogram = [
        {
            "bitstring_qiskit": bs,
            "bitstring_tickers": _extract_stock_bitstring(bs, qubo_res.stock_qubit_indices),
            "tickers": [
                eligible_tickers[i]
                for i, ch in enumerate(_extract_stock_bitstring(bs, qubo_res.stock_qubit_indices))
                if ch == "1"
            ],
            "count": int(cnt),
            "frequency": round(cnt / max(1, total_shots), 6),
        }
        for bs, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:20]
    ]

    best_observed = feasible_candidates[0] if feasible_candidates else None
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "run_id": run_id,
        "project_id": req.project_id,
        "status": run_status,
        "solver_type": req.solver_type.value,
        "created_at": created_at,
        "duration_ms": duration_ms,
        "seed": req.seed,
        "objective_direction": "LOWER_IS_BETTER",
        "global_optimum_status": global_optimum_status,
        "quantum_advantage_claimed": False,
        "sampling_disclaimer": sampling_disclaimer,
        "best_objective": best_observed["objective_score"] if best_observed else None,
        "best_observed_candidate": best_observed,
        "feasible_count": len(feasible_candidates),
        "total_candidates": len(counts),
        "feasible_candidates": feasible_candidates,
        "infeasible_candidates_sample": infeasible_candidates,
        "raw_bitstring_histogram": raw_histogram,
        "qubo_summary": qubo_res.to_summary_dict(),
        "qaoa_details": qaoa_details,
        "provenance": {
            "provider": market_bundle["provider"],
            "data_delay_status": market_bundle["data_delay_status"],
            "last_refresh_at": market_bundle["last_refresh_at"],
            "benchmark": market_bundle["benchmark"],
            "requested_period": market_bundle["requested_period"],
            "actual_start_date": market_bundle["actual_start_date"],
            "actual_end_date": market_bundle["actual_end_date"],
            "observation_count": market_bundle["observation_count"],
            "return_method": analytics_bundle["return_method"],
            "risk_free_rate": analytics_bundle["risk_free_rate"],
            "eligible_tickers": eligible_tickers,
            "excluded_tickers": market_bundle["excluded_tickers"],
            "ineligible_by_constraints": feasibility_check["ineligible_reasons"],
            "allocation_method": req.allocation_method.value,
            "constraints": req.constraints.model_dump(),
        },
    }


def finalize_ibm_run_from_counts(
    stored_run: dict[str, Any],
    req: OptimizationRequest,
    market_bundle: dict[str, Any],
    analytics_bundle: dict[str, Any],
    stock_returns_df: pd.DataFrame,
    counts: dict[str, int],
    usage_seconds: float | None = None,
) -> dict[str, Any]:
    """Decode and rank candidates for an asynchronous IBM Quantum Runtime job once DONE."""
    eligible_tickers: list[str] = stored_run["provenance"]["eligible_tickers"]
    n_elig = len(eligible_tickers)
    stock_metrics_map = {m["ticker"]: m for m in analytics_bundle["stock_metrics"]}
    all_tickers = analytics_bundle["tickers"]
    idx_map = [all_tickers.index(t) for t in eligible_tickers]
    mu = np.array(analytics_bundle["mu"], dtype=float)[idx_map]
    sigma = np.array(analytics_bundle["sigma"], dtype=float)[np.ix_(idx_map, idx_map)]
    betas_arr = np.array([stock_metrics_map[t]["calculated_beta"] or 1.0 for t in eligible_tickers], dtype=float)
    sectors = [stock_metrics_map[t].get("sector", "Unknown") for t in eligible_tickers]
    latest_prices = {t: float(stock_metrics_map[t]["latest_price"]) for t in eligible_tickers}

    qubo_res = build_qubo_and_ising(
        eligible_tickers,
        mu,
        sigma,
        betas_arr,
        sectors,
        req.constraints,
        max_qubits_for_slack=settings.max_sim_qubits,
        include_market_index_qubit=req.include_market_index_qubit,
        benchmark_ticker=analytics_bundle["benchmark"]["ticker"],
    )
    total_shots = sum(counts.values()) or req.shots
    feasible_candidates, infeasible_candidates = _decode_and_score_candidates(
        counts=counts,
        total_shots=total_shots,
        eligible_tickers=eligible_tickers,
        num_asset_bits=n_elig,
        mu=mu,
        sigma=sigma,
        betas_arr=betas_arr,
        stock_metrics_map=stock_metrics_map,
        stock_returns_df=stock_returns_df,
        latest_prices=latest_prices,
        req=req,
        qubo_res=qubo_res,
    )
    raw_histogram = [
        {
            "bitstring_qiskit": bs,
            "bitstring_tickers": _extract_stock_bitstring(bs, qubo_res.stock_qubit_indices),
            "tickers": [
                eligible_tickers[i]
                for i, ch in enumerate(_extract_stock_bitstring(bs, qubo_res.stock_qubit_indices))
                if ch == "1"
            ],
            "count": int(cnt),
            "frequency": round(cnt / max(1, total_shots), 6),
        }
        for bs, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:20]
    ]
    best_observed = feasible_candidates[0] if feasible_candidates else None
    updated = {**stored_run}
    updated["status"] = "completed"
    updated["best_objective"] = best_observed["objective_score"] if best_observed else None
    updated["best_observed_candidate"] = best_observed
    updated["feasible_count"] = len(feasible_candidates)
    updated["total_candidates"] = len(counts)
    updated["feasible_candidates"] = feasible_candidates
    updated["infeasible_candidates_sample"] = infeasible_candidates
    updated["raw_bitstring_histogram"] = raw_histogram
    if updated.get("qaoa_details") and updated["qaoa_details"].get("ibm_runtime"):
        updated["qaoa_details"]["ibm_runtime"]["job_status"] = "DONE"
        if usage_seconds is not None:
            updated["qaoa_details"]["ibm_runtime"]["usage_seconds"] = usage_seconds
    return updated


def run_qaoa_beta_sweep(
    req: BetaSweepRequest,
    analytics_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Sweep changing QAOA beta rotation angles across [beta_min, beta_max] locally or on IBM hardware."""
    stock_metrics = analytics_bundle["stock_metrics"]
    stock_metrics_map = {m["ticker"]: m for m in stock_metrics}
    feasibility = validate_constraints_feasibility(req.constraints, stock_metrics)
    if not feasibility["is_feasible"]:
        raise ValueError("Infeasible constraints: " + " | ".join(feasibility["errors"]))

    eligible_tickers: list[str] = feasibility["eligible_tickers"]
    n_elig = len(eligible_tickers)
    all_tickers = analytics_bundle["tickers"]
    idx_map = [all_tickers.index(t) for t in eligible_tickers]
    mu = np.array(analytics_bundle["mu"], dtype=float)[idx_map]
    sigma = np.array(analytics_bundle["sigma"], dtype=float)[np.ix_(idx_map, idx_map)]
    betas_arr = np.array([stock_metrics_map[t]["calculated_beta"] or 1.0 for t in eligible_tickers], dtype=float)
    sectors = [stock_metrics_map[t].get("sector", "Unknown") for t in eligible_tickers]

    qubo_res = build_qubo_and_ising(
        eligible_tickers,
        mu,
        sigma,
        betas_arr,
        sectors,
        req.constraints,
        max_qubits_for_slack=settings.max_sim_qubits,
        include_market_index_qubit=req.include_market_index_qubit,
        benchmark_ticker=analytics_bundle["benchmark"]["ticker"],
    )
    qc, gammas, betas = build_qaoa_circuit(qubo_res, req.qaoa_depth_p)
    beta_grid = np.linspace(req.beta_min, req.beta_max, req.num_points)
    p = req.qaoa_depth_p
    risk_lambda = req.constraints.risk_aversion_lambda

    backend_name = "qiskit_statevector_sampler"
    ibm_job_id = None

    if req.use_ibm_runtime:
        ibm_out = submit_ibm_beta_sweep(
            qc=qc,
            gammas=gammas,
            betas=betas,
            beta_grid=beta_grid,
            gamma_value=req.gamma_value,
            shots=req.shots,
            backend_name=req.ibm_backend_name,
        )
        counts_list = ibm_out["counts_per_point"]
        backend_name = ibm_out["backend_name"]
        ibm_job_id = ibm_out["job_id"]
    else:
        if qubo_res.total_qubits > settings.max_sim_qubits:
            raise ValueError(f"Beta sweep simulator exceeds max_sim_qubits={settings.max_sim_qubits}.")
        sampler = StatevectorSampler(seed=req.seed)
        meas_qc = qc.copy()
        meas_qc.measure_all()
        pubs = []
        for b_val in beta_grid:
            bind_map = {gammas[i]: float(req.gamma_value) for i in range(p)}
            bind_map.update({betas[i]: float(b_val) for i in range(p)})
            pubs.append(meas_qc.assign_parameters(bind_map))
        results = sampler.run(pubs, shots=req.shots).result()
        counts_list = [{k: int(v) for k, v in r.data.meas.get_counts().items()} for r in results]

    sweep_points: list[dict[str, Any]] = []
    for b_val, counts in zip(beta_grid, counts_list):
        total = max(1, sum(counts.values()))
        qubo_energy = 0.0
        feasible_shots = 0
        best_obj = None
        best_tickers: list[str] = []

        for bs, cnt in counts.items():
            bits_full = [int(ch) for ch in bs.replace(" ", "")[::-1][: qubo_res.total_qubits]]
            asset_bits = [bits_full[q] for q in qubo_res.stock_qubit_indices]
            qubo_energy += cnt * qubo_res.evaluate_qubo_energy(np.array(bits_full))
            ok, _ = evaluate_candidate_feasibility(asset_bits, eligible_tickers, stock_metrics_map, req.constraints)
            if ok:
                feasible_shots += cnt
                obj = qubo_res.evaluate_financial_objective(np.array(asset_bits), mu, sigma, risk_lambda)
                if best_obj is None or obj < best_obj:
                    best_obj = obj
                    best_tickers = [eligible_tickers[i] for i, b in enumerate(asset_bits) if b == 1]

        sweep_points.append(
            {
                "qaoa_beta_angle": round(float(b_val), 5),
                "qaoa_gamma_angle": round(float(req.gamma_value), 5),
                "mean_qubo_energy": round(qubo_energy / total, 6),
                "feasible_fraction": round(feasible_shots / total, 4),
                "best_feasible_objective": round(best_obj, 6) if best_obj is not None else None,
                "best_feasible_tickers": best_tickers,
            }
        )

    return {
        "backend_name": backend_name,
        "ibm_job_id": ibm_job_id,
        "shots_per_point": req.shots,
        "depth_p": p,
        "gamma_value": req.gamma_value,
        "naming_note": "Sweep varies QAOA beta angle (quantum mixer rotation), distinct from Financial beta.",
        "points": sweep_points,
    }

"""Interactive Circuit Lab: select/import a Qiskit circuit, encode Financial Beta,
run on simulator or IBM Quantum Runtime, and decode basis probabilities,
stock-level estimates, and ranked candidate portfolios.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from app.allocation import compute_weights, discretize_shares
from app.analytics import evaluate_portfolio_metrics
from app.config import settings
from app.ibm_runtime import _extract_counts_from_pub, get_ibm_service
from app.qubo import build_qubo_and_ising
from app.schemas import (
    BetaEncodingMode,
    CircuitLabRequest,
    CircuitTemplate,
    PortfolioConstraints,
)
from app.solvers import build_qaoa_circuit


def compute_ry_theta_from_beta(
    financial_beta: float,
    mode: BetaEncodingMode,
    target_beta: float,
    scale: float,
    base_theta: float,
) -> tuple[float, float]:
    """Map a stock's Financial Beta to an RY rotation angle theta (radians) and implied prior prob."""
    if mode == BetaEncodingMode.DIRECT_BETA_ANGLE:
        theta = float(np.clip(base_theta + scale * (financial_beta - 1.0), 0.05, math.pi - 0.05))
        implied_p = float(math.sin(theta / 2.0) ** 2)
        return theta, implied_p

    # TARGET_BETA_TILT or QAOA_COST_MIXER: tilt marginal selection probability toward target_beta
    raw_p = 0.5 + scale * (target_beta - financial_beta)
    clipped_p = float(np.clip(raw_p, 0.05, 0.95))
    theta = float(2.0 * math.asin(math.sqrt(clipped_p)))
    return theta, clipped_p


def _parse_custom_qasm(qasm_text: str) -> QuantumCircuit:
    text = (qasm_text or "").strip()
    if not text:
        raise ValueError("Custom OpenQASM circuit text cannot be empty.")
    try:
        from qiskit import qasm3

        if "OPENQASM 3" in text:
            qc = qasm3.loads(text)
        else:
            from qiskit import qasm2

            qc = qasm2.loads(text)
    except Exception:
        try:
            from qiskit import qasm2

            qc = qasm2.loads(text)
        except Exception as exc:
            raise ValueError(f"Failed to parse OpenQASM 2/3 circuit: {exc}") from exc

    # Strip existing measurements so we can cleanly add beta layers or re-measure
    clean_qc = QuantumCircuit(qc.num_qubits, name="Custom_QASM_Circuit")
    for inst in qc.data:
        if inst.operation.name == "measure":
            continue
        q_indices = [qc.find_bit(q).index for q in inst.qubits]
        clean_qc.append(inst.operation, q_indices)
    return clean_qc


def _extract_gate_columns(qc: QuantumCircuit) -> list[dict[str, Any]]:
    """Produce a structured gate list for Composer-style interactive rendering."""
    gates: list[dict[str, Any]] = []
    for idx, inst in enumerate(qc.data):
        op = inst.operation
        if op.name in ("barrier", "measure"):
            continue
        qubits = [qc.find_bit(q).index for q in inst.qubits]
        params = [round(float(p), 4) for p in op.params] if op.params else []
        gates.append(
            {
                "index": idx,
                "name": op.name.upper(),
                "qubits": qubits,
                "params": params,
            }
        )
    return gates


def run_circuit_lab(
    req: CircuitLabRequest,
    market_bundle: dict[str, Any],
    analytics_bundle: dict[str, Any],
    stock_returns_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build a beta-encoded quantum circuit, execute it, and decode stock values & predictions."""
    tickers: list[str] = analytics_bundle["tickers"]
    n = len(tickers)
    if n < 2:
        raise ValueError("Select at least 2 stocks in the universe to run Circuit Lab.")
    if req.backend_target != "ibm_runtime" and n > settings.max_sim_qubits:
        raise ValueError(f"Universe size ({n}) exceeds max_sim_qubits={settings.max_sim_qubits}.")

    stock_metrics_map = {m["ticker"]: m for m in analytics_bundle["stock_metrics"]}
    mu = np.array(analytics_bundle["mu"], dtype=float)
    sigma = np.array(analytics_bundle["sigma"], dtype=float)
    corr = np.array(analytics_bundle["correlation_matrix"], dtype=float)
    betas_arr = np.array([stock_metrics_map[t]["calculated_beta"] or 1.0 for t in tickers], dtype=float)
    sectors = [stock_metrics_map[t].get("sector", "Unknown") for t in tickers]
    latest_prices = {t: float(stock_metrics_map[t]["latest_price"]) for t in tickers}

    # Compute per-stock Financial Beta -> RY(theta) encoding
    qubit_encodings: list[dict[str, Any]] = []
    thetas: list[float] = []
    for i, t in enumerate(tickers):
        b_val = float(betas_arr[i])
        auto_theta, implied_p = compute_ry_theta_from_beta(
            b_val,
            req.beta_encoding_mode,
            req.target_financial_beta,
            req.beta_scale,
            req.base_theta,
        )
        override = req.custom_thetas.get(t)
        theta_used = float(override) if override is not None else auto_theta
        if override is not None:
            implied_p = float(math.sin(theta_used / 2.0) ** 2)
        thetas.append(theta_used)
        qubit_encodings.append(
            {
                "qubit": i,
                "ticker": t,
                "financial_beta": round(b_val, 4),
                "theta_rad": round(theta_used, 4),
                "is_overridden": override is not None,
                "implied_single_qubit_prob": round(implied_p, 4),
            }
        )

    encoding_formula = (
        f"Mode={req.beta_encoding_mode.value}: target Financial Beta={req.target_financial_beta:.2f}, "
        f"scale={req.beta_scale:.2f}, base_theta={req.base_theta:.2f}."
    )

    # Build the selected Circuit
    if req.circuit_template == CircuitTemplate.RY_CNOT_COMPOSER:
        qc = QuantumCircuit(n, name="O-UVC_Composer_RY_CNOT")
        # Layer 1: Financial Beta RY rotations (mirroring IBM Composer RY + CNOT structure)
        for i in range(n):
            qc.ry(thetas[i], i)
        # Entangling CNOT topology: hub from qubit 1 (or 0) across neighbors like Composer screenshot
        if n >= 3:
            qc.cx(1, 0)
            for i in range(1, n - 1):
                qc.cx(i, i + 1)
        elif n == 2:
            qc.cx(0, 1)
        # Layer 2: Tuned RY rotations incorporating beta + QAOA beta mixer tilt
        for i in range(n):
            second_theta = float(np.clip(thetas[i] * 0.8 + req.qaoa_beta_angle * 0.35, 0.05, math.pi - 0.05))
            qc.ry(second_theta, i)

    elif req.circuit_template == CircuitTemplate.BETA_RISK_COUPLED:
        qc = QuantumCircuit(n, name="O-UVC_Beta_Risk_Coupled")
        for i in range(n):
            qc.ry(thetas[i], i)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(corr[i, j]) > 0.05:
                    qc.rzz(float(corr[i, j] * req.qaoa_gamma), i, j)
        for i in range(n):
            qc.rx(2.0 * req.qaoa_beta_angle, i)

    elif req.circuit_template == CircuitTemplate.QAOA_PORTFOLIO:
        k_val = req.exact_k if req.exact_k is not None else max(1, min(n - 1, n // 2))
        constraints = PortfolioConstraints(
            exact_k=k_val,
            max_portfolio_beta=req.target_financial_beta,
            risk_aversion_lambda=req.risk_aversion_lambda,
        )
        qubo_res = build_qubo_and_ising(tickers, mu, sigma, betas_arr, sectors, constraints, max_qubits_for_slack=settings.max_sim_qubits)
        p_qc, gammas, betas_vec = build_qaoa_circuit(qubo_res, depth_p=1)
        qc = p_qc.assign_parameters({gammas[0]: float(req.qaoa_gamma), betas_vec[0]: float(req.qaoa_beta_angle)})

    else:
        # CUSTOM_QASM (imported OpenQASM 2 or OpenQASM 3 from IBM Quantum Composer)
        parsed_qc = _parse_custom_qasm(req.custom_qasm or "")
        if parsed_qc.num_qubits < n:
            raise ValueError(
                f"Imported QASM circuit has {parsed_qc.num_qubits} qubits, fewer than the {n} selected stocks "
                f"({', '.join(tickers)}). Reduce universe or expand QASM qubits."
            )
        qc = QuantumCircuit(parsed_qc.num_qubits, name="O-UVC_Custom_QASM_With_Beta")
        if req.inject_beta_layer_on_custom:
            for i in range(n):
                qc.ry(thetas[i], i)
            qc.barrier()
        qc.compose(parsed_qc, inplace=True)

    # Compute exact statevector phases (for Q-sphere / amplitude view when N <= 10)
    statevector_states: list[dict[str, Any]] = []
    if qc.num_qubits <= 10 and req.backend_target != "ibm_runtime":
        sv = Statevector.from_instruction(qc)
        probs = sv.probabilities()
        amps = sv.data
        top_indices = np.argsort(probs)[::-1][:16]
        for idx_val in top_indices:
            p_val = float(probs[idx_val])
            if p_val < 1e-5 and len(statevector_states) >= 8:
                continue
            qiskit_bs = format(int(idx_val), f"0{qc.num_qubits}b")
            asset_bs = qiskit_bs[::-1][:n]
            amp = complex(amps[idx_val])
            phase_rad = math.atan2(amp.imag, amp.real)
            statevector_states.append(
                {
                    "basis_state_qiskit": qiskit_bs,
                    "bitstring_tickers": asset_bs,
                    "selected_tickers": [tickers[i] for i, ch in enumerate(asset_bs) if ch == "1"],
                    "probability": round(p_val, 5),
                    "amplitude_mag": round(abs(amp), 5),
                    "phase_rad": round(phase_rad, 4),
                    "phase_deg": round(math.degrees(phase_rad), 1),
                }
            )

    # Execute measurement sampling
    meas_qc = qc.copy()
    meas_qc.measure_all()
    counts: dict[str, int] = {}
    ibm_job_id = None

    if req.backend_target == "ibm_runtime":
        from qiskit_ibm_runtime import SamplerV2

        service = get_ibm_service()
        backend = service.backend(req.ibm_backend_name) if req.ibm_backend_name else service.least_busy(operational=True, min_num_qubits=qc.num_qubits)
        isa_qc = transpile(meas_qc, backend=backend, optimization_level=1) if hasattr(backend, "target") else generate_preset_pass_manager(optimization_level=1, backend=backend).run(meas_qc)
        sampler = SamplerV2(mode=backend)
        job = sampler.run([isa_qc], shots=req.shots)
        ibm_job_id = job.job_id()
        pub_res = job.result()[0]
        counts = _extract_counts_from_pub(pub_res)
        backend_label = backend.name
    elif req.backend_target == "local_noisy":
        rng = np.random.default_rng(req.seed)
        sv = Statevector.from_instruction(qc)
        ideal_probs = sv.probabilities()
        dim = len(ideal_probs)
        eff_noise = min(0.85, req.noise_rate)
        noisy_probs = (1.0 - eff_noise) * ideal_probs + eff_noise / dim
        noisy_probs = noisy_probs / np.sum(noisy_probs)
        sampled_indices = rng.choice(dim, size=req.shots, p=noisy_probs)
        for idx_val in sampled_indices:
            bs = format(int(idx_val), f"0{qc.num_qubits}b")
            counts[bs] = counts.get(bs, 0) + 1
        backend_label = "qiskit_noisy_simulator"
    else:
        sampler = StatevectorSampler(seed=req.seed)
        pub_res = sampler.run([meas_qc], shots=req.shots).result()[0]
        counts = {k: int(v) for k, v in pub_res.data.meas.get_counts().items()}
        backend_label = "qiskit_statevector_sampler"

    # Build Basis State Probabilities (matching Composer bottom-left chart)
    basis_probabilities: list[dict[str, Any]] = []
    dedup_asset_counts: dict[str, int] = {}
    for raw_bs, cnt in counts.items():
        clean = raw_bs.replace(" ", "")
        asset_bs = clean[::-1][:n]
        dedup_asset_counts[asset_bs] = dedup_asset_counts.get(asset_bs, 0) + int(cnt)

    # Include all 2^n states for small n <= 5 so chart shows full computational basis like 000..111
    if n <= 5:
        all_states = [format(i, f"0{n}b") for i in range(2 ** n)]
    else:
        all_states = [bs for bs, _ in sorted(dedup_asset_counts.items(), key=lambda kv: kv[1], reverse=True)[:32]]

    for asset_bs in all_states:
        cnt = dedup_asset_counts.get(asset_bs, 0)
        sel = [tickers[i] for i, ch in enumerate(asset_bs) if ch == "1"]
        basis_probabilities.append(
            {
                "basis_state": asset_bs,
                "selected_tickers": sel,
                "count": cnt,
                "probability": round(cnt / max(1, req.shots), 6),
            }
        )

    # Compute Marginal Stock Inclusion Probabilities & 1-Week Historical Estimate Bands
    stock_predictions: list[dict[str, Any]] = []
    total_shots = max(1, req.shots)
    td = settings.trading_days_per_year
    for i, t in enumerate(tickers):
        marg_cnt = sum(cnt for bs, cnt in dedup_asset_counts.items() if bs[i] == "1")
        marg_prob = marg_cnt / total_shots
        m = stock_metrics_map[t]
        p0 = float(m["latest_price"])
        ann_ret = float(m["annualized_return"])
        ann_vol = float(m["annualized_volatility"])
        mu_5d = ann_ret * (5.0 / td)
        sigma_5d = ann_vol * math.sqrt(5.0 / td)
        est_5d_mid = p0 * math.exp(mu_5d)
        est_5d_low = p0 * math.exp(mu_5d - sigma_5d)
        est_5d_high = p0 * math.exp(mu_5d + sigma_5d)
        stock_predictions.append(
            {
                "qubit": i,
                "ticker": t,
                "company": m["company"],
                "sector": m["sector"],
                "latest_price": round(p0, 2),
                "financial_beta": m["calculated_beta"],
                "ry_theta_rad": round(thetas[i], 4),
                "quantum_selection_prob": round(marg_prob, 4),
                "est_5d_mid_price": round(est_5d_mid, 2),
                "est_5d_band_low": round(est_5d_low, 2),
                "est_5d_band_high": round(est_5d_high, 2),
                "annualized_return": m["annualized_return"],
                "annualized_volatility": m["annualized_volatility"],
                "sharpe_ratio": m["sharpe_ratio"],
            }
        )

    # Decode & rank sampled candidate portfolios strictly by objective score
    rf = req.market_request.risk_free_rate
    candidates: list[dict[str, Any]] = []
    for asset_bs, cnt in dedup_asset_counts.items():
        bits = [int(ch) for ch in asset_bs]
        sel_idx = [i for i, b in enumerate(bits) if b == 1]
        if not sel_idx:
            continue
        if req.exact_k is not None and len(sel_idx) != req.exact_k:
            continue
        x = np.array(bits, dtype=float)
        obj_score = float(req.risk_aversion_lambda * (x @ sigma @ x) - (mu @ x))
        w = compute_weights(sel_idx, mu, sigma, req.allocation_method, risk_aversion_lambda=req.risk_aversion_lambda)
        fin = evaluate_portfolio_metrics(w, mu, sigma, betas_arr, rf, stock_returns_df[tickers])
        share_plan = discretize_shares(tickers, w, latest_prices, req.capital_usd)
        candidates.append(
            {
                "bitstring": asset_bs,
                "selected_tickers": [tickers[i] for i in sel_idx],
                "measurement_count": cnt,
                "measurement_frequency": round(cnt / total_shots, 6),
                "objective_score": round(obj_score, 6),
                "weights": {tickers[i]: round(float(w[i]), 4) for i in sel_idx},
                "share_allocation": share_plan,
                **fin,
            }
        )
    candidates.sort(key=lambda c: (c["objective_score"], -c["measurement_count"]))
    for rank_i, c in enumerate(candidates, start=1):
        c["rank"] = rank_i

    # OpenQASM 2 & OpenQASM 3 exports
    try:
        from qiskit import qasm2

        qasm2_str = qasm2.dumps(qc)
    except Exception:
        qasm2_str = ""
    try:
        from qiskit import qasm3

        qasm3_str = qasm3.dumps(qc)
    except Exception:
        qasm3_str = ""

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "circuit_template": req.circuit_template.value,
        "beta_encoding_mode": req.beta_encoding_mode.value,
        "encoding_formula": encoding_formula,
        "backend_name": backend_label,
        "ibm_job_id": ibm_job_id,
        "shots": req.shots,
        "qubit_count": qc.num_qubits,
        "circuit_depth": qc.depth(),
        "gate_counts": {str(k): int(v) for k, v in qc.count_ops().items()},
        "qubit_encodings": qubit_encodings,
        "gates": _extract_gate_columns(qc),
        "circuit_diagram_text": str(qc.draw(output="text", fold=100)),
        "qasm2_export": qasm2_str,
        "qasm3_export": qasm3_str,
        "basis_probabilities": basis_probabilities,
        "statevector_states": statevector_states,
        "stock_predictions": stock_predictions,
        "ranked_portfolios": candidates[:20],
        "disclaimer": (
            "Informational Research Only: Quantum circuit measurement probabilities and 1-week historical "
            "volatility price bands are statistical research estimates, NOT financial advice or guaranteed future prices."
        ),
        "provenance": {
            "provider": market_bundle["provider"],
            "data_delay_status": market_bundle["data_delay_status"],
            "benchmark": market_bundle["benchmark"],
            "actual_start_date": market_bundle["actual_start_date"],
            "actual_end_date": market_bundle["actual_end_date"],
            "observation_count": market_bundle["observation_count"],
        },
    }

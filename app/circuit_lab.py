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
    if mode == BetaEncodingMode.ONE_MINUS_BETA:
        p = float(np.clip(1.0 - financial_beta, 0.0, 1.0))
        theta = float(2.0 * math.asin(math.sqrt(p)))
        return theta, p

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
    all_tickers: list[str] = analytics_bundle["tickers"]
    stock_metrics_map = {m["ticker"]: m for m in analytics_bundle["stock_metrics"]}
    excluded_by_beta: list[dict[str, Any]] = []

    if req.require_stock_beta_0_to_1:
        kept_indices: list[int] = []
        for idx_t, t in enumerate(all_tickers):
            b_val = stock_metrics_map[t].get("calculated_beta")
            if b_val is not None and 0.0 <= float(b_val) <= 1.0:
                kept_indices.append(idx_t)
            else:
                excluded_by_beta.append(
                    {
                        "ticker": t,
                        "financial_beta": b_val,
                        "reason": f"Financial Beta ({b_val if b_val is not None else 'undefined'}) is not between 0 and 1; excluded from circuit.",
                    }
                )
        tickers = [all_tickers[i] for i in kept_indices]
    else:
        kept_indices = list(range(len(all_tickers)))
        tickers = list(all_tickers)

    n = len(tickers)
    if n < 2:
        excl_msg = (
            f" Excluded by Beta [0, 1] constraint: {', '.join(e['ticker'] for e in excluded_by_beta)}."
            if excluded_by_beta
            else ""
        )
        raise ValueError(f"Need at least 2 eligible stocks for the circuit (got {n}).{excl_msg}")
    if req.backend_target != "ibm_runtime" and n > settings.max_sim_qubits:
        raise ValueError(f"Universe size ({n}) exceeds max_sim_qubits={settings.max_sim_qubits}.")

    mu = np.array(analytics_bundle["mu"], dtype=float)[kept_indices]
    sigma = np.array(analytics_bundle["sigma"], dtype=float)[np.ix_(kept_indices, kept_indices)]
    corr = np.array(analytics_bundle["correlation_matrix"], dtype=float)[np.ix_(kept_indices, kept_indices)]
    betas_arr = np.array([stock_metrics_map[t]["calculated_beta"] or 1.0 for t in tickers], dtype=float)
    sectors = [stock_metrics_map[t].get("sector", "Unknown") for t in tickers]
    latest_prices = {t: float(stock_metrics_map[t]["latest_price"]) for t in tickers}

    is_even_plus_index = req.circuit_template == CircuitTemplate.EVEN_STOCKS_MARKET_INDEX
    if is_even_plus_index:
        if n % 2 != 0:
            raise ValueError(
                f"Even-Stocks + Market-Index Circuit requires an EVEN number of stocks (2, 4, 6, ...); "
                f"currently {n} stock(s) selected ({', '.join(tickers)})."
            )
        if req.backend_target != "ibm_runtime" and (n + 1) > settings.max_sim_qubits:
            raise ValueError(f"Total qubits ({n} stocks + 1 index = {n + 1}) exceeds max_sim_qubits={settings.max_sim_qubits}.")

    # Compute per-stock Financial Beta -> RY(theta) encoding
    thetas: list[float] = []
    stock_implied_probs: list[float] = []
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
        stock_implied_probs.append(implied_p)

    # Determine qubit mapping (either N stock qubits, or N even stocks + 1 middle Market Index qubit)
    bench_ticker = market_bundle["benchmark"]
    bench_series: pd.Series = market_bundle["benchmark_series"]
    bench_info = analytics_bundle["benchmark"]
    mid_index_qubit: int | None = None
    qubit_encodings: list[dict[str, Any]] = []

    if is_even_plus_index:
        total_circuit_qubits = n + 1
        mid_index_qubit = n // 2
        bench_sharpe_tilt = float(bench_info["annualized_return"]) / max(0.05, float(bench_info["annualized_volatility"]))
        p_mkt = float(np.clip(0.5 + 0.25 * bench_sharpe_tilt, 0.25, 0.75))
        auto_theta_mkt = float(2.0 * math.asin(math.sqrt(p_mkt)))
        override_mkt = req.custom_thetas.get(bench_ticker)
        theta_market = float(override_mkt) if override_mkt is not None else auto_theta_mkt
        p_mkt_used = float(math.sin(theta_market / 2.0) ** 2) if override_mkt is not None else p_mkt

        stock_qubit_map: list[tuple[int, int, str]] = []
        qubit_labels: list[str] = []
        for q in range(total_circuit_qubits):
            if q == mid_index_qubit:
                qubit_labels.append(f"{bench_ticker} (Index)")
                qubit_encodings.append(
                    {
                        "qubit": q,
                        "ticker": bench_ticker,
                        "role": "market_index",
                        "financial_beta": 1.0,
                        "theta_rad": round(theta_market, 4),
                        "is_overridden": override_mkt is not None,
                        "implied_single_qubit_prob": round(p_mkt_used, 4),
                    }
                )
            else:
                s_idx = q if q < mid_index_qubit else q - 1
                t = tickers[s_idx]
                stock_qubit_map.append((q, s_idx, t))
                qubit_labels.append(t)
                qubit_encodings.append(
                    {
                        "qubit": q,
                        "ticker": t,
                        "role": "stock",
                        "financial_beta": round(float(betas_arr[s_idx]), 4),
                        "theta_rad": round(thetas[s_idx], 4),
                        "is_overridden": t in req.custom_thetas,
                        "implied_single_qubit_prob": round(stock_implied_probs[s_idx], 4),
                    }
                )
        encoding_formula = (
            f"Even-Stocks + 1 Market Index Hub ({n} even stocks + {bench_ticker} at middle qubit q[{mid_index_qubit}] / "
            f"position (N/2)+1 = {mid_index_qubit + 1} of {total_circuit_qubits}): "
            f"Mode={req.beta_encoding_mode.value}, target Financial Beta={req.target_financial_beta:.2f}, scale={req.beta_scale:.2f}."
        )
    else:
        total_circuit_qubits = n
        stock_qubit_map = [(i, i, tickers[i]) for i in range(n)]
        qubit_labels = list(tickers)
        for i, t in enumerate(tickers):
            qubit_encodings.append(
                {
                    "qubit": i,
                    "ticker": t,
                    "role": "stock",
                    "financial_beta": round(float(betas_arr[i]), 4),
                    "theta_rad": round(thetas[i], 4),
                    "is_overridden": t in req.custom_thetas,
                    "implied_single_qubit_prob": round(stock_implied_probs[i], 4),
                }
            )
        encoding_formula = (
            f"Mode={req.beta_encoding_mode.value}: target Financial Beta={req.target_financial_beta:.2f}, "
            f"scale={req.beta_scale:.2f}, base_theta={req.base_theta:.2f}."
        )

    # Build the selected Circuit
    if req.circuit_template == CircuitTemplate.EVEN_STOCKS_MARKET_INDEX:
        assert mid_index_qubit is not None
        qc = QuantumCircuit(total_circuit_qubits, name="O-UVC_EvenStocks_MarketIndex")
        # Middle qubit = Market Index (RY on left of blue); every stock qubit connects via CNOT with RY on right
        qc.ry(theta_market, mid_index_qubit)
        for q, s_idx, _t in stock_qubit_map:
            qc.cx(mid_index_qubit, q)
            qc.ry(thetas[s_idx], q)

    elif req.circuit_template == CircuitTemplate.RY_CNOT_COMPOSER:
        qc = QuantumCircuit(n, name="O-UVC_Composer_RY_CNOT")
        # Only the middle qubit receives RY to the left of the blue CNOT gates;
        # all other qubits receive their Financial-Beta RY rotation to the right of their CNOT.
        mid = n // 2
        qc.ry(thetas[mid], mid)
        for i in range(mid - 1, -1, -1):
            qc.cx(i + 1, i)
            qc.ry(thetas[i], i)
        for i in range(mid + 1, n):
            qc.cx(i - 1, i)
            qc.ry(thetas[i], i)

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
            full_bs = qiskit_bs[::-1][: qc.num_qubits]
            amp = complex(amps[idx_val])
            phase_rad = math.atan2(amp.imag, amp.real)
            statevector_states.append(
                {
                    "basis_state_qiskit": qiskit_bs,
                    "bitstring_tickers": full_bs,
                    "selected_tickers": [t for q, _, t in stock_qubit_map if q < len(full_bs) and full_bs[q] == "1"],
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
    n_display_bits = total_circuit_qubits if is_even_plus_index else n
    dedup_full_counts: dict[str, int] = {}
    dedup_stock_counts: dict[str, int] = {}
    for raw_bs, cnt in counts.items():
        clean = raw_bs.replace(" ", "")
        rev = clean[::-1]
        full_bs = rev[:n_display_bits]
        stock_bs = "".join(rev[q] for q, _, _ in stock_qubit_map)
        dedup_full_counts[full_bs] = dedup_full_counts.get(full_bs, 0) + int(cnt)
        dedup_stock_counts[stock_bs] = dedup_stock_counts.get(stock_bs, 0) + int(cnt)

    # Include all 2^n_display_bits states for small circuits <= 5 qubits so chart shows full basis (000..111 or 00000..11111)
    if n_display_bits <= 5:
        all_states = [format(i, f"0{n_display_bits}b") for i in range(2 ** n_display_bits)]
    else:
        all_states = [bs for bs, _ in sorted(dedup_full_counts.items(), key=lambda kv: kv[1], reverse=True)[:32]]

    for full_bs in all_states:
        cnt = dedup_full_counts.get(full_bs, 0)
        sel = [t for q, _, t in stock_qubit_map if full_bs[q] == "1"]
        if mid_index_qubit is not None and full_bs[mid_index_qubit] == "1":
            sel_with_idx = [*sel, f"{bench_ticker}=1"]
        else:
            sel_with_idx = sel
        basis_probabilities.append(
            {
                "basis_state": full_bs,
                "selected_tickers": sel_with_idx,
                "count": cnt,
                "probability": round(cnt / max(1, req.shots), 6),
            }
        )

    # Compute Marginal Stock + Market Index Inclusion Probabilities & 1-Week Historical Estimate Bands
    stock_predictions: list[dict[str, Any]] = []
    total_shots = max(1, req.shots)
    td = settings.trading_days_per_year

    for q_idx in range(n_display_bits):
        marg_cnt = sum(cnt for bs, cnt in dedup_full_counts.items() if bs[q_idx] == "1")
        marg_prob = marg_cnt / total_shots

        if mid_index_qubit is not None and q_idx == mid_index_qubit:
            p0 = float(bench_series.iloc[-1])
            ann_ret = float(bench_info["annualized_return"])
            ann_vol = float(bench_info["annualized_volatility"])
            mu_5d = ann_ret * (5.0 / td)
            sigma_5d = ann_vol * math.sqrt(5.0 / td)
            stock_predictions.append(
                {
                    "qubit": q_idx,
                    "ticker": f"{bench_ticker} (Index)",
                    "role": "market_index",
                    "company": f"Market Benchmark ({bench_ticker})",
                    "sector": "Market Index",
                    "latest_price": round(p0, 2),
                    "financial_beta": 1.0,
                    "ry_theta_rad": round(theta_market, 4),
                    "prior_prob_p": round(p_mkt_used, 4),
                    "quantum_selection_prob": round(marg_prob, 4),
                    "est_5d_mid_price": round(p0 * math.exp(mu_5d), 2),
                    "est_5d_band_low": round(p0 * math.exp(mu_5d - sigma_5d), 2),
                    "est_5d_band_high": round(p0 * math.exp(mu_5d + sigma_5d), 2),
                    "annualized_return": bench_info["annualized_return"],
                    "annualized_volatility": bench_info["annualized_volatility"],
                    "sharpe_ratio": bench_info["sharpe_ratio"],
                }
            )
            continue

        s_idx = q_idx if (mid_index_qubit is None or q_idx < mid_index_qubit) else q_idx - 1
        t = tickers[s_idx]
        m = stock_metrics_map[t]
        p0 = float(m["latest_price"])
        ann_ret = float(m["annualized_return"])
        ann_vol = float(m["annualized_volatility"])
        mu_5d = ann_ret * (5.0 / td)
        sigma_5d = ann_vol * math.sqrt(5.0 / td)
        stock_predictions.append(
            {
                "qubit": q_idx,
                "ticker": t,
                "role": "stock",
                "company": m["company"],
                "sector": m["sector"],
                "latest_price": round(p0, 2),
                "financial_beta": m["calculated_beta"],
                "ry_theta_rad": round(thetas[s_idx], 4),
                "prior_prob_p": round(stock_implied_probs[s_idx], 4),
                "quantum_selection_prob": round(marg_prob, 4),
                "est_5d_mid_price": round(p0 * math.exp(mu_5d), 2),
                "est_5d_band_low": round(p0 * math.exp(mu_5d - sigma_5d), 2),
                "est_5d_band_high": round(p0 * math.exp(mu_5d + sigma_5d), 2),
                "annualized_return": m["annualized_return"],
                "annualized_volatility": m["annualized_volatility"],
                "sharpe_ratio": m["sharpe_ratio"],
            }
        )

    # Decode & rank sampled candidate portfolios strictly by objective score (using stock bits only)
    rf = req.market_request.risk_free_rate
    candidates: list[dict[str, Any]] = []
    for asset_bs, cnt in dedup_stock_counts.items():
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
        "qubit_labels": qubit_labels,
        "market_index_qubit": mid_index_qubit,
        "market_index_position_1based": (mid_index_qubit + 1) if mid_index_qubit is not None else None,
        "circuit_depth": qc.depth(),
        "gate_counts": {str(k): int(v) for k, v in qc.count_ops().items()},
        "qubit_encodings": qubit_encodings,
        "excluded_by_beta_constraint": excluded_by_beta,
        "require_stock_beta_0_to_1": req.require_stock_beta_0_to_1,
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

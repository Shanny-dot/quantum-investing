"""IBM Quantum Runtime (qiskit-ibm-runtime) integration for O-UVC (SRS Sec 7.1, 7.3).

Supports:
- Server-side credentialed QiskitRuntimeService connection (never exposed to frontend)
- Backend discovery (operational QPUs and cloud simulators with pending job queue depth)
- Parameterized ISA transpilation once, with dynamic (gamma, beta) binding via SamplerV2 PUBs
- Warm-start single-job execution (Open & Paid plans) and Session closed-loop optimization
- Asynchronous IBM job status polling and QPU usage reporting
- Multi-PUB QAOA beta-angle sweep in a single IBM job
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from scipy.optimize import minimize

from app.config import runtime_secrets
from app.qubo import QuboBuildResult
from app.schemas import IBMExecutionMode, QAOAOptimizer


def _import_ibm_runtime():
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
    except ImportError as exc:
        raise ValueError(
            "qiskit-ibm-runtime is not installed in this environment. "
            "Install it with `.venv/bin/pip install qiskit-ibm-runtime`."
        ) from exc
    return QiskitRuntimeService, SamplerV2, Session


def get_ibm_service():
    """Instantiate QiskitRuntimeService using server-only credentials."""
    token = runtime_secrets.get("ibm_quantum_token")
    if not token:
        raise ValueError(
            "IBM Quantum token is not configured on the server. "
            "Set IBM_QUANTUM_TOKEN or configure it in Server Credentials."
        )
    QiskitRuntimeService, _, _ = _import_ibm_runtime()
    channel = str(runtime_secrets.get("ibm_quantum_channel") or "ibm_quantum_platform")
    instance = runtime_secrets.get("ibm_quantum_instance")
    kwargs: dict[str, Any] = {"channel": channel, "token": str(token)}
    if instance:
        kwargs["instance"] = str(instance)
    return QiskitRuntimeService(**kwargs)


def list_ibm_backends(min_qubits: int = 1) -> list[dict[str, Any]]:
    """List operational IBM Quantum backends and queue depths."""
    service = get_ibm_service()
    backends = service.backends(operational=True, min_num_qubits=min_qubits)
    out: list[dict[str, Any]] = []
    for b in backends:
        status = b.status()
        out.append(
            {
                "name": b.name,
                "num_qubits": int(b.num_qubits),
                "simulator": bool(getattr(b, "simulator", False)),
                "pending_jobs": int(getattr(status, "pending_jobs", 0)),
                "status_msg": str(getattr(status, "status_msg", "active")),
            }
        )
    out.sort(key=lambda item: (item["simulator"], item["pending_jobs"], item["name"]))
    return out


def _extract_counts_from_pub(pub_result: Any) -> dict[str, int]:
    """Extract bitstring counts across SamplerV2 classical register names."""
    data = pub_result.data
    if hasattr(data, "meas"):
        return {k: int(v) for k, v in data.meas.get_counts().items()}
    # Fallback to first available BitArray field
    for field in dir(data):
        if not field.startswith("_"):
            attr = getattr(data, field)
            if hasattr(attr, "get_counts"):
                return {k: int(v) for k, v in attr.get_counts().items()}
    raise ValueError("Unable to extract bitstring counts from IBM SamplerV2 result.")


def _ordered_param_values(isa_qc: QuantumCircuit, gammas: ParameterVector, betas: ParameterVector, g_vals: np.ndarray, b_vals: np.ndarray) -> list[float]:
    """Map parameter values in exact isa_qc.parameters order (safe against transpiler reordering)."""
    val_map: dict[Any, float] = {}
    for i, p in enumerate(gammas):
        val_map[p] = float(g_vals[i])
    for i, p in enumerate(betas):
        val_map[p] = float(b_vals[i])
    return [val_map[param] for param in isa_qc.parameters]


def _expectation_from_counts(counts: dict[str, int], total_shots: int, qubo_res: QuboBuildResult) -> float:
    energy_sum = 0.0
    for bs, cnt in counts.items():
        clean = bs.replace(" ", "")[::-1]
        bits = np.array([int(ch) for ch in clean[: qubo_res.total_qubits]], dtype=float)
        energy_sum += cnt * qubo_res.evaluate_qubo_energy(bits)
    return energy_sum / max(1, total_shots)


def execute_ibm_qaoa(
    qc: QuantumCircuit,
    gammas: ParameterVector,
    betas: ParameterVector,
    qubo_res: QuboBuildResult,
    init_gammas: np.ndarray,
    init_betas: np.ndarray,
    shots: int,
    backend_name: str | None,
    execution_mode: IBMExecutionMode,
    wait_for_result: bool,
    optimizer: QAOAOptimizer,
    max_iterations: int,
    seed: int,
) -> dict[str, Any]:
    """Transpile parameterized QAOA circuit and run on IBM Quantum Runtime."""
    _, SamplerV2, Session = _import_ibm_runtime()
    service = get_ibm_service()
    if backend_name:
        backend = service.backend(backend_name)
    else:
        backend = service.least_busy(operational=True, min_num_qubits=qubo_res.total_qubits)

    meas_qc = qc.copy()
    meas_qc.measure_all()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_qc = pm.run(meas_qc)

    iteration_history: list[dict[str, Any]] = []
    p = len(gammas)
    opt_gammas = init_gammas.copy()
    opt_betas = init_betas.copy()
    job_ids: list[str] = []
    usage_seconds = 0.0

    if execution_mode == IBMExecutionMode.SESSION_CLOSED_LOOP:
        with Session(backend=backend) as session:
            sampler = SamplerV2(mode=session)

            def eval_hw(theta: np.ndarray) -> float:
                g_vals = theta[:p]
                b_vals = theta[p:]
                pv = _ordered_param_values(isa_qc, gammas, betas, g_vals, b_vals)
                job = sampler.run([(isa_qc, pv)], shots=shots)
                job_ids.append(job.job_id())
                res = job.result()[0]
                counts = _extract_counts_from_pub(res)
                energy = _expectation_from_counts(counts, shots, qubo_res)
                iteration_history.append(
                    {
                        "iteration": len(iteration_history) + 1,
                        "objective": round(float(energy), 6),
                        "qaoa_gamma_angles": [round(float(v), 6) for v in g_vals],
                        "qaoa_beta_angles": [round(float(v), 6) for v in b_vals],
                    }
                )
                return energy

            theta0 = np.concatenate([init_gammas, init_betas])
            opt_res = minimize(
                eval_hw,
                theta0,
                method="COBYLA" if optimizer == QAOAOptimizer.SPSA else optimizer.value,
                options={"maxiter": min(max_iterations, 25)},
            )
            opt_gammas = opt_res.x[:p]
            opt_betas = opt_res.x[p:]
            final_pv = _ordered_param_values(isa_qc, gammas, betas, opt_gammas, opt_betas)
            final_job = sampler.run([(isa_qc, final_pv)], shots=shots)
            job_ids.append(final_job.job_id())
            final_res = final_job.result()[0]
            counts = _extract_counts_from_pub(final_res)
            status_str = "DONE"
            try:
                usage_seconds = float(final_job.usage() or 0.0)
            except Exception:
                usage_seconds = 0.0
    else:
        # Warm-start single job mode (compatible with IBM Open & Paid plans)
        sampler = SamplerV2(mode=backend)
        final_pv = _ordered_param_values(isa_qc, gammas, betas, opt_gammas, opt_betas)
        job = sampler.run([(isa_qc, final_pv)], shots=shots)
        job_ids.append(job.job_id())
        if wait_for_result:
            res = job.result()[0]
            counts = _extract_counts_from_pub(res)
            status_str = "DONE"
            try:
                usage_seconds = float(job.usage() or 0.0)
            except Exception:
                usage_seconds = 0.0
        else:
            counts = {}
            status_str = str(job.status())

    return {
        "backend_name": backend.name,
        "job_id": job_ids[-1],
        "all_job_ids": job_ids,
        "job_status": status_str,
        "usage_seconds": usage_seconds,
        "counts": counts,
        "optimal_gammas": opt_gammas,
        "optimal_betas": opt_betas,
        "iteration_history": iteration_history,
        "isa_depth": isa_qc.depth(),
        "isa_gate_counts": {str(k): int(v) for k, v in isa_qc.count_ops().items()},
        "isa_qubit_count": isa_qc.num_qubits,
    }


def fetch_ibm_job_status(job_id: str) -> dict[str, Any]:
    """Poll an existing IBM Quantum Runtime job by job_id."""
    service = get_ibm_service()
    job = service.job(job_id)
    raw_status = str(job.status())
    is_done = "DONE" in raw_status.upper()
    counts: dict[str, int] | None = None
    usage_sec = None
    error_msg = None

    if is_done:
        res = job.result()[0]
        counts = _extract_counts_from_pub(res)
        try:
            usage_sec = float(job.usage() or 0.0)
        except Exception:
            usage_sec = None
    elif "ERROR" in raw_status.upper() or "FAIL" in raw_status.upper():
        try:
            error_msg = str(job.error_message())
        except Exception:
            error_msg = "IBM job failed."

    return {
        "job_id": job_id,
        "status": raw_status,
        "is_done": is_done,
        "counts": counts,
        "usage_seconds": usage_sec,
        "error_message": error_msg,
    }


def submit_ibm_beta_sweep(
    qc: QuantumCircuit,
    gammas: ParameterVector,
    betas: ParameterVector,
    beta_grid: np.ndarray,
    gamma_value: float,
    shots: int,
    backend_name: str | None,
) -> dict[str, Any]:
    """Sweep changing QAOA beta angles across a single batched IBM SamplerV2 job."""
    _, SamplerV2, _ = _import_ibm_runtime()
    service = get_ibm_service()
    backend = service.backend(backend_name) if backend_name else service.least_busy(operational=True, min_num_qubits=qc.num_qubits)

    meas_qc = qc.copy()
    meas_qc.measure_all()
    isa_qc = generate_preset_pass_manager(optimization_level=1, backend=backend).run(meas_qc)

    p = len(gammas)
    g_arr = np.full(p, gamma_value, dtype=float)
    pubs = [
        (isa_qc, _ordered_param_values(isa_qc, gammas, betas, g_arr, np.full(p, float(b_val), dtype=float)))
        for b_val in beta_grid
    ]
    sampler = SamplerV2(mode=backend)
    job = sampler.run(pubs, shots=shots)
    results = job.result()
    return {
        "backend_name": backend.name,
        "job_id": job.job_id(),
        "counts_per_point": [_extract_counts_from_pub(pub_res) for pub_res in results],
    }

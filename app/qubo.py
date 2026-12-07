"""QUBO & Ising Hamiltonian formulation for O-UVC portfolio selection (SRS Sec 6 & 7.2).

Converts the financial objective:
    minimize  lambda * x^T Sigma x - mu^T x
plus cardinality, mandatory/exclusion, and sector concentration penalties into an
explicit upper-triangular QUBO matrix Q and constant c0, and maps x_i = (1 - Z_i)/2
to a Qiskit SparsePauliOp Ising Hamiltonian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from app.schemas import PortfolioConstraints


@dataclass
class QuboBuildResult:
    tickers: list[str]
    num_asset_bits: int
    num_slack_bits: int
    total_qubits: int
    q_matrix: np.ndarray
    constant_offset: float
    ising_offset: float
    ising_linear: np.ndarray
    ising_couplings: np.ndarray
    hamiltonian: SparsePauliOp
    penalty_card: float
    penalty_sector: float
    penalty_beta: float
    formulation_notes: list[str]

    def evaluate_qubo_energy(self, full_bits: np.ndarray) -> float:
        b = np.asarray(full_bits, dtype=float)
        return float(b @ self.q_matrix @ b + self.constant_offset)

    def evaluate_financial_objective(self, asset_bits: np.ndarray, mu: np.ndarray, sigma: np.ndarray, risk_lambda: float) -> float:
        x = np.asarray(asset_bits, dtype=float)
        # Normalize selection vector by k when k > 0 or keep raw binary quadratic objective per SRS 6.1
        return float(risk_lambda * (x @ sigma @ x) - (mu @ x))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "tickers": self.tickers,
            "num_asset_qubits": self.num_asset_bits,
            "num_slack_qubits": self.num_slack_bits,
            "total_qubits": self.total_qubits,
            "constant_offset": round(self.constant_offset, 6),
            "ising_offset": round(self.ising_offset, 6),
            "penalties": {
                "cardinality": round(self.penalty_card, 6),
                "sector_cap": round(self.penalty_sector, 6),
                "beta_soft": round(self.penalty_beta, 6),
            },
            "pauli_term_count": len(self.hamiltonian),
            "q_matrix": np.round(self.q_matrix, 6).tolist(),
            "formulation_notes": self.formulation_notes,
        }


def _add_linear_eq_penalty(
    Q: np.ndarray,
    constant: float,
    coeffs: dict[int, float],
    rhs: float,
    weight: float,
) -> float:
    """Add weight * (sum_i c_i x_i - rhs)^2 into QUBO matrix Q and return updated constant."""
    indices = sorted(coeffs.keys())
    for i in indices:
        c_i = coeffs[i]
        Q[i, i] += weight * (c_i ** 2 - 2.0 * rhs * c_i)
    for pos_a in range(len(indices)):
        i = indices[pos_a]
        for pos_b in range(pos_a + 1, len(indices)):
            j = indices[pos_b]
            Q[i, j] += weight * 2.0 * coeffs[i] * coeffs[j]
    return constant + weight * (rhs ** 2)


def _slack_weights_for_range(max_slack: int) -> list[int]:
    """Bounded binary expansion whose sum spans [0, max_slack] without overflow."""
    if max_slack <= 0:
        return []
    weights: list[int] = []
    remaining = max_slack
    p = 1
    while remaining > 0:
        take = min(p, remaining)
        weights.append(take)
        remaining -= take
        p *= 2
    return weights


def build_qubo_and_ising(
    tickers: list[str],
    mu: np.ndarray,
    sigma: np.ndarray,
    betas: np.ndarray,
    sectors: list[str],
    constraints: PortfolioConstraints,
    max_qubits_for_slack: int = 16,
) -> QuboBuildResult:
    """Construct explicit QUBO matrix and Qiskit Ising SparsePauliOp for the portfolio problem."""
    n = len(tickers)
    risk_lambda = constraints.risk_aversion_lambda
    notes: list[str] = [
        f"Financial objective: minimize {risk_lambda:.3f} * x^T Sigma x - mu^T x (lower is better).",
        "Binary bit-to-ticker mapping: bit i corresponds to tickers[i]; Qiskit bitstrings are reversed from little-endian qubit order.",
    ]

    # Estimate objective range for calibrated penalty magnitudes
    obj_scale = float(np.sum(np.abs(mu)) + risk_lambda * np.sum(np.abs(sigma)))
    base_penalty = max(1.0, obj_scale * 2.5)
    penalty_card = base_penalty
    penalty_sector = base_penalty * 0.75
    penalty_beta = base_penalty * 0.50

    # Determine slack bits if range cardinality [min_k, max_k] is requested and fits qubit budget
    slack_specs: list[tuple[dict[int, float], float, float, str]] = []
    slack_bit_count = 0

    if constraints.exact_k is None and constraints.min_k is not None and constraints.max_k is not None:
        slack_range = constraints.max_k - constraints.min_k
        w_list = _slack_weights_for_range(slack_range)
        if n + len(w_list) <= max_qubits_for_slack:
            coeffs = {i: 1.0 for i in range(n)}
            for w in w_list:
                coeffs[n + slack_bit_count] = float(w)
                slack_bit_count += 1
            slack_specs.append((coeffs, float(constraints.max_k), penalty_card, "range_cardinality"))
            notes.append(
                f"Range cardinality {constraints.min_k} <= sum(x) <= {constraints.max_k} encoded using {len(w_list)} binary slack qubit(s)."
            )
        else:
            mid_k = 0.5 * (constraints.min_k + constraints.max_k)
            notes.append(
                f"Range cardinality [{constraints.min_k}, {constraints.max_k}] would exceed {max_qubits_for_slack} qubits with slack bits; "
                f"using midpoint soft cardinality target K~{mid_k:.1f} + exact hard-constraint post-filtering."
            )

    total_qubits = n + slack_bit_count
    Q = np.zeros((total_qubits, total_qubits), dtype=float)
    const = 0.0

    # 1. Mean-variance selection objective: lambda * x^T Sigma x - mu^T x
    for i in range(n):
        Q[i, i] += risk_lambda * float(sigma[i, i]) - float(mu[i])
        for j in range(i + 1, n):
            Q[i, j] += 2.0 * risk_lambda * float(sigma[i, j])

    # 2. Cardinality penalty
    if constraints.exact_k is not None:
        coeffs = {i: 1.0 for i in range(n)}
        const = _add_linear_eq_penalty(Q, const, coeffs, float(constraints.exact_k), penalty_card)
        notes.append(f"Exact cardinality sum(x) = {constraints.exact_k} encoded with penalty A_card = {penalty_card:.3f}.")
    elif slack_specs:
        for coeffs, rhs, wt, _ in slack_specs:
            const = _add_linear_eq_penalty(Q, const, coeffs, rhs, wt)
    else:
        assert constraints.min_k is not None and constraints.max_k is not None
        mid_k = 0.5 * (constraints.min_k + constraints.max_k)
        coeffs = {i: 1.0 for i in range(n)}
        const = _add_linear_eq_penalty(Q, const, coeffs, mid_k, penalty_card * 0.5)

    # 3. Mandatory / Excluded linear penalties
    mand_set = {t.strip().upper() for t in constraints.mandatory_tickers}
    excl_set = {t.strip().upper() for t in constraints.excluded_tickers}
    for i, t in enumerate(tickers):
        if t in mand_set:
            # penalty * (1 - x_i) = penalty - penalty * x_i
            const += penalty_card
            Q[i, i] -= penalty_card
        if t in excl_set:
            Q[i, i] += penalty_card

    # 4. Sector caps (exact slack bits if within qubit budget, else soft quadratic cap above threshold)
    sector_groups: dict[str, list[int]] = {}
    for i, sec in enumerate(sectors):
        sector_groups.setdefault(sec, []).append(i)

    for sec, idxs in sector_groups.items():
        cap = constraints.sector_caps.get(sec, constraints.max_per_sector)
        if cap is not None and len(idxs) > cap:
            # Penalize pairwise co-selection within over-represented sector when cap == 1,
            # or use slack qubits if budget allows; otherwise soft excess penalty toward cap
            if cap == 1:
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        Q[idxs[a], idxs[b]] += 2.0 * penalty_sector
                notes.append(f"Sector '{sec}' cap <= 1 encoded exactly via pairwise exclusion penalty (0 slack qubits).")
            else:
                # Soft penalty centering around min(cap, len(idxs)) on excess pairs
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        Q[idxs[a], idxs[b]] += penalty_sector / max(1, cap)
                notes.append(f"Sector '{sec}' cap <= {cap} encoded via quadratic co-selection pressure + hard post-filter.")

    # 5. Soft Financial Beta guidance if max_portfolio_beta is specified
    if constraints.max_portfolio_beta is not None:
        k_ref = float(constraints.exact_k or constraints.max_k or max(1, n // 2))
        excess = np.maximum(0.0, betas - constraints.max_portfolio_beta)
        for i in range(n):
            if excess[i] > 0:
                Q[i, i] += penalty_beta * (excess[i] / max(1.0, k_ref))
        notes.append(
            f"Max portfolio Financial Beta <= {constraints.max_portfolio_beta:.2f} applied as soft QUBO tilt + exact candidate filter."
        )

    # Convert upper-triangular QUBO to Ising: x_i = (1 - Z_i) / 2
    # E(x) = const + sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j
    ising_offset = const
    h = np.zeros(total_qubits, dtype=float)
    J = np.zeros((total_qubits, total_qubits), dtype=float)

    for i in range(total_qubits):
        ising_offset += 0.5 * Q[i, i]
        h[i] += -0.5 * Q[i, i]

    for i in range(total_qubits):
        for j in range(i + 1, total_qubits):
            q_ij = Q[i, j]
            if abs(q_ij) < 1e-12:
                continue
            ising_offset += 0.25 * q_ij
            h[i] += -0.25 * q_ij
            h[j] += -0.25 * q_ij
            J[i, j] += 0.25 * q_ij

    # Build Qiskit SparsePauliOp (Qiskit Pauli string convention: index 0 is rightmost char)
    pauli_terms: list[tuple[str, float]] = []
    for i in range(total_qubits):
        if abs(h[i]) > 1e-12:
            chars = ["I"] * total_qubits
            chars[total_qubits - 1 - i] = "Z"
            pauli_terms.append(("".join(chars), float(h[i])))
    for i in range(total_qubits):
        for j in range(i + 1, total_qubits):
            if abs(J[i, j]) > 1e-12:
                chars = ["I"] * total_qubits
                chars[total_qubits - 1 - i] = "Z"
                chars[total_qubits - 1 - j] = "Z"
                pauli_terms.append(("".join(chars), float(J[i, j])))

    if not pauli_terms:
        pauli_terms.append(("I" * total_qubits, 0.0))

    hamiltonian = SparsePauliOp.from_list(pauli_terms).simplify()

    return QuboBuildResult(
        tickers=tickers,
        num_asset_bits=n,
        num_slack_bits=slack_bit_count,
        total_qubits=total_qubits,
        q_matrix=Q,
        constant_offset=const,
        ising_offset=ising_offset,
        ising_linear=h,
        ising_couplings=J,
        hamiltonian=hamiltonian,
        penalty_card=penalty_card,
        penalty_sector=penalty_sector,
        penalty_beta=penalty_beta,
        formulation_notes=notes,
    )

"""CSV and PDF report exporters for O-UVC (SRS Sec 12)."""

from __future__ import annotations

import csv
import io
from typing import Any

from fpdf import FPDF, XPos, YPos


def export_candidates_csv(run_result: dict[str, Any]) -> str:
    """Export ranked feasible candidates to CSV with separate frequency, objective, and financial columns."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "rank",
            "bitstring",
            "selected_tickers",
            "selected_count",
            "objective_score_lower_is_better",
            "measurement_count",
            "measurement_frequency",
            "expected_return",
            "volatility",
            "sharpe_ratio",
            "financial_beta",
            "max_drawdown",
            "weights_json",
        ]
    )
    for c in run_result.get("feasible_candidates", []):
        writer.writerow(
            [
                c.get("rank"),
                c.get("bitstring"),
                ";".join(c.get("selected_tickers", [])),
                c.get("selected_count"),
                c.get("objective_score"),
                c.get("measurement_count"),
                c.get("measurement_frequency"),
                c.get("expected_return"),
                c.get("volatility"),
                c.get("sharpe_ratio"),
                c.get("financial_beta"),
                c.get("max_drawdown"),
                str(c.get("weights", {})),
            ]
        )
    return buf.getvalue()


def export_stocks_csv(analytics_bundle: dict[str, Any]) -> str:
    """Export validated stock universe metrics to CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "ticker",
            "company",
            "sector",
            "exchange",
            "currency",
            "latest_price",
            "cumulative_return",
            "annualized_return",
            "annualized_volatility",
            "downside_deviation",
            "sharpe_ratio",
            "max_drawdown",
            "ouvc_calculated_beta",
            "provider_beta",
            "avg_daily_dollar_vol_m",
            "market_cap_usd_b",
        ]
    )
    for m in analytics_bundle.get("stock_metrics", []):
        writer.writerow(
            [
                m.get("ticker"),
                m.get("company"),
                m.get("sector"),
                m.get("exchange"),
                m.get("currency"),
                m.get("latest_price"),
                m.get("cumulative_return"),
                m.get("annualized_return"),
                m.get("annualized_volatility"),
                m.get("downside_deviation"),
                m.get("sharpe_ratio"),
                m.get("max_drawdown"),
                m.get("calculated_beta"),
                m.get("provider_beta"),
                m.get("avg_daily_dollar_vol_m"),
                m.get("market_cap_usd_b"),
            ]
        )
    return buf.getvalue()


def _safe_ascii(text: Any) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _mc(pdf: FPDF, text: Any, h: float = 5, fill: bool = False) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, h, _safe_ascii(text), fill=fill, new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _heading(pdf: FPDF, text: str, size: int = 12, h: float = 7) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", size)
    pdf.cell(pdf.epw, h, _safe_ascii(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def export_run_pdf(run_result: dict[str, Any]) -> bytes:
    """Generate a reproducible PDF report summarizing settings, provenance, QAOA details, and rankings."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    _heading(pdf, "O-UVC Portfolio Optimization Report", size=16, h=10)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(80, 90, 105)
    _mc(
        pdf,
        f"Run ID: {run_result['run_id']}  |  Solver: {run_result['solver_type']}  |  "
        f"Created: {run_result['created_at']}  |  Runtime: {run_result['duration_ms']} ms",
    )
    pdf.ln(3)

    # Disclaimer banner
    pdf.set_fill_color(240, 245, 250)
    pdf.set_text_color(20, 30, 50)
    pdf.set_font("Helvetica", "B", 9)
    _mc(
        pdf,
        "Informational Research & Decision-Support Only: This report does not constitute financial advice, "
        "place live trades, or claim investment returns. "
        f"Global Optimum Status: {run_result['global_optimum_status']}. "
        f"Quantum Advantage Claimed: {run_result['quantum_advantage_claimed']}.",
        fill=True,
    )
    pdf.ln(4)

    # Provenance & Data Window
    prov = run_result.get("provenance", {})
    _heading(pdf, "1. Data Provenance & Model Configuration")
    pdf.set_font("Helvetica", "", 9)
    prov_lines = [
        f"Provider: {prov.get('provider')} ({prov.get('data_delay_status')}) | Last Refresh: {prov.get('last_refresh_at')}",
        f"Benchmark: {prov.get('benchmark')} | Requested Window: {prov.get('requested_period')} | Actual Dates: {prov.get('actual_start_date')} to {prov.get('actual_end_date')} ({prov.get('observation_count')} sessions)",
        f"Return Method: {prov.get('return_method')} | Risk-Free Rate: {prov.get('risk_free_rate')} | Allocation Method: {prov.get('allocation_method')}",
        f"Eligible Tickers ({len(prov.get('eligible_tickers', []))}): {', '.join(prov.get('eligible_tickers', []))}",
        f"Constraints: {prov.get('constraints')}",
    ]
    for line in prov_lines:
        _mc(pdf, line)
    pdf.ln(3)

    # Sampling & QUBO summary
    qubo = run_result.get("qubo_summary", {})
    _heading(pdf, "2. QUBO / Ising Formulation & Sampling Semantics")
    pdf.set_font("Helvetica", "", 9)
    _mc(
        pdf,
        f"Qubits: {qubo.get('total_qubits')} ({qubo.get('num_asset_qubits')} asset + {qubo.get('num_slack_qubits')} slack) | "
        f"Ising Pauli Terms: {qubo.get('pauli_term_count')} | Penalties: {qubo.get('penalties')}",
    )
    _mc(pdf, run_result.get("sampling_disclaimer", ""))
    pdf.ln(3)

    # QAOA Details
    qaoa = run_result.get("qaoa_details")
    if qaoa:
        _heading(pdf, "3. QAOA Circuit & Angle Trace")
        pdf.set_font("Helvetica", "", 9)
        _mc(
            pdf,
            f"Backend: {qaoa.get('backend_name')} | Depth p: {qaoa.get('depth_p')} | Shots: {qaoa.get('shots')} | "
            f"Optimizer: {qaoa.get('optimizer')} ({qaoa.get('actual_evaluations')} evals)\n"
            f"Optimal QAOA gamma angles: {qaoa.get('optimal_qaoa_gamma_angles')}\n"
            f"Optimal QAOA beta angles (algorithm mixer): {qaoa.get('optimal_qaoa_beta_angles')}\n"
            f"Transpiled Depth: {qaoa.get('transpiled_depth')} | Transpiled Gates: {qaoa.get('transpiled_gate_counts')}",
        )
        pdf.ln(3)

    # Ranked Candidates Table
    _heading(pdf, "4. Ranked Feasible Candidate Portfolios (Sorted by Objective Score)")
    pdf.set_font("Helvetica", "B", 8)
    col_widths = [10, 22, 52, 22, 18, 18, 18, 16, 14]
    headers = ["Rank", "Bitstring", "Tickers", "Objective", "Freq", "ExpRet", "Vol", "Sharpe", "Beta"]
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 6, h, border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8)
    for c in run_result.get("feasible_candidates", [])[:15]:
        row_vals = [
            str(c.get("rank")),
            str(c.get("bitstring"))[:12],
            ",".join(c.get("selected_tickers", []))[:26],
            f"{c.get('objective_score', 0):.4f}",
            f"{c.get('measurement_frequency', 0):.3f}",
            f"{c.get('expected_return', 0):.2%}",
            f"{c.get('volatility', 0):.2%}",
            f"{c.get('sharpe_ratio'):.2f}" if c.get("sharpe_ratio") is not None else "N/A",
            f"{c.get('financial_beta', 0):.2f}",
        ]
        for w, val in zip(col_widths, row_vals):
            pdf.cell(w, 5, _safe_ascii(val), border=1)
        pdf.ln()

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")

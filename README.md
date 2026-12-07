---
title: O-UVC Portfolio Optimization
emoji: 📈
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# O-UVC — Hybrid Quantum–Classical Portfolio Optimization Platform

An end-to-end research and decision-support platform implementing the **O-UVC Software Requirements Specification (v1.0)**:
- **Stock Universe & Provenance:** Search/validate tickers, CSV import, duplicate/delisted/renamed/coverage warnings, project persistence.
- **Market Data & Financial Analytics:** All 8 required historical windows (`1w`, `1m`, `3m`, `6m`, `1y`, `2y`, `5y`, `custom`), benchmark-aligned calendars, O-UVC calculated Financial Beta ($\text{Cov}(R_i, R_m) / \text{Var}(R_m)$), volatility, downside deviation, Sharpe ratio, max drawdown, liquidity, and correlation matrix.
- **QUBO/Ising & Hybrid Solvers:** Explicit QUBO-to-Ising mapping (`SparsePauliOp`), Qiskit parameterized QAOA circuit generation (`gamma` and `beta` angle traces, `StatevectorSampler`, noisy simulator, IBM Quantum Runtime QPU support, circuit diagram, OpenQASM export), exact exhaustive enumeration ($2^N$), and seeded Simulated Annealing baselines.
- **Honest Ranking & Allocation:** Bitstrings decoded with explicit Qiskit little-endian reversal, ranked by objective score (never measurement frequency), separated from Stage 2 capital weights (`equal_weight`, `inverse_volatility`, `markowitz_mvo`) and integer share allocation.
- **Backtesting & Exports:** Walk-forward historical backtesting without look-ahead bias, transaction cost + slippage modeling, CSV exports, and PDF audit reports.

## Quick Start (Local)

```bash
cd /Users/shantanufadnavis/.gemini/antigravity/scratch/o-uvc
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
.venv/bin/python -m pytest -v
```

## Live Deployment on Hugging Face Spaces (100% Free Docker SDK)

This repository is pre-configured for **Hugging Face Spaces** (`sdk: docker`, `app_port: 7860`, iframe-safe signed cookie login + HTTP Basic Auth):

1. Create a new **Space** at https://huggingface.co/new-space → choose **Docker** SDK (**Blank** template) and **CPU Basic (Free, 16 GB RAM)**.
2. In the Space's **Settings -> Variables and secrets**:
   - Add **Secret** `OUVC_ACCESS_PASSWORD` (recommended so only you can access your deployed app).
   - Add **Variable** `OUVC_ALLOW_UI_CREDENTIALS` = `false` (locks API keys to server-side Space secrets).
   - Optionally add **Secrets** for `IBM_QUANTUM_TOKEN`, `IBM_QUANTUM_INSTANCE`, `POLYGON_API_KEY`, `TIINGO_API_KEY`.
3. Push this repository to the Space's Git URL (`https://huggingface.co/spaces/<HF_USER>/<SPACE_NAME>`).
4. Once the Space builds, enter your `OUVC_ACCESS_PASSWORD` in the O-UVC login screen to unlock the dashboard.

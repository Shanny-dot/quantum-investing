# O-UVC — Hybrid Quantum–Classical Portfolio Optimization Platform

An end-to-end research and decision-support platform implementing the **O-UVC Software Requirements Specification (v1.0)**:
- **Stock Universe & Provenance:** Search/validate tickers, CSV import, duplicate/delisted/renamed/coverage warnings, project persistence.
- **Market Data & Financial Analytics:** All 8 required historical windows (`1w`, `1m`, `3m`, `6m`, `1y`, `2y`, `5y`, `custom`), benchmark-aligned calendars, O-UVC calculated Financial Beta ($\text{Cov}(R_i, R_m) / \text{Var}(R_m)$), volatility, downside deviation, Sharpe ratio, max drawdown, liquidity, and correlation matrix.
- **QUBO/Ising & Hybrid Solvers:** Explicit QUBO-to-Ising mapping (`SparsePauliOp`), Qiskit parameterized QAOA circuit generation (`gamma` and `beta` angle traces, `StatevectorSampler`, noisy simulator, circuit diagram, OpenQASM export), exact exhaustive enumeration ($2^N$), and seeded Simulated Annealing baselines.
- **Honest Ranking & Allocation:** Bitstrings decoded with explicit Qiskit little-endian reversal, ranked by objective score (never measurement frequency), separated from Stage 2 capital weights (`equal_weight`, `inverse_volatility`, `markowitz_mvo`) and integer share allocation.
- **Backtesting & Exports:** Walk-forward historical backtesting without look-ahead bias, transaction cost + slippage modeling, CSV exports, and PDF audit reports.

## Quick Start

```bash
cd /Users/shantanufadnavis/.gemini/antigravity/scratch/o-uvc
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
.venv/bin/python -m pytest -v
```

## Live Deployment on Render (Free Tier / Docker Blueprint)

This repository includes `Dockerfile` and `render.yaml` configured for **Render's Free plan** with password protection and server-only environment secrets:

1. Create an empty repository on GitHub and push this directory to `main`.
2. In Render, choose **New + -> Blueprint** and connect the repository (`render.yaml` is detected automatically).
3. Enter your secret environment variables when prompted (`OUVC_ACCESS_PASSWORD` and optionally `IBM_QUANTUM_TOKEN`, `IBM_QUANTUM_INSTANCE`, `POLYGON_API_KEY`, `TIINGO_API_KEY`).
4. Note: To stay on Render's Free tier without a paid persistent disk, `render.yaml` uses `plan: free` and `OUVC_DB_PATH=/tmp/ouvc.db` (saved projects/runs reset when the free container sleeps or redeploys; upgrade to `starter` + a disk at `/var/data` anytime for persistent storage).
5. Once live, open your `https://<service>.onrender.com` URL and sign in with any username and your `OUVC_ACCESS_PASSWORD`. (`/api/health` remains unauthenticated for Render health checks.)


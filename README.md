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

## Live Deployment on Render (Free Native Python — No Credit Card, No Docker Required)

1. Push this directory to a GitHub repository (`main` branch).
2. In https://dashboard.render.com, choose **New + -> Web Service** (or **Blueprint** using `render.yaml`) and connect your GitHub repository.
3. Select **Runtime: Python 3** and **Instance Type: Free ($0/month)**:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Environment Variables:**
     - `PYTHON_VERSION` = `3.12.8`
     - `OUVC_DB_PATH` = `/tmp/ouvc.db`
     - `OUVC_ALLOW_UI_CREDENTIALS` = `false`
     - `OUVC_ACCESS_PASSWORD` = `<your chosen passcode>`
     - *(Optional)* `IBM_QUANTUM_TOKEN`, `IBM_QUANTUM_INSTANCE`, `POLYGON_API_KEY`, `TIINGO_API_KEY`
4. Open your `https://<service>.onrender.com` URL and enter `OUVC_ACCESS_PASSWORD` on the login screen.

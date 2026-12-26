const state = {
  projects: [],
  currentProjectId: null,
  tickers: ["AAPL", "MSFT", "NVDA", "JPM", "LLY", "PG", "XOM", "CAT"],
  catalog: [],
  analyticsPayload: null,
  currentRun: null,
  comparisonRuns: null,
  refreshTimerId: null,
};

const $ = (id) => document.getElementById(id);

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res;
}

function fmtPct(v) {
  return v == null ? "—" : `${(v * 100).toFixed(2)}%`;
}
function fmtNum(v, d = 3) {
  return v == null ? "—" : Number(v).toFixed(d);
}

// --- Tabs ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "history") loadHistoryAndAudit();
    if (btn.dataset.tab === "circuit-lab") renderCircuitLabQubitTable();
  });
});

// --- Projects ---
async function loadProjects() {
  state.projects = await api("/api/projects");
  const sel = $("projectSelect");
  sel.innerHTML = state.projects
    .map((p) => `<option value="${p.project_id}">${p.name} (${p.tickers.length} stocks)</option>`)
    .join("");
  if (state.projects.length) {
    selectProject(state.projects[0].project_id);
  }
}

function selectProject(projectId) {
  const proj = state.projects.find((p) => p.project_id === projectId);
  if (!proj) return;
  state.currentProjectId = proj.project_id;
  $("projectSelect").value = proj.project_id;
  $("projName").value = proj.name;
  $("benchmarkSelect").value = proj.benchmark;
  if ($("clMarketIndex")) $("clMarketIndex").value = proj.benchmark;
  $("providerSelect").value = proj.provider;
  state.tickers = [...proj.tickers];
  renderSelectedChips();
  refreshAnalytics();
}

$("projectSelect").addEventListener("change", (e) => selectProject(e.target.value));

$("newProjectBtn").addEventListener("click", async () => {
  const name = prompt("New Project Name:", `O-UVC Portfolio ${state.projects.length + 1}`);
  if (!name) return;
  const created = await api("/api/projects", {
    method: "POST",
    body: JSON.stringify({
      name,
      benchmark: $("benchmarkSelect").value,
      currency: "USD",
      provider: $("providerSelect").value,
      tickers: state.tickers,
    }),
  });
  await loadProjects();
  selectProject(created.project_id);
});

$("saveProjectBtn").addEventListener("click", async () => {
  if (!state.currentProjectId) return;
  await api(`/api/projects/${state.currentProjectId}`, {
    method: "PUT",
    body: JSON.stringify({
      name: $("projName").value.trim() || "Untitled Project",
      benchmark: $("benchmarkSelect").value,
      provider: $("providerSelect").value,
      tickers: state.tickers,
    }),
  });
  await loadProjects();
  selectProject(state.currentProjectId);
});

// --- Universe Search & CSV ---
async function searchCatalog(query = "") {
  const data = await api(`/api/stocks/search?q=${encodeURIComponent(query)}`);
  state.catalog = data.items;
  const tbody = $("catalogTableBody");
  tbody.innerHTML = data.items
    .map((s) => {
      const added = state.tickers.includes(s.ticker);
      const badgeCls =
        s.status === "active"
          ? "badge-ok"
          : s.status === "delisted"
          ? "badge-err"
          : "badge-warn";
      return `<tr>
        <td class="mono"><strong>${s.ticker}</strong></td>
        <td>${s.company}</td>
        <td>${s.sector}</td>
        <td>${s.exchange}</td>
        <td><span class="badge ${badgeCls}">${s.status}</span></td>
        <td>
          <button class="btn btn-sm ${added ? "btn-danger" : "btn-secondary"}" onclick="toggleTicker('${s.ticker}')">
            ${added ? "Remove" : "Add"}
          </button>
        </td>
      </tr>`;
    })
    .join("");
}

window.toggleTicker = function (ticker) {
  if (state.tickers.includes(ticker)) {
    state.tickers = state.tickers.filter((t) => t !== ticker);
  } else {
    state.tickers.push(ticker);
  }
  renderSelectedChips();
  searchCatalog($("stockSearchInput").value);
};

function renderSelectedChips() {
  $("selectedCount").textContent = state.tickers.length;
  $("selectedChips").innerHTML = state.tickers
    .map(
      (t) => `<span class="chip mono">${t} <button title="Remove ${t}" onclick="toggleTicker('${t}')">&times;</button></span>`
    )
    .join("");
  if (state.tickers.length >= 3) {
    $("btTickers").value = state.tickers.slice(0, 3).join(", ");
  }
}

$("stockSearchInput").addEventListener("input", (e) => searchCatalog(e.target.value));

$("addDirectTickerBtn").addEventListener("click", async () => {
  const raw = $("directTickerInput").value
    .split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  if (!raw.length) return;
  const res = await api("/api/stocks/validate", {
    method: "POST",
    body: JSON.stringify({ tickers: [...state.tickers, ...raw], provider: $("providerSelect").value }),
  });
  state.tickers = res.tickers;
  renderWarnings($("dataWarningsBox"), res.warnings);
  renderSelectedChips();
  $("directTickerInput").value = "";
  searchCatalog($("stockSearchInput").value);
});

$("csvFileInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`/api/stocks/import-csv?provider=${encodeURIComponent($("providerSelect").value)}`, {
    method: "POST",
    body: form,
  });
  const data = await res.json();
  if (!res.ok) {
    renderWarnings($("dataWarningsBox"), [{ type: "error", message: data.detail || "CSV import failed" }]);
    return;
  }
  state.tickers = data.tickers;
  renderWarnings($("dataWarningsBox"), data.warnings);
  renderSelectedChips();
});

$("periodSelect").addEventListener("change", (e) => {
  $("customDatesRow").classList.toggle("hidden", e.target.value !== "custom");
});

function renderWarnings(container, warnings = [], errors = []) {
  const items = [];
  errors.forEach((e) => items.push(`<div class="alert alert-err"><strong>Error:</strong> ${e}</div>`));
  warnings.forEach((w) => {
    const msg = typeof w === "string" ? w : `[${w.type}] ${w.message}`;
    items.push(`<div class="alert alert-warn">${msg}</div>`);
  });
  container.innerHTML = items.join("");
}

function buildMarketRequest() {
  return {
    tickers: state.tickers,
    benchmark: $("benchmarkSelect").value,
    provider: $("providerSelect").value,
    period: $("periodSelect").value,
    start_date: $("periodSelect").value === "custom" ? $("customStart").value : null,
    end_date: $("periodSelect").value === "custom" ? $("customEnd").value : null,
    return_method: $("returnMethod").value,
    risk_free_rate: parseFloat($("riskFreeRate").value || "0.04"),
  };
}

// --- Analytics ---
async function refreshAnalytics() {
  if (!state.tickers.length) return;
  try {
    const payload = await api("/api/analytics", {
      method: "POST",
      body: JSON.stringify(buildMarketRequest()),
    });
    state.analyticsPayload = payload;
    renderStatusRibbon(payload);
    renderWarnings($("dataWarningsBox"), payload.warnings);
    renderMissingReport(payload.missing_data_report);
    renderAnalyticsTab(payload);
    renderCircuitLabQubitTable();
  } catch (err) {
    renderWarnings($("dataWarningsBox"), [], [err.message]);
  }
}

$("refreshDataBtn").addEventListener("click", refreshAnalytics);

$("exportStocksCsvBtn").addEventListener("click", async () => {
  const res = await fetch("/api/analytics/export-csv", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildMarketRequest()),
  });
  if (!res.ok) return;
  const blob = await res.blob();
  downloadBlob(blob, "ouvc_stock_analytics.csv");
});

function renderStatusRibbon(p) {
  $("metaProvider").textContent = p.provider;
  $("metaDelay").textContent = p.data_delay_status.toUpperCase();
  $("metaBenchmark").textContent = p.benchmark_symbol;
  $("metaWindow").textContent = `${p.actual_start_date} → ${p.actual_end_date}`;
  $("metaObs").textContent = `${p.observation_count} sessions`;
  $("metaRefresh").textContent = p.last_refresh_at;
}

function renderMissingReport(rows) {
  $("missingReportBody").innerHTML = rows
    .map(
      (r) => `<tr>
      <td class="mono"><strong>${r.ticker}</strong></td>
      <td>${r.available_sessions}</td>
      <td>${r.expected_sessions}</td>
      <td>${r.coverage_pct}%</td>
      <td><span class="badge ${r.included ? "badge-ok" : "badge-err"}">${r.included ? "Included" : "Excluded"}</span></td>
      <td>${r.note}</td>
    </tr>`
    )
    .join("");
}

function renderAnalyticsTab(payload) {
  const a = payload.analytics;
  const b = a.benchmark;
  const u = a.universe_summary;
  $("analyticsKpis").innerHTML = `
    <div class="kpi-card"><div class="k-label">Validated Universe</div><div class="k-val">${u.selected_count}</div><div class="k-sub">${a.return_observation_count} return obs</div></div>
    <div class="kpi-card"><div class="k-label">Benchmark (${b.ticker}) Return</div><div class="k-val">${fmtPct(b.annualized_return)}</div><div class="k-sub">Vol ${fmtPct(b.annualized_volatility)} | DD ${fmtPct(b.max_drawdown)}</div></div>
    <div class="kpi-card"><div class="k-label">Avg O-UVC Financial Beta</div><div class="k-val">${fmtNum(u.average_calculated_beta, 3)}</div><div class="k-sub">vs ${b.ticker}</div></div>
    <div class="kpi-card"><div class="k-label">Equal-Weight Universe Vol</div><div class="k-val">${fmtPct(u.equal_weight_volatility)}</div><div class="k-sub">Rf = ${fmtPct(a.risk_free_rate)}</div></div>
  `;

  $("analyticsTableBody").innerHTML = a.stock_metrics
    .map(
      (m) => `<tr>
      <td class="mono"><strong>${m.ticker}</strong></td>
      <td>${m.sector}</td>
      <td class="mono">$${fmtNum(m.latest_price, 2)}</td>
      <td class="mono">${fmtPct(m.cumulative_return)}</td>
      <td class="mono">${fmtPct(m.annualized_return)}</td>
      <td class="mono">${fmtPct(m.annualized_volatility)}</td>
      <td class="mono">${fmtPct(m.downside_deviation)}</td>
      <td class="mono">${fmtNum(m.sharpe_ratio, 2)}</td>
      <td class="mono">${fmtPct(m.max_drawdown)}</td>
      <td class="mono"><strong>${fmtNum(m.calculated_beta, 3)}</strong></td>
      <td class="mono">${m.provider_beta != null ? fmtNum(m.provider_beta, 2) : "—"}</td>
      <td class="mono">$${fmtNum(m.avg_daily_dollar_vol_m, 1)}M</td>
    </tr>`
    )
    .join("");

  renderFormulasPanel(a.metric_definitions);
  renderPriceSvg($("priceChartContainer"), a.price_chart, a.tickers, b.ticker);
  renderCorrelationMatrix($("correlationContainer"), a.tickers, a.correlation_matrix);
}

function renderFormulasPanel(defs) {
  $("formulasPanel").innerHTML = Object.values(defs)
    .map((d) => `<div style="margin-bottom:6px"><strong>${d.name}:</strong> <code>${d.formula}</code> (${d.units}) — <em>${d.assumptions}</em></div>`)
    .join("");
}

$("toggleFormulasBtn").addEventListener("click", () => {
  $("formulasPanel").classList.toggle("hidden");
});

// --- Lightweight SVG Charts (Zero external CDN dependency) ---
function renderMultiLineSvg(container, seriesList, dates) {
  if (!dates.length || !seriesList.length) {
    container.innerHTML = "<p class='hint'>Not enough data points to plot.</p>";
    return;
  }
  const w = 620, h = 230, padL = 46, padR = 14, padT = 14, padB = 26;
  const allVals = seriesList.flatMap((s) => s.values);
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  const span = Math.max(1e-6, maxV - minV);
  const xOf = (i) => padL + (i / Math.max(1, dates.length - 1)) * (w - padL - padR);
  const yOf = (v) => padT + (1 - (v - minV) / span) * (h - padT - padB);

  const lines = seriesList
    .map((s) => {
      const pts = s.values.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      return `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 1.8}" stroke-dasharray="${s.dash || ""}" points="${pts}" />`;
    })
    .join("");

  const legend = seriesList
    .map((s) => `<span style="margin-right:12px;font-size:11.5px"><span style="color:${s.color}">&#9632;</span> ${s.name}</span>`)
    .join("");

  container.innerHTML = `
    <div style="margin-bottom:6px">${legend}</div>
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="#334155" />
      <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#334155" />
      <text x="4" y="${padT + 10}" fill="#94a3b8" font-size="10">${maxV.toFixed(1)}</text>
      <text x="4" y="${h - padB}" fill="#94a3b8" font-size="10">${minV.toFixed(1)}</text>
      <text x="${padL}" y="${h - 8}" fill="#94a3b8" font-size="10">${dates[0]}</text>
      <text x="${w - padR - 64}" y="${h - 8}" fill="#94a3b8" font-size="10">${dates[dates.length - 1]}</text>
      ${lines}
    </svg>`;
}

function renderPriceSvg(container, chartData, tickers, benchName) {
  const palette = ["#3b82f6", "#14b8a6", "#f59e0b", "#ec4899", "#8b5cf6", "#22c55e", "#f97316", "#06b6d4"];
  const dates = chartData.map((d) => d.date);
  const series = [
    { name: `${benchName} (Benchmark)`, color: "#ffffff", dash: "4 3", width: 2.2, values: chartData.map((d) => d.benchmark) },
    ...tickers.slice(0, 6).map((t, idx) => ({
      name: t,
      color: palette[idx % palette.length],
      values: chartData.map((d) => d.stocks[t]),
    })),
  ];
  renderMultiLineSvg(container, series, dates);
}

function renderCorrelationMatrix(container, tickers, matrix) {
  const head = `<tr><th></th>${tickers.map((t) => `<th class="mono">${t}</th>`).join("")}</tr>`;
  const body = tickers
    .map((t, i) => {
      const cells = matrix[i]
        .map((val) => {
          const alpha = Math.min(0.55, Math.abs(val) * 0.45);
          const bg = val >= 0 ? `rgba(59,130,246,${alpha})` : `rgba(239,68,68,${alpha})`;
          return `<td class="corr-cell" style="background:${bg}">${val.toFixed(2)}</td>`;
        })
        .join("");
      return `<tr><th class="mono">${t}</th>${cells}</tr>`;
    })
    .join("");
  container.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

// --- Constraints & Optimization ---
$("cardMode").addEventListener("change", (e) => {
  const isExact = e.target.value === "exact";
  $("exactKWrap").classList.toggle("hidden", !isExact);
  $("rangeKWrap").classList.toggle("hidden", isExact);
});

function buildConstraintsPayload() {
  const parseCsvInput = (val) =>
    val
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean);
  const isExact = $("cardMode").value === "exact";
  const optFloat = (id) => ($(id).value.trim() ? parseFloat($(id).value) : null);
  const optInt = (id) => ($(id).value.trim() ? parseInt($(id).value, 10) : null);

  return {
    require_stock_beta_0_to_1: $("requireBeta01") ? $("requireBeta01").checked : false,
    exact_k: isExact ? parseInt($("exactK").value, 10) : null,
    min_k: !isExact ? parseInt($("minK").value, 10) : null,
    max_k: !isExact ? parseInt($("maxK").value, 10) : null,
    max_per_sector: optInt("maxPerSector"),
    max_portfolio_beta: optFloat("maxPortBeta"),
    max_stock_volatility: optFloat("maxStockVol"),
    min_avg_daily_volume_m: optFloat("minLiquidity"),
    mandatory_tickers: parseCsvInput($("mandatoryInput").value),
    excluded_tickers: parseCsvInput($("excludedInput").value),
    risk_aversion_lambda: parseFloat($("riskLambda").value || "0.5"),
  };
}

$("validateConstraintsBtn").addEventListener("click", async () => {
  const out = $("constraintValidationOut");
  try {
    const res = await api("/api/constraints/validate", {
      method: "POST",
      body: JSON.stringify({ market_request: buildMarketRequest(), constraints: buildConstraintsPayload() }),
    });
    if (res.is_feasible) {
      out.innerHTML = `<div class="alert alert-ok"><strong>Feasible:</strong> ${res.eligible_tickers.length} eligible stocks satisfy pre-checks (${res.eligible_tickers.join(", ")}).</div>`;
      if (res.warnings.length) {
        out.innerHTML += res.warnings.map((w) => `<div class="alert alert-warn">${w}</div>`).join("");
      }
    } else {
      renderWarnings(out, res.warnings, res.errors);
    }
  } catch (err) {
    renderWarnings(out, [], [err.message]);
  }
});

function buildOptRequest(solverOverride = null) {
  const parseFloatList = (id) => {
    const raw = $(id).value.trim();
    if (!raw) return null;
    return raw.split(",").map((s) => parseFloat(s.trim())).filter((v) => !Number.isNaN(v));
  };
  return {
    project_id: state.currentProjectId,
    market_request: buildMarketRequest(),
    constraints: buildConstraintsPayload(),
    solver_type: solverOverride || $("solverType").value,
    qaoa_depth_p: parseInt($("qaoaDepth").value, 10),
    shots: parseInt($("qaoaShots").value, 10),
    optimizer: $("qaoaOptimizer").value,
    max_iterations: parseInt($("qaoaMaxIter").value, 10),
    seed: parseInt($("solverSeed").value, 10),
    custom_qaoa_gamma: parseFloatList("customGammaInput"),
    custom_qaoa_beta: parseFloatList("customBetaInput"),
    include_market_index_qubit: $("optIncludeMarketIndex") ? $("optIncludeMarketIndex").checked : false,
    ibm_backend_name: $("ibmBackendSelect").value || null,
    ibm_execution_mode: $("ibmExecMode").value,
    wait_for_ibm_result: $("ibmWaitMode").value === "true",
    allocation_method: $("allocMethod").value,
    capital_usd: parseFloat($("capitalUsd").value || "100000"),
  };
}

$("solverType").addEventListener("change", (e) => {
  $("ibmOptionsPanel").classList.toggle("hidden", e.target.value !== "qaoa_ibm_runtime");
});

$("refreshIbmBackendsBtn").addEventListener("click", async () => {
  const sel = $("ibmBackendSelect");
  try {
    const data = await api("/api/ibm/backends");
    sel.innerHTML =
      `<option value="">Auto (Least Busy Operational)</option>` +
      data.backends
        .map(
          (b) =>
            `<option value="${b.name}">${b.name} (${b.num_qubits}q, queue=${b.pending_jobs}${b.simulator ? ", sim" : ", QPU"})</option>`
        )
        .join("");
  } catch (err) {
    alert(`IBM Quantum backends error: ${err.message}`);
  }
});

$("runSingleOptBtn").addEventListener("click", async () => {
  $("runProgressBox").textContent = "Running optimization job...";
  try {
    const res = await api("/api/optimize", { method: "POST", body: JSON.stringify(buildOptRequest()) });
    state.comparisonRuns = null;
    displayRunResult(res);
    $("runProgressBox").textContent = `Completed ${res.solver_type} in ${res.duration_ms} ms.`;
    document.querySelector('[data-tab="results"]').click();
  } catch (err) {
    $("runProgressBox").textContent = `Error: ${err.message}`;
  }
});

$("runCompareBothBtn").addEventListener("click", async () => {
  $("runProgressBox").textContent = "Running Classical Baseline + QAOA comparison...";
  try {
    const classicalReq = buildOptRequest("exact_enumeration");
    const qaoaReq = buildOptRequest("qaoa_statevector");
    let classicalRes;
    try {
      classicalRes = await api("/api/optimize", { method: "POST", body: JSON.stringify(classicalReq) });
    } catch (_) {
      // Fallback to Simulated Annealing if universe exceeds exact enumeration cap
      classicalRes = await api("/api/optimize", {
        method: "POST",
        body: JSON.stringify(buildOptRequest("simulated_annealing")),
      });
    }
    const qaoaRes = await api("/api/optimize", { method: "POST", body: JSON.stringify(qaoaReq) });
    state.comparisonRuns = { classical: classicalRes, qaoa: qaoaRes };
    displayRunResult(qaoaRes, classicalRes);
    $("runProgressBox").textContent = `Comparison finished (Classical: ${classicalRes.duration_ms} ms, QAOA: ${qaoaRes.duration_ms} ms).`;
    document.querySelector('[data-tab="results"]').click();
  } catch (err) {
    $("runProgressBox").textContent = `Comparison error: ${err.message}`;
  }
});

function displayRunResult(res, classicalRes = null) {
  state.currentRun = res;
  $("resultsEmptyState").classList.add("hidden");
  $("resultsContent").classList.remove("hidden");

  if (classicalRes) {
    const cb = classicalRes.best_observed_candidate;
    const qb = res.best_observed_candidate;
    $("comparisonBanner").classList.remove("hidden");
    $("comparisonBanner").innerHTML = `
      <h2>Classical Baseline vs. QAOA Comparison</h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Run</th><th>Solver</th><th>Best Tickers</th><th>Objective (Lower=Better)</th><th>Exp. Return</th><th>Volatility</th><th>Sharpe</th><th>Runtime</th><th>Optimum Claim</th></tr></thead>
          <tbody>
            <tr>
              <td class="mono">${classicalRes.run_id}</td>
              <td>${classicalRes.solver_type}</td>
              <td class="mono">${cb ? cb.selected_tickers.join(", ") : "—"}</td>
              <td class="mono"><strong>${cb ? cb.objective_score : "—"}</strong></td>
              <td class="mono">${cb ? fmtPct(cb.expected_return) : "—"}</td>
              <td class="mono">${cb ? fmtPct(cb.volatility) : "—"}</td>
              <td class="mono">${cb ? fmtNum(cb.sharpe_ratio, 2) : "—"}</td>
              <td class="mono">${classicalRes.duration_ms} ms</td>
              <td><span class="badge badge-ok">${classicalRes.global_optimum_status}</span></td>
            </tr>
            <tr>
              <td class="mono">${res.run_id}</td>
              <td>${res.solver_type}</td>
              <td class="mono">${qb ? qb.selected_tickers.join(", ") : "—"}</td>
              <td class="mono"><strong>${qb ? qb.objective_score : "—"}</strong></td>
              <td class="mono">${qb ? fmtPct(qb.expected_return) : "—"}</td>
              <td class="mono">${qb ? fmtPct(qb.volatility) : "—"}</td>
              <td class="mono">${qb ? fmtNum(qb.sharpe_ratio, 2) : "—"}</td>
              <td class="mono">${res.duration_ms} ms</td>
              <td><span class="badge badge-warn">${res.global_optimum_status}</span></td>
            </tr>
          </tbody>
        </table>
      </div>`;
  } else {
    $("comparisonBanner").classList.add("hidden");
  }

  const prov = res.provenance;
  const best = res.best_observed_candidate;
  $("runBanner").innerHTML = `
    <div class="card-header-row">
      <h2>Run Summary: <span class="mono">${res.run_id}</span> (${res.solver_type})</h2>
      <span class="badge ${res.global_optimum_status === "PROVEN_BY_EXHAUSTIVE_ENUMERATION" ? "badge-ok" : "badge-warn"}">
        ${res.global_optimum_status}
      </span>
    </div>
    <p class="hint">${res.sampling_disclaimer}</p>
    <div class="kpi-grid">
      <div class="kpi-card"><div class="k-label">Best Observed Candidate</div><div class="k-val">${best ? best.selected_tickers.join(", ") : "None"}</div><div class="k-sub">Obj: ${best ? best.objective_score : "—"}</div></div>
      <div class="kpi-card"><div class="k-label">Feasible / Sampled</div><div class="k-val">${res.feasible_count} / ${res.total_candidates}</div><div class="k-sub">Duration: ${res.duration_ms} ms</div></div>
      <div class="kpi-card"><div class="k-label">Data Window</div><div class="k-val" style="font-size:13px">${prov.actual_start_date}..${prov.actual_end_date}</div><div class="k-sub">${prov.provider} (${prov.data_delay_status})</div></div>
      <div class="kpi-card"><div class="k-label">Quantum Advantage Claimed</div><div class="k-val">${String(res.quantum_advantage_claimed).toUpperCase()}</div><div class="k-sub">Qubits: ${res.qubo_summary.total_qubits}</div></div>
    </div>`;

  // Feasible candidates
  $("candidatesTableBody").innerHTML = res.feasible_candidates
    .map(
      (c, idx) => `<tr>
      <td class="mono"><strong>#${c.rank}</strong></td>
      <td class="mono">${c.bitstring}</td>
      <td class="mono"><strong>${c.selected_tickers.join(", ")}</strong></td>
      <td class="mono"><strong>${c.objective_score}</strong></td>
      <td class="mono">${c.measurement_count}</td>
      <td class="mono">${(c.measurement_frequency * 100).toFixed(2)}%</td>
      <td class="mono">${fmtPct(c.expected_return)}</td>
      <td class="mono">${fmtPct(c.volatility)}</td>
      <td class="mono">${fmtNum(c.sharpe_ratio, 2)}</td>
      <td class="mono">${fmtNum(c.financial_beta, 3)}</td>
      <td class="mono">${fmtPct(c.max_drawdown)}</td>
      <td><button class="btn btn-secondary btn-sm" onclick="inspectCandidate(${idx})">Inspect / Backtest</button></td>
    </tr>`
    )
    .join("");

  // Infeasible
  $("infeasibleTableBody").innerHTML = res.infeasible_candidates_sample
    .map(
      (c) => `<tr>
      <td class="mono">${c.bitstring}</td>
      <td class="mono">${c.selected_tickers.join(", ") || "(empty)"}</td>
      <td class="mono">${c.objective_score}</td>
      <td>${c.violations.join(" | ")}</td>
    </tr>`
    )
    .join("");

  renderHistogramSvg($("histogramChartBox"), res.raw_bitstring_histogram.slice(0, 12));

  if (res.qaoa_details) {
    renderQaoaInspector(res.qaoa_details, res.qubo_summary);
  } else {
    $("qaoaInspectorCard").classList.add("hidden");
  }
}

window.inspectCandidate = function (idx) {
  const c = state.currentRun.feasible_candidates[idx];
  if (!c) return;
  const posRows = c.share_allocation.positions
    .map(
      (p) => `<tr>
      <td class="mono"><strong>${p.ticker}</strong></td>
      <td class="mono">${(p.target_weight * 100).toFixed(2)}%</td>
      <td class="mono">$${p.latest_price.toFixed(2)}</td>
      <td class="mono">${p.integer_shares}</td>
      <td class="mono">$${p.actual_dollars.toLocaleString()}</td>
      <td class="mono">${(p.actual_weight * 100).toFixed(2)}%</td>
    </tr>`
    )
    .join("");
  $("drilldownCard").classList.remove("hidden");
  $("drilldownCard").innerHTML = `
    <div class="card-header-row">
      <h2>Candidate #${c.rank} Capital Allocation &amp; Share Plan (${c.selected_tickers.join(", ")})</h2>
      <button class="btn btn-accent btn-sm" onclick="sendCandidateToBacktest('${c.selected_tickers.join(", ")}')">Load Into Backtester</button>
    </div>
    <p class="hint">Capital: $${c.share_allocation.capital_usd.toLocaleString()} | Invested: $${c.share_allocation.invested_usd.toLocaleString()} | Uninvested Cash: $${c.share_allocation.uninvested_cash_usd.toLocaleString()}</p>
    <div class="table-wrap">
      <table><thead><tr><th>Ticker</th><th>Target Weight</th><th>Latest Price</th><th>Integer Shares</th><th>Invested ($)</th><th>Actual Weight</th></tr></thead><tbody>${posRows}</tbody></table>
    </div>`;
};

window.sendCandidateToBacktest = function (tickersStr) {
  $("btTickers").value = tickersStr;
  document.querySelector('[data-tab="backtest"]').click();
};

function renderHistogramSvg(container, items) {
  if (!items.length) {
    container.innerHTML = "<p class='hint'>No bitstring counts.</p>";
    return;
  }
  const maxCnt = Math.max(...items.map((i) => i.count), 1);
  container.innerHTML = items
    .map((item) => {
      const pct = (item.count / maxCnt) * 100;
      const label = item.tickers.length ? item.tickers.join(",") : "(none)";
      return `<div style="display:grid;grid-template-columns:130px 1fr 90px;align-items:center;gap:8px;margin:5px 0;font-size:11.5px">
        <span class="mono" title="${label}">${item.bitstring_tickers}</span>
        <div style="background:#0b111b;border-radius:4px;height:14px;overflow:hidden">
          <div style="width:${pct}%;background:#3b82f6;height:100%"></div>
        </div>
        <span class="mono">${item.count} (${(item.frequency * 100).toFixed(1)}%)</span>
      </div>`;
    })
    .join("");
}

function renderQaoaInspector(q, qubo) {
  $("qaoaInspectorCard").classList.remove("hidden");
  $("qaoaMetaGrid").innerHTML = `
    <div class="kpi-card"><div class="k-label">Quantum Backend</div><div class="k-val" style="font-size:14px">${q.backend_name}</div><div class="k-sub">${q.shots} shots | p=${q.depth_p}</div></div>
    <div class="kpi-card"><div class="k-label">QAOA &gamma; Angles</div><div class="k-val" style="font-size:13px">[${q.optimal_qaoa_gamma_angles.join(", ")}]</div><div class="k-sub">Cost Hamiltonian angles</div></div>
    <div class="kpi-card"><div class="k-label">QAOA &beta; Angles</div><div class="k-val" style="font-size:13px">[${q.optimal_qaoa_beta_angles.join(", ")}]</div><div class="k-sub">Mixer rotation angles</div></div>
    <div class="kpi-card"><div class="k-label">Circuit Depth (Abstract / Transpiled)</div><div class="k-val">${q.abstract_circuit_depth} / ${q.transpiled_depth}</div><div class="k-sub">${q.qubit_count} qubits</div></div>
  `;

  const trace = q.iteration_history || [];
  renderMultiLineSvg(
    $("qaoaTraceChart"),
    [{ name: "QAOA Objective Energy", color: "#14b8a6", values: trace.map((t) => t.objective) }],
    trace.map((t) => `Eval ${t.iteration}`)
  );

  $("qaoaAnglesBody").innerHTML = trace
    .slice(-25)
    .map(
      (t) => `<tr>
      <td class="mono">${t.iteration}</td>
      <td class="mono">${t.objective}</td>
      <td class="mono">[${t.qaoa_gamma_angles.join(", ")}]</td>
      <td class="mono">[${t.qaoa_beta_angles.join(", ")}]</td>
    </tr>`
    )
    .join("");

  const qMapBanner = (qubo.qubit_labels || []).length
    ? `// Qubit Mapping (${qubo.total_qubits} qubits): ${qubo.qubit_labels.map((lbl, idx) => `q_${idx}=${lbl}`).join(", ")}\n\n`
    : "";
  $("circuitDiagramPre").textContent = qMapBanner + q.circuit_diagram_text;
  $("qasmPre").textContent =
    `${qMapBanner}// QUBO Notes:\n${qubo.formulation_notes.map((n) => `// - ${n}`).join("\n")}\n\n${q.qasm_export}`;

  const ibmRow = $("ibmJobStatusRow");
  if (q.ibm_runtime) {
    const ir = q.ibm_runtime;
    ibmRow.classList.remove("hidden");
    ibmRow.innerHTML = `
      <div class="card-header-row" style="margin:0">
        <div>
          <strong>IBM Quantum Runtime Job:</strong> <span class="mono">${ir.job_id}</span>
          | Status: <span class="badge badge-info">${ir.job_status}</span>
          | Mode: <span class="mono">${ir.execution_mode}</span>
          | QPU Usage: <span class="mono">${ir.usage_seconds != null ? ir.usage_seconds + "s" : "—"}</span>
        </div>
        <button class="btn btn-secondary btn-sm" onclick="pollIbmJob('${ir.job_id}')">Poll IBM Job Status</button>
      </div>`;
  } else {
    ibmRow.classList.add("hidden");
  }
}

window.pollIbmJob = async function (jobId) {
  if (!state.currentRun) return;
  try {
    const res = await api(`/api/ibm/jobs/${encodeURIComponent(jobId)}?run_id=${encodeURIComponent(state.currentRun.run_id)}`);
    if (res.finalized_run) {
      displayRunResult(res.finalized_run, state.comparisonRuns ? state.comparisonRuns.classical : null);
    } else {
      alert(`IBM Job ${jobId} status: ${res.status}`);
    }
  } catch (err) {
    alert(`IBM Poll error: ${err.message}`);
  }
};

$("exportRunCsvBtn").addEventListener("click", () => {
  if (state.currentRun) window.location.href = `/api/runs/${state.currentRun.run_id}/export/csv`;
});
$("exportRunPdfBtn").addEventListener("click", () => {
  if (state.currentRun) window.location.href = `/api/runs/${state.currentRun.run_id}/export/pdf`;
});

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

// --- Backtest ---
$("runBacktestBtn").addEventListener("click", async () => {
  const tickers = $("btTickers").value
    .split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  const res = await api("/api/backtest", {
    method: "POST",
    body: JSON.stringify({
      project_id: state.currentProjectId,
      selected_tickers: tickers,
      allocation_method: $("btAlloc").value,
      benchmark: $("benchmarkSelect").value,
      provider: $("providerSelect").value,
      period: $("btPeriod").value,
      rebalance_frequency: $("btFreq").value,
      transaction_cost_bps: parseFloat($("btTxBps").value || "10"),
      slippage_bps: parseFloat($("btSlipBps").value || "5"),
      train_lookback_days: parseInt($("btLookback").value || "60", 10),
    }),
  });
  const card = $("backtestOutCard");
  card.classList.remove("hidden");
  const sm = res.strategy_metrics;
  const um = res.equal_weight_universe_metrics;
  const bm = res.benchmark_metrics;
  card.innerHTML = `
    <div class="alert alert-warn">${res.disclaimer}</div>
    <p class="hint">Out-of-sample window: ${res.evaluation_start_date} &rarr; ${res.evaluation_end_date} (${res.evaluation_sessions} sessions) | Rebalances: ${res.rebalance_count} | Total Turnover: ${res.total_turnover} | Cost + Slippage Drag: $${res.total_cost_usd.toLocaleString()}</p>
    <div class="table-wrap" style="margin-bottom:14px">
      <table>
        <thead><tr><th>Series</th><th>Cum. Return</th><th>Ann. Return</th><th>Ann. Vol</th><th>Sharpe</th><th>Max Drawdown</th></tr></thead>
        <tbody>
          <tr><td><strong>Selected Strategy (${res.selected_tickers.join(", ")})</strong></td><td class="mono">${fmtPct(sm.cumulative_return)}</td><td class="mono">${fmtPct(sm.annualized_return)}</td><td class="mono">${fmtPct(sm.annualized_volatility)}</td><td class="mono">${fmtNum(sm.sharpe_ratio, 2)}</td><td class="mono">${fmtPct(sm.max_drawdown)}</td></tr>
          <tr><td>Equal-Weight Universe Baseline</td><td class="mono">${fmtPct(um.cumulative_return)}</td><td class="mono">${fmtPct(um.annualized_return)}</td><td class="mono">${fmtPct(um.annualized_volatility)}</td><td class="mono">${fmtNum(um.sharpe_ratio, 2)}</td><td class="mono">${fmtPct(um.max_drawdown)}</td></tr>
          <tr><td>Benchmark (${res.benchmark})</td><td class="mono">${fmtPct(bm.cumulative_return)}</td><td class="mono">${fmtPct(bm.annualized_return)}</td><td class="mono">${fmtPct(bm.annualized_volatility)}</td><td class="mono">${fmtNum(bm.sharpe_ratio, 2)}</td><td class="mono">${fmtPct(bm.max_drawdown)}</td></tr>
        </tbody>
      </table>
    </div>
    <div id="btChartContainer" class="chart-box"></div>`;

  renderMultiLineSvg(
    $("btChartContainer"),
    [
      { name: "Selected Strategy", color: "#10b981", width: 2.2, values: res.equity_curve.map((p) => p.strategy) },
      { name: "Universe Baseline", color: "#3b82f6", values: res.equity_curve.map((p) => p.universe_baseline) },
      { name: `Benchmark (${res.benchmark})`, color: "#f59e0b", dash: "4 3", values: res.equity_curve.map((p) => p.benchmark) },
    ],
    res.equity_curve.map((p) => p.date)
  );
});

// --- History & Audit ---
async function loadHistoryAndAudit() {
  const [runs, logs] = await Promise.all([api("/api/runs"), api("/api/audit-logs")]);
  $("historyTableBody").innerHTML = runs
    .map(
      (r) => `<tr>
      <td class="mono">${r.run_id}</td>
      <td>${r.solver_type}</td>
      <td class="mono">${r.best_objective != null ? r.best_objective : "—"}</td>
      <td class="mono">${r.feasible_count}/${r.total_candidates}</td>
      <td>${r.global_optimum_status}</td>
      <td class="mono">${r.created_at}</td>
      <td><button class="btn btn-secondary btn-sm" onclick="loadSavedRun('${r.run_id}')">Load</button></td>
    </tr>`
    )
    .join("");
  $("auditTableBody").innerHTML = logs
    .map(
      (l) => `<tr>
      <td class="mono">${l.created_at}</td>
      <td>${l.event_type}</td>
      <td class="mono">${l.entity_id || "—"}</td>
      <td class="mono">${JSON.stringify(l.details).slice(0, 75)}</td>
    </tr>`
    )
    .join("");
}

window.loadSavedRun = async function (runId) {
  const run = await api(`/api/runs/${runId}`);
  state.comparisonRuns = null;
  displayRunResult(run);
  document.querySelector('[data-tab="results"]').click();
};

$("refreshHistoryBtn").addEventListener("click", loadHistoryAndAudit);

// --- Server Credentials, Auto-Refresh & Beta Sweep ---
async function refreshCredentialStatus() {
  const s = await api("/api/settings/credentials/status");
  const lockBadge = s.allow_ui_credentials
    ? `<span class="badge badge-info">UI overrides enabled (local)</span>`
    : `<span class="badge badge-ok">Env-locked (production)</span>`;
  $("credStatusBadges").innerHTML = `
    ${lockBadge}
    <span class="badge ${s.ibm_quantum_configured ? "badge-ok" : "badge-warn"}">IBM: ${s.ibm_quantum_configured ? "Connected" : "Not set"}</span>
    <span class="badge ${s.polygon_configured ? "badge-ok" : "badge-warn"}">Polygon: ${s.polygon_configured ? "Set" : "Not set"}</span>
    <span class="badge ${s.tiingo_configured ? "badge-ok" : "badge-warn"}">Tiingo: ${s.tiingo_configured ? "Set" : "Not set"}</span>
  `;
  const locked = !s.allow_ui_credentials;
  ["credIbmToken", "credIbmInstance", "credIbmChannel", "credPolygonKey", "credTiingoKey", "credPolygonRealtime", "saveCredsBtn", "clearCredsBtn"].forEach((id) => {
    if ($(id)) $(id).disabled = locked;
  });
}

$("saveCredsBtn").addEventListener("click", async () => {
  await api("/api/settings/credentials", {
    method: "POST",
    body: JSON.stringify({
      ibm_quantum_token: $("credIbmToken").value || null,
      ibm_quantum_instance: $("credIbmInstance").value || null,
      ibm_quantum_channel: $("credIbmChannel").value,
      polygon_api_key: $("credPolygonKey").value || null,
      polygon_realtime_licensed: $("credPolygonRealtime").value === "true",
      tiingo_api_key: $("credTiingoKey").value || null,
    }),
  });
  $("credIbmToken").value = "";
  $("credPolygonKey").value = "";
  $("credTiingoKey").value = "";
  await refreshCredentialStatus();
});

$("clearCredsBtn").addEventListener("click", async () => {
  await api("/api/settings/credentials", { method: "DELETE" });
  await refreshCredentialStatus();
});

$("autoRefreshSelect").addEventListener("change", (e) => {
  if (state.refreshTimerId) {
    clearInterval(state.refreshTimerId);
    state.refreshTimerId = null;
  }
  const sec = parseInt(e.target.value, 10);
  if (sec > 0) {
    state.refreshTimerId = setInterval(() => {
      refreshAnalytics();
    }, sec * 1000);
  }
});

$("runBetaSweepBtn").addEventListener("click", async () => {
  const out = $("betaSweepOut");
  out.innerHTML = "<p class='hint'>Sweeping QAOA &beta; angles...</p>";
  try {
    const res = await api("/api/qaoa/beta-sweep", {
      method: "POST",
      body: JSON.stringify({
        market_request: buildMarketRequest(),
        constraints: buildConstraintsPayload(),
        qaoa_depth_p: parseInt($("qaoaDepth").value, 10),
        gamma_value: parseFloat($("sweepGamma").value || "0.45"),
        beta_min: parseFloat($("sweepBetaMin").value || "0.0"),
        beta_max: parseFloat($("sweepBetaMax").value || "3.14"),
        num_points: parseInt($("sweepPoints").value || "13", 10),
        shots: parseInt($("qaoaShots").value, 10),
        use_ibm_runtime: $("sweepTarget").value === "true",
        ibm_backend_name: $("ibmBackendSelect").value || null,
        include_market_index_qubit: $("optIncludeMarketIndex") ? $("optIncludeMarketIndex").checked : false,
        seed: parseInt($("solverSeed").value, 10),
      }),
    });
    const rows = res.points
      .map(
        (pt) => `<tr>
        <td class="mono"><strong>${pt.qaoa_beta_angle}</strong></td>
        <td class="mono">${pt.qaoa_gamma_angle}</td>
        <td class="mono">${pt.mean_qubo_energy}</td>
        <td class="mono">${(pt.feasible_fraction * 100).toFixed(1)}%</td>
        <td class="mono">${pt.best_feasible_objective != null ? pt.best_feasible_objective : "—"}</td>
        <td class="mono">${pt.best_feasible_tickers.join(", ") || "—"}</td>
      </tr>`
      )
      .join("");
    out.innerHTML = `
      <p class="hint">Backend: <strong>${res.backend_name}</strong>${res.ibm_job_id ? ` | IBM Job: <code>${res.ibm_job_id}</code>` : ""} | ${res.naming_note}</p>
      <div id="sweepChartBox" class="chart-box" style="margin-bottom:10px"></div>
      <div class="table-wrap short-table">
        <table><thead><tr><th>QAOA &beta;</th><th>QAOA &gamma;</th><th>Mean QUBO Energy</th><th>Feasible %</th><th>Best Obj</th><th>Best Tickers</th></tr></thead><tbody>${rows}</tbody></table>
      </div>`;
    renderMultiLineSvg(
      $("sweepChartBox"),
      [{ name: "Mean QUBO Energy vs QAOA Beta", color: "#3b82f6", values: res.points.map((p) => p.mean_qubo_energy) }],
      res.points.map((p) => String(p.qaoa_beta_angle))
    );
  } catch (err) {
    out.innerHTML = `<div class="alert alert-err">${err.message}</div>`;
  }
});

// --- Circuit Lab (Select Circuit + Financial Beta -> Predictions & Stock Values) ---
const SAMPLE_COMPOSER_QASM3 = `OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
ry(1.7) q[1];
cx q[1], q[0];
ry(1.428) q[0];
cx q[1], q[2];
ry(2.4) q[2];`;

function renderCircuitLabQubitTable() {
  const tbody = $("clQubitMapBody");
  if (!tbody) return;
  const metrics = state.analyticsPayload?.analytics?.stock_metrics || [];
  const metricsMap = Object.fromEntries(metrics.map((m) => [m.ticker, m]));
  const existingOverrides = {};
  document.querySelectorAll(".cl-theta-input").forEach((inp) => {
    if (inp.value.trim() !== "") existingOverrides[inp.dataset.ticker] = inp.value;
  });

  const isEvenPlusIdx = $("clTemplate")?.value === "even_stocks_market_index";
  const enforceBeta01 = $("clRequireBeta01") ? $("clRequireBeta01").checked : false;
  const bench = $("benchmarkSelect")?.value || "SPY";

  const circuitTickers = [];
  const excludedBetaRows = [];
  state.tickers.forEach((t) => {
    const m = metricsMap[t];
    const b = m ? m.calculated_beta : null;
    if (enforceBeta01 && b != null && (b < 0 || b > 1)) {
      excludedBetaRows.push(`${t} (${Number(b).toFixed(3)})`);
    } else if (enforceBeta01 && m && b == null) {
      excludedBetaRows.push(`${t} (N/A)`);
    } else {
      circuitTickers.push(t);
    }
  });

  const n = circuitTickers.length;

  let rowsList = [];
  const mktRiseProb = Math.min(1, Math.max(0, parseFloat($("clMarketRiseProb")?.value || "0.60")));
  const mktThetaAuto = 2 * Math.asin(Math.sqrt(mktRiseProb));

  if (isEvenPlusIdx && n >= 2 && n % 2 === 0) {
    const mid = n / 2;
    for (let q = 0; q < n + 1; q++) {
      if (q === mid) {
        rowsList.push({
          q,
          ticker: bench,
          role: "market_index",
          beta: "N/A (No Beta)",
          price: "Index",
          autoHint: `Auto: ${mktThetaAuto.toFixed(4)} rad (p=${mktRiseProb.toFixed(2)})`,
        });
      } else {
        const sIdx = q < mid ? q : q - 1;
        const t = circuitTickers[sIdx];
        const m = metricsMap[t];
        const bVal = m && m.calculated_beta != null ? Number(m.calculated_beta) : null;
        const pVal = bVal != null ? Math.min(1, Math.max(0, 1 - bVal)) : null;
        const thAuto = pVal != null ? 2 * Math.asin(Math.sqrt(pVal)) : null;
        rowsList.push({
          q,
          ticker: t,
          role: "stock",
          beta: bVal != null ? bVal.toFixed(3) : "—",
          price: m ? `$${Number(m.latest_price).toFixed(2)}` : "—",
          autoHint: thAuto != null ? `Auto: ${thAuto.toFixed(4)} rad (p=${pVal.toFixed(2)})` : "Auto from Beta",
        });
      }
    }
  } else {
    rowsList = circuitTickers.map((t, i) => {
      const m = metricsMap[t];
      const bVal = m && m.calculated_beta != null ? Number(m.calculated_beta) : null;
      const pVal = bVal != null ? Math.min(1, Math.max(0, 1 - bVal)) : null;
      const thAuto = pVal != null ? 2 * Math.asin(Math.sqrt(pVal)) : null;
      return {
        q: i,
        ticker: t,
        role: "stock",
        beta: bVal != null ? bVal.toFixed(3) : "—",
        price: m ? `$${Number(m.latest_price).toFixed(2)}` : "—",
        autoHint: thAuto != null ? `Auto: ${thAuto.toFixed(4)} rad (p=${pVal.toFixed(2)})` : "Auto from Beta",
      };
    });
  }

  let warnRow = "";
  if (excludedBetaRows.length) {
    warnRow += `<tr><td colspan="5">
      <div class="alert alert-ok" style="margin:0">
        <strong>First Constraint (0 &le; Financial Beta &le; 1):</strong> Excluded from circuit (not taken or calculated): <span class="mono">${excludedBetaRows.join(", ")}</span>
      </div>
    </td></tr>`;
  }

  const runBtn = $("clRunBtn");
  if (isEvenPlusIdx && (n < 2 || n % 2 !== 0)) {
    if (runBtn) runBtn.disabled = true;
    warnRow += `<tr><td colspan="5">
      <div class="alert alert-warn" style="margin:0;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
        <span><strong>Even Eligible Stocks Required:</strong> Pick an even number of eligible stocks (2, 4, 6...) + 1 Market Index at position (n/2)+1. Currently <strong>${n}</strong> eligible stock(s) in [0, 1].</span>
        <span style="display:flex;gap:6px">
          <button type="button" class="btn btn-secondary btn-sm" onclick="clAdjustStockCount(1)">+ Add 1 Stock (Beta &le; 1)</button>
          ${state.tickers.length > 2 ? `<button type="button" class="btn btn-secondary btn-sm" onclick="clAdjustStockCount(-1)">- Remove Last</button>` : ""}
        </span>
      </div>
    </td></tr>`;
  } else if (n < 2) {
    if (runBtn) runBtn.disabled = true;
    warnRow += `<tr><td colspan="5"><div class="alert alert-err" style="margin:0">Need at least 2 stocks with Financial Beta in [0, 1] to build a circuit.</div></td></tr>`;
  } else if (runBtn) {
    runBtn.disabled = false;
  }

  tbody.innerHTML =
    warnRow +
    rowsList
      .map((r) => {
        const val = existingOverrides[r.ticker] || "";
        const posLabel = `q[${r.q}]` + (isEvenPlusIdx && r.role === "market_index" ? ` (Pos ${r.q + 1}/${n + 1})` : "");
        const roleTag = r.role === "market_index" ? ` <span class="badge badge-info">Market Index (p_rise &rarr; RY)</span>` : ` <span class="hint">(1 - Beta &rarr; RY)</span>`;
        return `<tr>
          <td class="mono">${posLabel}</td>
          <td class="mono"><strong>${r.ticker}</strong>${isEvenPlusIdx ? roleTag : ""}</td>
          <td class="mono">${r.beta}</td>
          <td class="mono">${r.price}</td>
          <td><input class="cl-theta-input" data-ticker="${r.ticker}" type="number" step="0.05" min="0" max="6.283" placeholder="${r.autoHint}" value="${val}" style="max-width:175px" /></td>
        </tr>`;
      })
      .join("");
}

window.clAdjustStockCount = async function (delta) {
  const enforceBeta01 = $("clRequireBeta01") ? $("clRequireBeta01").checked : false;
  if (delta < 0 && state.tickers.length > 2) {
    state.tickers.pop();
  } else if (delta > 0) {
    const candidate = (state.catalog || []).find(
      (s) =>
        s.status === "active" &&
        !state.tickers.includes(s.ticker) &&
        (!enforceBeta01 || (s.provider_beta != null && s.provider_beta >= 0 && s.provider_beta <= 1.0))
    );
    const fallbackPool = ["LLY", "PG", "XOM", "JNJ", "KO", "V", "BRK.B", "UNH", "NEE"];
    const nextTicker = candidate ? candidate.ticker : fallbackPool.find((t) => !state.tickers.includes(t));
    if (nextTicker) state.tickers.push(nextTicker);
  }
  renderSelectedChips();
  await refreshAnalytics();
  renderCircuitLabQubitTable();
};

$("requireBeta01")?.addEventListener("change", (e) => {
  if ($("clRequireBeta01")) $("clRequireBeta01").checked = e.target.checked;
  renderCircuitLabQubitTable();
});

$("clRequireBeta01")?.addEventListener("change", (e) => {
  if ($("requireBeta01")) $("requireBeta01").checked = e.target.checked;
  renderCircuitLabQubitTable();
});

$("clTemplate")?.addEventListener("change", (e) => {
  $("clCustomQasmWrap").classList.toggle("hidden", e.target.value !== "custom_qasm");
  renderCircuitLabQubitTable();
});

$("benchmarkSelect")?.addEventListener("change", (e) => {
  if ($("clMarketIndex")) $("clMarketIndex").value = e.target.value;
  renderCircuitLabQubitTable();
});

$("clMarketIndex")?.addEventListener("change", async (e) => {
  $("benchmarkSelect").value = e.target.value;
  await refreshAnalytics();
  renderCircuitLabQubitTable();
});

$("clMarketRiseProb")?.addEventListener("input", () => {
  renderCircuitLabQubitTable();
});

$("clLoadSampleQasmBtn")?.addEventListener("click", () => {
  $("clCustomQasm").value = SAMPLE_COMPOSER_QASM3;
});

$("clResetThetasBtn")?.addEventListener("click", () => {
  document.querySelectorAll(".cl-theta-input").forEach((inp) => {
    inp.value = "";
  });
});

function renderComposerSvg(container, numQubits, tickers, gates) {
  const cols = Math.max(4, Math.min(18, gates.length + 1));
  const rowH = 38;
  const colW = 68;
  const padL = 132;
  const w = padL + cols * colW + 30;
  const h = numQubits * rowH + 28;

  let wires = "";
  for (let q = 0; q < numQubits; q++) {
    const y = 24 + q * rowH;
    const lbl = tickers[q] ? `q[${q}] ${tickers[q]}` : `q[${q}]`;
    wires += `<text x="8" y="${y + 4}" fill="#cbd5e1" font-size="11" font-family="monospace">${lbl}</text>`;
    wires += `<line x1="${padL - 8}" y1="${y}" x2="${w - 14}" y2="${y}" stroke="#475569" stroke-width="1.5" />`;
  }

  // Greedy column layout per qubit wire
  const nextCol = new Array(numQubits).fill(0);
  let gateSvg = "";
  gates.slice(0, 36).forEach((g) => {
    const spanMin = Math.min(...g.qubits);
    const spanMax = Math.max(...g.qubits);
    let col = 0;
    for (let q = spanMin; q <= spanMax; q++) col = Math.max(col, nextCol[q]);
    for (let q = spanMin; q <= spanMax; q++) nextCol[q] = col + 1;
    const cx = padL + col * colW + 24;

    if (g.name === "CX" && g.qubits.length === 2) {
      const yCtrl = 24 + g.qubits[0] * rowH;
      const yTgt = 24 + g.qubits[1] * rowH;
      gateSvg += `<line x1="${cx}" y1="${yCtrl}" x2="${cx}" y2="${yTgt}" stroke="#3b82f6" stroke-width="2" />`;
      gateSvg += `<circle cx="${cx}" cy="${yCtrl}" r="4.5" fill="#3b82f6" />`;
      gateSvg += `<circle cx="${cx}" cy="${yTgt}" r="10" fill="#1e3a8a" stroke="#3b82f6" stroke-width="2" />`;
      gateSvg += `<line x1="${cx - 5}" y1="${yTgt}" x2="${cx + 5}" y2="${yTgt}" stroke="#fff" stroke-width="1.8" />`;
      gateSvg += `<line x1="${cx}" y1="${yTgt - 5}" x2="${cx}" y2="${yTgt + 5}" stroke="#fff" stroke-width="1.8" />`;
    } else if (g.qubits.length === 2) {
      const y0 = 24 + g.qubits[0] * rowH;
      const y1 = 24 + g.qubits[1] * rowH;
      gateSvg += `<line x1="${cx}" y1="${y0}" x2="${cx}" y2="${y1}" stroke="#14b8a6" stroke-width="2" />`;
      [y0, y1].forEach((yy) => {
        gateSvg += `<rect x="${cx - 22}" y="${yy - 13}" width="44" height="26" rx="4" fill="#0f766e" stroke="#2dd4bf" />`;
        gateSvg += `<text x="${cx}" y="${yy + 4}" text-anchor="middle" fill="#fff" font-size="9.5" font-family="monospace">${g.name}</text>`;
      });
    } else {
      const y = 24 + g.qubits[0] * rowH;
      const isRot = g.name.startsWith("R");
      const fill = isRot ? "#881337" : "#1d4ed8";
      const stroke = isRot ? "#fb7185" : "#60a5fa";
      const pTxt = g.params.length ? `(${g.params[0].toFixed(2)})` : "";
      gateSvg += `<rect x="${cx - 26}" y="${y - 14}" width="52" height="28" rx="4" fill="${fill}" stroke="${stroke}" />`;
      gateSvg += `<text x="${cx}" y="${pTxt ? y - 1 : y + 4}" text-anchor="middle" fill="#fff" font-size="10" font-weight="700" font-family="monospace">${g.name}</text>`;
      if (pTxt) {
        gateSvg += `<text x="${cx}" y="${y + 10}" text-anchor="middle" fill="#fecdd3" font-size="8.5" font-family="monospace">${pTxt}</text>`;
      }
    }
  });

  const maxColUsed = Math.max(4, ...nextCol);
  const svgW = padL + maxColUsed * colW + 24;
  container.innerHTML = `<svg width="${svgW}" height="${h}" viewBox="0 0 ${svgW} ${h}">${wires}${gateSvg}</svg>`;
}

$("clRunBtn")?.addEventListener("click", async () => {
  $("clStatusMsg").textContent = "Encoding Financial Beta into selected circuit and executing...";
  try {
    const customThetas = {};
    document.querySelectorAll(".cl-theta-input").forEach((inp) => {
      if (inp.value.trim() !== "") customThetas[inp.dataset.ticker] = parseFloat(inp.value);
    });
    const exactKVal = $("clExactK").value.trim() ? parseInt($("clExactK").value, 10) : null;
    const res = await api("/api/circuit-lab/run", {
      method: "POST",
      body: JSON.stringify({
        market_request: buildMarketRequest(),
        require_stock_beta_0_to_1: $("clRequireBeta01") ? $("clRequireBeta01").checked : false,
        circuit_template: $("clTemplate").value,
        beta_encoding_mode: $("clBetaMode").value,
        market_index_rise_prob: parseFloat($("clMarketRiseProb")?.value || "0.60"),
        target_financial_beta: parseFloat($("clTargetBeta").value || "1.0"),
        beta_scale: parseFloat($("clBetaScale").value || "0.6"),
        base_theta: parseFloat($("clBaseTheta").value || "1.2"),
        qaoa_gamma: parseFloat($("clQaoaGamma").value || "0.45"),
        qaoa_beta_angle: parseFloat($("clQaoaBeta").value || "0.55"),
        custom_thetas: customThetas,
        custom_qasm: $("clTemplate").value === "custom_qasm" ? $("clCustomQasm").value : null,
        inject_beta_layer_on_custom: $("clInjectBetaCustom").checked,
        risk_aversion_lambda: parseFloat($("riskLambda").value || "0.5"),
        exact_k: exactKVal,
        shots: parseInt($("clShots").value || "1024", 10),
        backend_target: $("clBackend").value,
        ibm_backend_name: $("ibmBackendSelect").value || null,
        allocation_method: $("allocMethod").value,
        capital_usd: parseFloat($("capitalUsd").value || "100000"),
        seed: parseInt($("solverSeed").value || "42", 10),
      }),
    });

    const exclNames = (res.excluded_by_beta_constraint || []).map((e) => e.ticker);
    const exclTxt = exclNames.length ? ` | Excluded (Beta not in [0,1]): ${exclNames.join(", ")}` : "";
    $("clStatusMsg").textContent = `Executed on ${res.backend_name} (${res.shots} shots, depth=${res.circuit_depth})${exclTxt}${res.ibm_job_id ? ` | IBM Job: ${res.ibm_job_id}` : ""}.`;
    $("clResultsArea").classList.remove("hidden");
    $("clDisclaimerBanner").textContent = `${res.disclaimer} (${res.encoding_formula})${exclTxt}`;

    renderComposerSvg($("clSvgCircuitBox"), res.qubit_count, res.qubit_labels || state.tickers, res.gates);

    // Populate computed RY angles into table placeholders so user sees exact encoded angles
    const encMap = Object.fromEntries(res.qubit_encodings.map((e) => [e.ticker, e]));
    document.querySelectorAll(".cl-theta-input").forEach((inp) => {
      const enc = encMap[inp.dataset.ticker];
      if (enc && !enc.is_overridden) inp.placeholder = `Auto: ${enc.theta_rad} rad`;
    });

    // Basis Probabilities Bar Chart (like IBM Composer bottom-left)
    const maxP = Math.max(...res.basis_probabilities.map((b) => b.probability), 0.01);
    $("clBasisProbChart").innerHTML = res.basis_probabilities
      .map((b) => {
        const wPct = (b.probability / maxP) * 100;
        const lbl = b.selected_tickers.length ? b.selected_tickers.join(", ") : "(cash / none)";
        return `<div style="display:grid;grid-template-columns:85px 1fr 140px;align-items:center;gap:8px;margin:5px 0;font-size:11.5px">
          <span class="mono"><strong>${b.basis_state}</strong></span>
          <div style="background:#0b111b;border-radius:4px;height:14px;overflow:hidden">
            <div style="width:${wPct}%;background:#3b82f6;height:100%"></div>
          </div>
          <span class="mono">${(b.probability * 100).toFixed(1)}% <span class="hint">(${lbl})</span></span>
        </div>`;
      })
      .join("");

    // Statevector Phase table (Q-sphere summary)
    $("clPhaseBody").innerHTML = (res.statevector_states || []).length
      ? res.statevector_states
          .map(
            (s) => `<tr>
          <td class="mono">${s.bitstring_tickers}</td>
          <td class="mono">${s.selected_tickers.join(", ") || "—"}</td>
          <td class="mono">${(s.probability * 100).toFixed(2)}%</td>
          <td class="mono">${s.amplitude_mag}</td>
          <td class="mono">${s.phase_deg}&deg;</td>
        </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="hint">Phase view shown for local simulator runs with &le; 10 qubits.</td></tr>`;

    // Stock Values & 1-Week Estimates
    $("clStockPredBody").innerHTML = res.stock_predictions
      .map(
        (sp) => `<tr>
        <td class="mono">q[${sp.qubit}]</td>
        <td class="mono"><strong>${sp.ticker}</strong></td>
        <td>${sp.sector}</td>
        <td class="mono">$${sp.latest_price.toFixed(2)}</td>
        <td class="mono">${sp.role === "market_index" ? "N/A (No Beta)" : (sp.financial_beta != null ? sp.financial_beta.toFixed(3) : "—")}</td>
        <td class="mono"><strong>${sp.prior_prob_p != null ? (sp.prior_prob_p * 100).toFixed(1) + "%" + (sp.role === "market_index" ? " (Index p)" : " (1-B)") : "—"}</strong></td>
        <td class="mono">${sp.ry_theta_rad}</td>
        <td class="mono"><strong>${(sp.quantum_selection_prob * 100).toFixed(1)}%</strong></td>
        <td class="mono">$${sp.est_5d_mid_price.toFixed(2)}</td>
        <td class="mono">$${sp.est_5d_band_low.toFixed(2)} &ndash; $${sp.est_5d_band_high.toFixed(2)}</td>
        <td class="mono">${fmtPct(sp.annualized_return)}</td>
        <td class="mono">${fmtPct(sp.annualized_volatility)}</td>
        <td class="mono">${fmtNum(sp.sharpe_ratio, 2)}</td>
      </tr>`
      )
      .join("");

    // Ranked Candidate Portfolios
    $("clPortfolioBody").innerHTML = res.ranked_portfolios
      .map(
        (c) => `<tr>
        <td class="mono"><strong>#${c.rank}</strong></td>
        <td class="mono">${c.bitstring}</td>
        <td class="mono"><strong>${c.selected_tickers.join(", ")}</strong></td>
        <td class="mono">${c.objective_score}</td>
        <td class="mono">${(c.measurement_frequency * 100).toFixed(1)}%</td>
        <td class="mono">${fmtNum(c.financial_beta, 3)}</td>
        <td class="mono">${fmtPct(c.expected_return)}</td>
        <td class="mono">${fmtNum(c.sharpe_ratio, 2)}</td>
        <td class="mono">${Object.entries(c.weights).map(([k, v]) => `${k}:${(v * 100).toFixed(0)}%`).join(" ")}</td>
      </tr>`
      )
      .join("");

    $("clQasmExportPre").textContent =
      `${res.circuit_diagram_text}\n\n// --- OpenQASM 3.0 ---\n${res.qasm3_export}\n\n// --- OpenQASM 2.0 ---\n${res.qasm2_export}`;
  } catch (err) {
    $("clStatusMsg").textContent = `Error: ${err.message}`;
  }
});

// Boot
(async function init() {
  await refreshCredentialStatus();
  await loadProjects();
  await searchCatalog("");
})();

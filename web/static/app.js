let teams = [];
let teamMap = {};
let performanceLoaded = false;
let importanceChart = null;

const homeSelect = document.getElementById("home-team");
const awaySelect = document.getElementById("away-team");
const predictBtn = document.getElementById("predict-btn");
const loadingEl = document.getElementById("loading");
const resultsEl = document.getElementById("results");

function buildApiCandidates(path) {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  const candidates = [
    cleanPath,
    `${window.location.origin}${cleanPath}`,
    `http://127.0.0.1:5002${cleanPath}`,
    `http://localhost:5002${cleanPath}`,
  ];
  return [...new Set(candidates)];
}

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

async function fetchJsonWithFallback(path, options = {}, validator = null) {
  const candidates = buildApiCandidates(path);
  let lastError = null;

  for (const url of candidates) {
    try {
      const res = await fetch(url, options);
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.error || `Request failed (${res.status})`);
      }
      if (validator && !validator(payload)) {
        throw new Error("Response format was not valid for this endpoint.");
      }
      return payload;
    } catch (error) {
      lastError = error;
    }
  }

  throw lastError || new Error("Network request failed.");
}

function setPerformanceStatus(message, isError = false) {
  const el = document.getElementById("performance-error");
  if (!el) return;
  el.textContent = message;
  el.style.color = isError ? "#ffb08c" : "#9edbff";
}

function setAccentColors(homeColor, awayColor) {
  const root = document.documentElement;
  root.style.setProperty("--home-color", homeColor || "#00c9d8");
  root.style.setProperty("--away-color", awayColor || "#6c7898");
  root.style.setProperty("--accent", homeColor || "#00c9d8");
}

function teamByAbbr(abbr) {
  return teamMap[abbr] || null;
}

function optionLabel(team) {
  return `${team.name} (${team.abbreviation})`;
}

function populateDropdown(selectEl) {
  selectEl.innerHTML = `<option value="">Select Team</option>`;
  teams.forEach((team) => {
    const option = document.createElement("option");
    option.value = team.abbreviation;
    option.textContent = optionLabel(team);
    selectEl.appendChild(option);
  });
}

function enforceDistinctSelection(changed, other) {
  if (changed.value && changed.value === other.value) {
    other.value = "";
  }
}

function updateSelectionStyling() {
  const homeTeam = teamByAbbr(homeSelect.value);
  const awayTeam = teamByAbbr(awaySelect.value);

  const homeColor = homeTeam ? homeTeam.primary_color : "#00c9d8";
  const awayColor = awayTeam ? awayTeam.primary_color : "#6c7898";
  setAccentColors(homeColor, awayColor);
}

function formatPercent(value) {
  return `${Math.round(value * 100)}%`;
}

function animateNumber(el, target, duration = 900) {
  const start = performance.now();

  function tick(now) {
    const progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    el.textContent = Math.round(target * eased);
    if (progress < 1) {
      requestAnimationFrame(tick);
    }
  }

  el.textContent = "0";
  requestAnimationFrame(tick);
}

function confidenceClass(confidence) {
  if (confidence === "HIGH") return "high";
  if (confidence === "LOW") return "low";
  return "medium";
}

function factorArrow(impact) {
  return impact === "positive" ? "↑" : "↓";
}

function availabilityScore(ctx) {
  if (!ctx) return 0;
  return (
    0.32 * Number(ctx.qb_availability_score || 0) +
    0.24 * Number(ctx.offense_health_score || 0) +
    0.24 * Number(ctx.defense_health_score || 0) +
    0.20 * Number(ctx.offensive_line_health_score || 0)
  );
}

function riskClass(risk) {
  const value = String(risk || "LOW").toUpperCase();
  if (value === "HIGH") return "risk-high";
  if (value === "MEDIUM") return "risk-medium";
  return "risk-low";
}

function renderInjuryList(el, absences) {
  el.innerHTML = "";
  if (!absences || absences.length === 0) {
    const li = document.createElement("li");
    li.className = "injury-item";
    li.innerHTML = `<div class="injury-main"><span>No major absences flagged</span><span class="risk-low">LOW</span></div>`;
    el.appendChild(li);
    return;
  }

  absences.slice(0, 5).forEach((item) => {
    const li = document.createElement("li");
    li.className = "injury-item";
    li.innerHTML = `
      <div class="injury-main">
        <span>${item.player} (${item.position})</span>
        <span class="${riskClass(item.risk)}">${item.risk}</span>
      </div>
      <div class="injury-sub">Status: ${item.status}</div>
    `;
    el.appendChild(li);
  });
}

function renderStarterList(el, starters) {
  el.innerHTML = "";
  if (!starters || starters.length === 0) {
    const li = document.createElement("li");
    li.className = "starter-item";
    li.innerHTML = `<span>No starter snapshot available</span>`;
    el.appendChild(li);
    return;
  }

  starters.slice(0, 10).forEach((starter) => {
    const li = document.createElement("li");
    li.className = "starter-item";
    li.innerHTML = `
      <span class="starter-pos">${starter.position}</span>
      <span>${starter.player}</span>
    `;
    el.appendChild(li);
  });
}

function renderWeeklyContext(payload) {
  const context = payload.weekly_context || {};
  const meta = context.meta || {};
  const homeCtx = context.home || {};
  const awayCtx = context.away || {};
  const roster = payload.roster_snapshot || {};
  const homeRoster = roster.home || {};
  const awayRoster = roster.away || {};

  const stamp = meta.updated_at ? String(meta.updated_at).replace("T", " ").slice(0, 16) : "Unknown";
  const metaText = `Week ${meta.week || "--"} ${meta.season || ""} | Updated ${stamp}`;

  document.getElementById("update-meta").textContent = metaText;
  document.getElementById("global-update-meta").textContent = metaText;

  const homeAvail = availabilityScore(homeCtx);
  const awayAvail = availabilityScore(awayCtx);
  document.getElementById("home-availability").textContent = homeAvail ? `${homeAvail.toFixed(1)}` : "--";
  document.getElementById("away-availability").textContent = awayAvail ? `${awayAvail.toFixed(1)}` : "--";

  const injuryGap = Number(awayCtx.injury_impact_score || 0) - Number(homeCtx.injury_impact_score || 0);
  const injuryGapLabel = injuryGap >= 0 ? `Home +${injuryGap.toFixed(1)}` : `Away +${Math.abs(injuryGap).toFixed(1)}`;
  document.getElementById("injury-gap").textContent = injuryGapLabel;

  document.getElementById("home-availability-title").textContent = payload.home_team;
  document.getElementById("away-availability-title").textContent = payload.away_team;
  renderInjuryList(document.getElementById("home-injury-list"), homeCtx.critical_absences || []);
  renderInjuryList(document.getElementById("away-injury-list"), awayCtx.critical_absences || []);
  document.getElementById("home-starters-title").textContent = `${payload.home_team} STARTERS`;
  document.getElementById("away-starters-title").textContent = `${payload.away_team} STARTERS`;
  renderStarterList(document.getElementById("home-starters-list"), homeRoster.starters || []);
  renderStarterList(document.getElementById("away-starters-list"), awayRoster.starters || []);
}

function renderPrediction(payload) {
  resultsEl.classList.remove("hidden");

  const homeTeam = teamByAbbr(payload.home_team);
  const awayTeam = teamByAbbr(payload.away_team);

  document.getElementById("analysis-summary").textContent = payload.analysis_summary || "";

  document.getElementById("home-prob-label").textContent = `${payload.home_team} ${formatPercent(payload.home_win_probability)}`;
  document.getElementById("away-prob-label").textContent = `${formatPercent(payload.away_win_probability)} ${payload.away_team}`;

  const homeFill = document.getElementById("home-prob-fill");
  const awayFill = document.getElementById("away-prob-fill");
  homeFill.style.width = "0%";
  awayFill.style.width = "0%";
  requestAnimationFrame(() => {
    homeFill.style.width = `${payload.home_win_probability * 100}%`;
    awayFill.style.width = `${payload.away_win_probability * 100}%`;
  });

  document.getElementById("home-score-tag").textContent = payload.home_team;
  document.getElementById("away-score-tag").textContent = payload.away_team;
  animateNumber(document.getElementById("home-score"), payload.predicted_home_score, 900);
  animateNumber(document.getElementById("away-score"), payload.predicted_away_score, 900);

  const badge = document.getElementById("confidence-badge");
  badge.textContent = `${payload.confidence} CONFIDENCE`;
  badge.className = `confidence-badge ${confidenceClass(payload.confidence)}`;

  const factorsWrap = document.getElementById("key-factors");
  factorsWrap.innerHTML = "";
  (payload.key_factors || []).forEach((factor, idx) => {
    const card = document.createElement("article");
    card.className = "factor-card";
    card.style.animationDelay = `${idx * 90}ms`;
    card.innerHTML = `
      <div class="factor-header">
        <span class="factor-title">${factor.factor}</span>
        <span class="factor-impact ${factor.impact}">${factorArrow(factor.impact)}</span>
      </div>
      <p class="factor-detail">${factor.detail}</p>
    `;
    factorsWrap.appendChild(card);
  });

  const homeWins = payload.head_to_head.home_wins;
  const awayWins = payload.head_to_head.away_wins;
  let leaderText = "Series tied";
  if (homeWins > awayWins) {
    leaderText = `${payload.home_team} leads ${homeWins}-${awayWins}`;
  } else if (awayWins > homeWins) {
    leaderText = `${payload.away_team} leads ${awayWins}-${homeWins}`;
  }
  document.getElementById("h2h-text").textContent = `Historical Matchup: ${leaderText}`;

  const h2hLast5 = document.getElementById("h2h-last5");
  h2hLast5.innerHTML = "";
  (payload.head_to_head.last_5 || []).forEach((winner, idx) => {
    const dot = document.createElement("div");
    dot.className = "h2h-pill";
    dot.style.animationDelay = `${idx * 80}ms`;
    const winnerTeam = teamByAbbr(winner);
    dot.style.background = winnerTeam ? winnerTeam.primary_color : "#303a50";
    dot.textContent = winner;
    h2hLast5.appendChild(dot);
  });

  renderWeeklyContext(payload);

  if (homeTeam && awayTeam) {
    setAccentColors(homeTeam.primary_color, awayTeam.primary_color);
  }
}

async function requestPrediction() {
  const home = homeSelect.value;
  const away = awaySelect.value;

  if (!home || !away) {
    window.alert("Choose both home and away teams.");
    return;
  }

  if (home === away) {
    window.alert("Home and away teams must be different.");
    return;
  }

  loadingEl.classList.remove("hidden");
  predictBtn.disabled = true;

  try {
    const payload = await fetchJsonWithFallback("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ home, away }),
    });
    renderPrediction(payload);
  } catch (error) {
    window.alert(error.message || "Prediction request failed.");
  } finally {
    loadingEl.classList.add("hidden");
    predictBtn.disabled = false;
  }
}

function renderModelComparison(models) {
  const tbody = document.getElementById("model-table-body");
  tbody.innerHTML = "";

  (Array.isArray(models) ? models : []).forEach((model) => {
    const acc = Number(model?.accuracy || 0);
    const roc = Number(model?.roc_auc || 0);
    const f1 = Number(model?.f1 || 0);
    const row = document.createElement("tr");
    if (model.selected) row.classList.add("selected");
    row.innerHTML = `
      <td>${model.model || "Unknown"}</td>
      <td>${(acc * 100).toFixed(1)}%</td>
      <td>${roc.toFixed(3)}</td>
      <td>${f1.toFixed(3)}</td>
    `;
    tbody.appendChild(row);
  });
}

function applyMatrixCell(elId, label, value, maxValue) {
  const el = document.getElementById(elId);
  const intensity = maxValue > 0 ? value / maxValue : 0;
  el.style.background = `rgba(0, 201, 216, ${0.12 + intensity * 0.46})`;
  el.innerHTML = `<span>${label}</span><strong>${value}</strong>`;
}

function renderConfusionMatrix(matrix) {
  const maxVal = Math.max(matrix.tp, matrix.fp, matrix.fn, matrix.tn, 1);
  applyMatrixCell("cell-tp", "True Positive", matrix.tp, maxVal);
  applyMatrixCell("cell-fp", "False Positive", matrix.fp, maxVal);
  applyMatrixCell("cell-fn", "False Negative", matrix.fn, maxVal);
  applyMatrixCell("cell-tn", "True Negative", matrix.tn, maxVal);
}

function renderFeatureChart(features) {
  if (typeof Chart === "undefined") {
    setPerformanceStatus("Chart.js did not load, so the feature chart is unavailable right now.", true);
    const canvas = document.getElementById("importance-chart");
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    }
    return;
  }

  const safeFeatures = Array.isArray(features) ? features : [];
  if (safeFeatures.length === 0) {
    setPerformanceStatus("Feature importance data is unavailable for this run.", true);
    return;
  }

  const labels = [...safeFeatures].reverse().map((item) => item.feature);
  const values = [...safeFeatures].reverse().map((item) => Number(item.importance || 0));

  const ctx = document.getElementById("importance-chart").getContext("2d");
  if (importanceChart) {
    importanceChart.destroy();
  }

  importanceChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Importance",
          data: values,
          borderWidth: 0,
          borderRadius: 8,
          backgroundColor: "rgba(0, 201, 216, 0.74)",
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
      },
      scales: {
        x: {
          grid: { color: "rgba(255,255,255,0.08)" },
          ticks: { color: "#d1dbf4" },
        },
        y: {
          grid: { display: false },
          ticks: { color: "#e5ecff", font: { size: 11 } },
        },
      },
    },
  });
}

function normalizePerformancePayload(payload) {
  if (isObject(payload) && isObject(payload.overview) && Array.isArray(payload.model_comparison)) {
    return payload;
  }

  // Fallback for legacy/training-metrics style payloads.
  if (isObject(payload) && isObject(payload.classification)) {
    const comparison = Object.entries(payload.classification).map(([model, block]) => {
      const test = isObject(block?.test) ? block.test : block;
      return {
        model,
        accuracy: Number(test?.accuracy || 0),
        roc_auc: Number(test?.roc_auc || 0),
        f1: Number(test?.f1 || 0),
        selected: model === payload.best_classifier,
      };
    });

    const selected = comparison.find((m) => m.selected) || comparison[0] || { accuracy: 0 };
    return {
      overview: {
        test_accuracy: Number(selected.accuracy || 0),
        train_games: Number(payload?.splits?.train_rows || 0),
        validation_games: Number(payload?.splits?.validation_rows || 0),
      },
      model_comparison: comparison,
      confusion_matrix: { tp: 0, fp: 0, tn: 0, fn: 0 },
      feature_importance: Array.isArray(payload.top_feature_importance) ? payload.top_feature_importance : [],
      regression: {
        mae: Number(payload?.regression?.mae || 0),
        rmse: Number(payload?.regression?.rmse || 0),
      },
    };
  }

  return null;
}

function renderPerformance(payload) {
  const normalized = normalizePerformancePayload(payload);
  if (!normalized) {
    throw new Error("Performance payload missing required fields.");
  }

  const overview = normalized.overview || {};
  const modelComparison = Array.isArray(normalized.model_comparison) ? normalized.model_comparison : [];
  const confusion = isObject(normalized.confusion_matrix) ? normalized.confusion_matrix : { tp: 0, fp: 0, tn: 0, fn: 0 };
  const regression = isObject(normalized.regression) ? normalized.regression : { mae: 0, rmse: 0 };

  const accuracy = Number(overview.test_accuracy || 0) * 100;
  document.getElementById("overview-accuracy").textContent = `${accuracy.toFixed(1)}% Accuracy on 2024 Season`;

  const games = Number(overview.train_games || 0) + Number(overview.validation_games || 0);
  document.getElementById("overview-context").textContent = `Trained on ${games.toLocaleString()} games across 2018-2023.`;

  renderModelComparison(modelComparison);
  renderConfusionMatrix(confusion);
  renderFeatureChart(normalized.feature_importance);

  document.getElementById("reg-mae").textContent = `Mean Absolute Error: ${Number(regression.mae || 0).toFixed(2)} points`;
  document.getElementById("reg-rmse").textContent = `RMSE: ${Number(regression.rmse || 0).toFixed(2)} points`;
  if (typeof Chart !== "undefined") {
    setPerformanceStatus("Model bench loaded.");
  }
}

async function loadPerformance() {
  if (performanceLoaded) return;

  try {
    setPerformanceStatus("Loading model bench data...");
    const payload = await fetchJsonWithFallback("/api/performance", {}, (value) => isObject(value));
    renderPerformance(payload);
    performanceLoaded = true;
  } catch (error) {
    setPerformanceStatus(error.message || "Unable to load performance metrics.", true);
  }
}

async function loadGlobalContextMeta() {
  try {
    const payload = await fetchJsonWithFallback("/api/context", {}, (value) => isObject(value));

    const meta = payload.meta || {};
    const stamp = meta.updated_at ? String(meta.updated_at).replace("T", " ").slice(0, 16) : "Unknown";
    const label = `Week ${meta.week || "--"} ${meta.season || ""} | Updated ${stamp}`;
    document.getElementById("global-update-meta").textContent = label;
    document.getElementById("update-meta").textContent = label;
  } catch (error) {
    // Keep default text if context is unavailable.
  }
}

function setupTabs() {
  const tabs = document.querySelectorAll(".tab-btn");
  const predictorView = document.getElementById("predictor-view");
  const performanceView = document.getElementById("performance-view");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((btn) => btn.classList.remove("active"));
      tab.classList.add("active");

      const target = tab.dataset.tab;
      predictorView.classList.toggle("active", target === "predictor");
      performanceView.classList.toggle("active", target === "performance");

      if (target === "performance") {
        loadPerformance();
      }
    });
  });
}

async function initTeams() {
  teams = await fetchJsonWithFallback("/api/teams", {}, (value) => Array.isArray(value));
  teams.sort((a, b) => a.name.localeCompare(b.name));

  teamMap = teams.reduce((acc, team) => {
    acc[team.abbreviation] = team;
    return acc;
  }, {});

  populateDropdown(homeSelect);
  populateDropdown(awaySelect);
}

async function init() {
  setupTabs();
  await initTeams();
  await loadGlobalContextMeta();
  updateSelectionStyling();

  homeSelect.addEventListener("change", () => {
    enforceDistinctSelection(homeSelect, awaySelect);
    updateSelectionStyling();
  });

  awaySelect.addEventListener("change", () => {
    enforceDistinctSelection(awaySelect, homeSelect);
    updateSelectionStyling();
  });

  predictBtn.addEventListener("click", requestPrediction);
}

init().catch((error) => {
  window.alert(error.message || "Failed to initialize app.");
});

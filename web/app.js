const state = {
  models: [],
  activeModel: null,
  device: "auto",
  evalReport: null,
  scanMode: "single",
  abortController: null,
  promptUndoStack: [],
  lastCandidates: [],
  probTimer: null,
  attnLayer: 0,
  attnHead: "mean",
  attnView: "single",
  selectedQueryPos: null,
  attnData: null,
  trainAbort: null,
  trainPoints: [],
  lastTrainedCkpt: null,
  evalLoaded: false,
  datasetLoaded: false,
};

const $ = (id) => document.getElementById(id);

function fmtNum(n) {
  return typeof n === "number" ? n.toLocaleString("en-US") : "—";
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showError(el, msg) {
  el.textContent = msg;
  el.hidden = !msg;
}

let toastTimer = null;
function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 2400);
}

/* Tabs */
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

function switchTab(target) {
  document.querySelectorAll(".tab").forEach((t) => {
    const isAct = t.dataset.tab === target;
    t.classList.toggle("active", isAct);
    t.setAttribute("aria-selected", String(isAct));
  });
  document.querySelectorAll(".panel-view").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${target}`);
  });
  if (target === "eval" && !state.evalLoaded) loadEvaluationDashboard();
  if (target === "attention" && !state.attnData && state.activeModel) runAttention();
  if (target === "playground" && state.activeModel) fetchNextTokens();
  if (target === "architecture" && !state.datasetLoaded) loadDataset();
}

/* Models */
async function loadModels(preferredName = null) {
  const res = await fetch("/api/models");
  const data = await res.json();
  state.models = (data.models || []).filter((m) => !m.error);
  state.device = data.device || "cpu";

  $("deviceLabel").textContent = data.device === "cuda"
    ? `${data.device_name}${data.bf16 ? " · bf16" : ""}`
    : "CPU mode";
  $("deviceDot").classList.add("ok");

  const sel = $("modelSelect");
  if (!state.models.length) {
    sel.innerHTML = `<option value="">No checkpoints found</option>`;
    showError($("scanError"), "No .pt checkpoints found in checkpoints/.");
    return;
  }

  sel.innerHTML = state.models
    .map((m) => {
      const tag = m.domain === "anomaly" ? "Log Anomaly" : "Shakespeare (2nd)";
      return `<option value="${escapeHtml(m.name)}">${escapeHtml(m.name)} · ${tag} (${(m.params / 1e6).toFixed(2)}M)</option>`;
    })
    .join("");

  const pickName = preferredName && state.models.some((m) => m.name === preferredName)
    ? preferredName
    : state.models[0].name;
  sel.value = pickName;
  selectModel(pickName);
}

$("modelSelect").addEventListener("change", (e) => {
  selectModel(e.target.value);
  toast(`Switched to ${e.target.value}`);
});

function selectModel(name) {
  const m = state.models.find((x) => x.name === name);
  if (!m) return;
  state.activeModel = m;
  state.attnLayer = 0;
  state.attnHead = "mean";
  state.attnData = null;
  state.selectedQueryPos = null;

  const badgeText = `${(m.params / 1e6).toFixed(2)}M · val ${m.best_val_loss != null ? m.best_val_loss.toFixed(4) : "n/a"}`;
  $("modelMetaBadge").textContent = badgeText;
  $("pgMetaBadge").textContent = m.domain === "anomaly" ? "Log Generator" : "Shakespeare";
  $("statContext").textContent = `${m.config.block_size} chars`;

  const topKInput = $("topKInput");
  topKInput.max = String(m.vocab_size || 66);
  if (Number(topKInput.value) > (m.vocab_size || 66)) {
    topKInput.value = String(m.vocab_size || 66);
    $("topKVal").textContent = topKInput.value;
  }

  renderAttnPills(m.config.n_layer || 1, m.config.n_head || 1);
  updateContextMeter();
  if ($("tab-playground").classList.contains("active")) scheduleNextTokens(20);
}

/* Anomaly Scanner */
$("scanSingleTab").addEventListener("click", () => setScanMode("single"));
$("scanBatchTab").addEventListener("click", () => setScanMode("batch"));

function setScanMode(mode) {
  state.scanMode = mode;
  $("scanSingleTab").classList.toggle("active", mode === "single");
  $("scanBatchTab").classList.toggle("active", mode === "batch");
  $("singleScanControls").hidden = mode !== "single";
  $("batchScanControls").hidden = mode !== "batch";
  $("singleResultArea").hidden = mode !== "single";
  $("batchResultArea").hidden = mode !== "batch";
  $("scanBtn").textContent = mode === "single" ? "Scan Log Line" : "Run Batch Scan";
}

$("thresholdModeSelect").addEventListener("change", () => {
  $("customThrWrap").hidden = $("thresholdModeSelect").value !== "custom";
  if (state.scanMode === "single" && $("logInput").value.trim()) runAnomalyScan();
});
$("scoreModeSelect").addEventListener("change", () => {
  if (state.scanMode === "single" && $("logInput").value.trim()) runAnomalyScan();
});

$("logInput").addEventListener("input", () => {
  $("logLenCounter").textContent = `${$("logInput").value.length} chars`;
});
$("logInput").addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runAnomalyScan();
  }
});

$("scanBtn").addEventListener("click", () => {
  if (state.scanMode === "single") runAnomalyScan();
  else runBatchScan();
});

$("clearScanBtn").addEventListener("click", () => {
  if (state.scanMode === "single") {
    $("logInput").value = "";
    $("logLenCounter").textContent = "0 chars";
  } else {
    $("batchLogInput").value = "";
  }
});

$("loadBatchSampleBtn").addEventListener("click", () => {
  const examples = state.evalReport?.demo_examples || [];
  if (!examples.length) return;
  $("batchLogInput").value = examples.map((e) => e.line).join("\n");
  toast(`Loaded ${examples.length} mixed held-out test logs!`);
});

async function loadInitialReport() {
  try {
    const res = await fetch("/api/anomaly/report");
    if (!res.ok) return;
    const data = await res.json();
    state.evalReport = data;
    renderExampleChips(data.demo_examples || []);
    // Auto-load & scan a compelling SQLi test example so the dashboard shines immediately.
    const starter = (data.demo_examples || []).find((e) => e.category === "sql_injection")
      || (data.demo_examples || [])[0];
    if (starter && !$("logInput").value.trim()) {
      $("logInput").value = starter.line;
      $("logLenCounter").textContent = `${starter.line.length} chars`;
      runAnomalyScan();
    }
  } catch {
    $("exampleChips").innerHTML = `<span class="card-sub">No evaluation report yet. Run evaluate.py.</span>`;
  }
}

function renderExampleChips(examples) {
  const wrap = $("exampleChips");
  if (!examples.length) {
    wrap.innerHTML = `<span class="card-sub">No demo examples found.</span>`;
    return;
  }
  wrap.innerHTML = "";
  examples.forEach((ex) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chip ${ex.label === 0 ? "normal-chip" : "attack-chip"}`;
    btn.textContent = ex.display;
    btn.title = `${ex.category} (label=${ex.label === 0 ? "normal" : "anomalous"})`;
    btn.addEventListener("click", () => {
      wrap.querySelectorAll(".chip").forEach((c) => c.classList.remove("active-chip"));
      btn.classList.add("active-chip");
      $("logInput").value = ex.line;
      $("logLenCounter").textContent = `${ex.line.length} chars`;
      setScanMode("single");
      runAnomalyScan();
    });
    wrap.appendChild(btn);
  });
}

async function runAnomalyScan() {
  showError($("scanError"), "");
  const line = $("logInput").value;
  if (!line.trim()) {
    showError($("scanError"), "Paste a log line or click a test example.");
    return;
  }
  $("scanBtn").disabled = true;
  try {
    const res = await fetch("/api/anomaly/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        log_line: line,
        checkpoint: state.activeModel?.name || "",
        score_mode: $("scoreModeSelect").value,
        threshold_mode: $("thresholdModeSelect").value,
        custom_threshold: $("thresholdModeSelect").value === "custom" ? Number($("customThrInput").value) : null,
        device: state.device,
      }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || "Scan failed.");
    renderScanResult(d);
  } catch (err) {
    showError($("scanError"), err.message || String(err));
  } finally {
    $("scanBtn").disabled = false;
  }
}

function renderScanResult(d) {
  const isAnom = d.verdict === "ANOMALOUS";
  const card = $("verdictCard");
  card.classList.remove("normal", "anomalous");
  card.classList.add(isAnom ? "anomalous" : "normal");

  const vBadge = $("verdictBadge");
  vBadge.className = `verdict-pill ${isAnom ? "anomalous" : "normal"}`;
  vBadge.textContent = isAnom ? "ANOMALOUS" : "NORMAL";

  const sev = $("severityBadge");
  sev.hidden = false;
  sev.className = `severity-pill ${d.severity.toLowerCase()}`;
  sev.textContent = `Severity: ${d.severity}`;

  const oov = $("oovBadge");
  oov.hidden = d.oov_count === 0;
  oov.textContent = `${d.oov_count} OOV (${d.oov_chars.slice(0, 6).join(" ")})`;

  if (!d.is_log_model) {
    $("verdictTitle").textContent = "Scored with non-log model (secondary checkpoint)";
    $("verdictSub").textContent = `Switch the header dropdown back to logs_gpt.pt for calibrated server log anomaly detection.`;
  } else if (isAnom) {
    $("verdictTitle").textContent = `Flagged as ${d.severity.toLowerCase()}-surprise anomaly`;
    $("verdictSub").textContent = `Score ${d.active_score.toFixed(3)} exceeds ${d.threshold_mode} threshold (${d.threshold.toFixed(3)}) — ${d.chars_scored} tokens evaluated.`;
  } else {
    $("verdictTitle").textContent = "Matches normal production traffic profile";
    $("verdictSub").textContent = `Score ${d.active_score.toFixed(3)} is below ${d.threshold_mode} threshold (${d.threshold.toFixed(3)}) — ${d.chars_scored} tokens evaluated.`;
  }

  $("scanActiveScore").textContent = `${d.active_score.toFixed(2)} / ${d.threshold.toFixed(2)}`;
  $("scanPpl").textContent = d.perplexity >= 1000 ? d.perplexity.toExponential(2) : d.perplexity.toFixed(2);
  $("scanPeakNll").textContent = `${d.max_nll.toFixed(2)} / ${d.p95_nll.toFixed(2)}`;
  $("scanEosNll").textContent = `${d.eos_nll.toFixed(2)} nats`;
  $("scanLatency").textContent = `${d.latency_ms.toFixed(1)} ms`;

  // Bigram baseline comparison strip
  if (d.bigram) {
    $("bigramStrip").hidden = false;
    const bv = $("bigramVerdict");
    bv.textContent = d.bigram.verdict;
    bv.className = d.bigram.verdict === "ANOMALOUS" ? "anom" : "norm";
    $("bigramStats").textContent = `PPL ${d.bigram.perplexity.toFixed(2)} · NLL ${d.bigram.mean_nll.toFixed(3)} (thr ${d.bigram.threshold.toFixed(3)})`;
  } else {
    $("bigramStrip").hidden = true;
  }

  renderGauge($("pplGauge"), d.gauge, isAnom, d.score_mode);
  renderCharHeatmap(d.per_char || []);
  renderAnomalousSpans(d.top_anomalous_spans || []);
}

function renderGauge(wrap, g, isAnom, scoreMode) {
  const min = g.min;
  const max = Math.max(g.max, min + 0.5);
  const clamp = (v) => Math.max(min, Math.min(max, v));
  const frac = (v) => (clamp(v) - min) / (max - min);
  const angleFor = (v) => Math.PI * (1 - frac(v)); // PI (left) -> 0 (right)

  const cx = 110, cy = 104, r = 82;
  const pt = (ang, rad = r) => [cx + rad * Math.cos(ang), cy - rad * Math.sin(ang)];
  const arcPath = (a0, a1) => {
    const [x0, y0] = pt(a0);
    const [x1, y1] = pt(a1);
    return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
  };

  const thrAng = angleFor(g.threshold);
  const valAng = angleFor(g.value);
  const [tx0, ty0] = pt(thrAng, r - 11);
  const [tx1, ty1] = pt(thrAng, r + 11);
  const [nx, ny] = pt(valAng, r - 16);
  const activeColor = isAnom ? "#f87171" : "#6ee7b7";
  const label = scoreMode === "gpt_hybrid" ? "Hybrid Z-Score" : scoreMode === "gpt_p95_nll" ? "P95 Char NLL" : "Mean NLL";

  wrap.innerHTML = `<svg viewBox="0 0 220 124" role="img" aria-label="Anomaly score gauge">
    <path d="${arcPath(Math.PI, 0)}" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="14" stroke-linecap="round"/>
    <path d="${arcPath(Math.PI, thrAng)}" fill="none" stroke="rgba(110,231,183,0.45)" stroke-width="14" stroke-linecap="round"/>
    <path d="${arcPath(thrAng, 0)}" fill="none" stroke="rgba(248,113,113,0.45)" stroke-width="14" stroke-linecap="round"/>
    <line x1="${tx0.toFixed(1)}" y1="${ty0.toFixed(1)}" x2="${tx1.toFixed(1)}" y2="${ty1.toFixed(1)}" stroke="#fbbf24" stroke-width="2.5"/>
    <line x1="${cx}" y1="${cy}" x2="${nx.toFixed(1)}" y2="${ny.toFixed(1)}" stroke="${activeColor}" stroke-width="3" stroke-linecap="round"/>
    <circle cx="${cx}" cy="${cy}" r="5.5" fill="${activeColor}"/>
    <text x="${cx}" y="${cy - 24}" text-anchor="middle" fill="${activeColor}" font-family="monospace" font-size="18" font-weight="700">${g.value.toFixed(2)}</text>
    <text x="${cx}" y="119" text-anchor="middle" fill="#8f98ab" font-family="sans-serif" font-size="10">${label} · Thr ${g.threshold.toFixed(2)}</text>
  </svg>`;
}

function surpriseColor(norm, isOov) {
  if (isOov) return { bg: "rgba(244, 114, 182, 0.36)", fg: "#fdf2f8" };
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.25) return { bg: `rgba(110, 231, 183, ${0.06 + t * 0.2})`, fg: "#b8c7dc" };
  if (t < 0.55) {
    const f = (t - 0.25) / 0.3;
    return { bg: `rgba(251, 191, 36, ${0.18 + f * 0.35})`, fg: "#fef3c7" };
  }
  const f = (t - 0.55) / 0.45;
  return { bg: `rgba(239, 68, 68, ${0.42 + f * 0.48})`, fg: "#fff" };
}

function renderCharHeatmap(chars) {
  const wrap = $("charHeatmap");
  wrap.innerHTML = "";
  const frag = document.createDocumentFragment();
  chars.forEach((c) => {
    const tile = document.createElement("span");
    const col = surpriseColor(c.surprise_norm, c.is_oov);
    tile.className = `char-tile${c.is_oov ? " oov" : ""}`;
    tile.style.background = col.bg;
    tile.style.color = col.fg;
    tile.textContent = c.display === "␣" ? " " : c.display;
    tile.style.whiteSpace = "pre";
    tile.addEventListener("mouseenter", () => {
      const oovTag = c.is_oov ? " · [UNSEEN <UNK>]" : "";
      $("charHoverReadout").innerHTML =
        `pos <strong>${c.index}</strong> · char <code>"${escapeHtml(c.display)}"</code> · ` +
        `NLL <strong>${c.nll.toFixed(3)} nats</strong> · P(char) <strong>${(c.prob * 100).toFixed(2)}%</strong> · ` +
        `local PPL <strong>${c.ppl.toFixed(1)}</strong> · expected <code>"${escapeHtml(c.expected_display)}"</code>${oovTag}`;
    });
    frag.appendChild(tile);
  });
  wrap.appendChild(frag);
}

function renderAnomalousSpans(spans) {
  const wrap = $("spansWrap");
  if (!spans.length) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  $("spansList").innerHTML = spans
    .map((s) => `<span class="span-chip" title="pos ${s.start}..${s.end} · mean NLL ${s.mean_nll}">${escapeHtml(s.text)}<strong>${s.peak_nll.toFixed(1)}</strong></span>`)
    .join("");
}

async function runBatchScan() {
  showError($("scanError"), "");
  const raw = $("batchLogInput").value;
  if (!raw.trim()) {
    showError($("scanError"), "Paste one or more log lines to batch scan.");
    return;
  }
  $("scanBtn").disabled = true;
  try {
    const res = await fetch("/api/anomaly/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        logs: raw,
        checkpoint: state.activeModel?.name || "",
        score_mode: $("scoreModeSelect").value,
        threshold_mode: $("thresholdModeSelect").value,
        custom_threshold: $("thresholdModeSelect").value === "custom" ? Number($("customThrInput").value) : null,
        device: state.device,
      }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || "Batch scan failed.");
    const s = d.summary;
    $("batchSummaryBadge").textContent = `${s.flagged_pct}% flagged · thr ${d.threshold.toFixed(3)}`;
    $("batchTotal").textContent = String(s.total);
    $("batchAnom").textContent = String(s.anomalous_count);
    $("batchNorm").textContent = String(s.normal_count);
    $("batchLatency").textContent = `${s.avg_latency_ms.toFixed(1)} ms`;

    const body = $("batchTableBody");
    body.innerHTML = "";
    d.results.forEach((r) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      const badgeCls = r.verdict === "ANOMALOUS" ? "danger-text" : "accent-text";
      tr.innerHTML = `
        <td>${r.line_no}</td>
        <td class="${badgeCls}"><strong>${r.verdict}</strong></td>
        <td>${r.active_score.toFixed(3)}</td>
        <td>${r.perplexity.toFixed(2)}</td>
        <td>${r.p95_nll.toFixed(2)}</td>
        <td>${r.oov_count}</td>
        <td class="log-preview-cell" title="${escapeHtml(r.line)}">${escapeHtml(r.line)}</td>
      `;
      tr.addEventListener("click", () => {
        $("logInput").value = r.line;
        $("logLenCounter").textContent = `${r.line.length} chars`;
        setScanMode("single");
        runAnomalyScan();
      });
      body.appendChild(tr);
    });
  } catch (err) {
    showError($("scanError"), err.message || String(err));
  } finally {
    $("scanBtn").disabled = false;
  }
}

/* Evaluation & Benchmarks Tab */
$("evalScorerSelect").addEventListener("change", renderEvalDashboard);
$("evalThresholdSelect").addEventListener("change", renderEvalDashboard);

async function loadEvaluationDashboard() {
  const [evalRes, histRes] = await Promise.all([
    fetch("/api/anomaly/report"),
    fetch("/api/history"),
  ]);
  if (evalRes.ok) state.evalReport = await evalRes.json();
  const histData = await histRes.json();
  state.evalLoaded = true;

  if (state.evalReport) {
    renderEvalDashboard();
    renderComparisonTable(state.evalReport);
  } else {
    $("evalProtocolText").textContent = "Run evaluate.py to generate checkpoints/logs_eval.json.";
  }

  // Filter to log anomaly training runs first so loss curve focuses on log detector
  const logRuns = (histData.runs || []).filter((r) => r.domain === "anomaly");
  renderSvgLossChart($("lossChartWrap"), $("chartLegend"), logRuns.length ? logRuns : (histData.runs || []), 280);
}

function renderEvalDashboard() {
  const rep = state.evalReport;
  if (!rep) return;
  const scKey = $("evalScorerSelect").value;
  const thrKey = $("evalThresholdSelect").value;
  const sc = rep.scorers[scKey];
  if (!sc) return;
  const m = sc.metrics_by_threshold[thrKey] || sc.default_metrics;

  $("evalProtocolText").textContent =
    `Val normal: ${fmtNum(rep.dataset.val_normal_lines)} lines (threshold calibration only) · ` +
    `Held-out test: ${fmtNum(rep.dataset.test_normal_lines)} normal + ${fmtNum(rep.dataset.test_anomaly_lines)} anomalous across 7 categories. ` +
    `GPT (${(rep.gpt_params / 1e6).toFixed(2)}M params, val loss ${rep.gpt_best_val_loss?.toFixed(4)}) vs Bigram (${fmtNum(rep.bigram_params)} params, val loss ${rep.bigram_best_val_loss?.toFixed(4)}).`;

  $("evalRocAuc").textContent = sc.roc_auc.toFixed(4);
  $("evalPrAucNote").textContent = `PR-AUC: ${sc.pr_auc.toFixed(4)}`;
  $("evalF1").textContent = m.f1.toFixed(4);
  $("evalThrNote").textContent = `Threshold: ${m.threshold.toFixed(3)} (${thrKey})`;
  $("evalPrecision").textContent = `${(m.precision * 100).toFixed(1)}%`;
  $("evalRecall").textContent = `${(m.recall * 100).toFixed(1)}%`;
  $("evalOracleNote").textContent = `Oracle F1 ref: ${sc.oracle_f1_ref.f1.toFixed(4)}`;
  $("evalFpr").textContent = `${(m.fpr * 100).toFixed(2)}%`;
  $("evalAccuracyNote").textContent = `Accuracy: ${(m.accuracy * 100).toFixed(1)}%`;

  renderRocSvg($("rocChartWrap"), $("rocLegend"), rep.scorers, scKey, m);
  renderConfusionMatrix($("confusionMatrix"), m, sc.label, thrKey);
  renderHistogramSvg($("histChartWrap"), sc.histogram, m.threshold, sc.label);
  renderCategoryBreakdown($("categoryBreakdown"), sc.category_breakdown || []);

  const pr = rep.ppl_reference;
  $("pplCompareStrip").innerHTML = `
    <div>GPT median PPL<br><strong>Normal ${pr.gpt_test_normal_median_ppl.toFixed(2)}</strong> vs <strong>Anomaly ${pr.gpt_test_anomaly_median_ppl.toFixed(2)}</strong></div>
    <div>Bigram median PPL<br><strong>Normal ${pr.bigram_test_normal_median_ppl.toFixed(2)}</strong> vs <strong>Anomaly ${pr.bigram_test_anomaly_median_ppl.toFixed(2)}</strong></div>
  `;
}

function renderConfusionMatrix(wrap, m, label, thrKey) {
  const totalN = Math.max(m.tn + m.fp, 1);
  const totalP = Math.max(m.tp + m.fn, 1);
  $("cmSub").textContent = `${label} · ${thrKey} (thr=${m.threshold.toFixed(3)})`;
  wrap.innerHTML = `
    <div></div>
    <div class="cm-axis">Pred Normal</div>
    <div class="cm-axis">Pred Anomaly</div>
    <div class="cm-axis">Actual<br>Normal</div>
    <div class="cm-cell cm-tn"><strong>${m.tn}</strong><span>TN (${(100 * m.tn / totalN).toFixed(1)}%)</span></div>
    <div class="cm-cell cm-fp"><strong>${m.fp}</strong><span>FP (${(100 * m.fp / totalN).toFixed(1)}%)</span></div>
    <div class="cm-axis">Actual<br>Anomaly</div>
    <div class="cm-cell cm-fn"><strong>${m.fn}</strong><span>FN (${(100 * m.fn / totalP).toFixed(1)}%)</span></div>
    <div class="cm-cell cm-tp"><strong>${m.tp}</strong><span>TP (${(100 * m.tp / totalP).toFixed(1)}%)</span></div>
  `;
}

function renderRocSvg(wrap, legend, scorers, activeKey, activeMetrics) {
  const specs = [
    { key: "gpt_hybrid", name: "GPT Hybrid", color: "#6ee7b7" },
    { key: "gpt_mean_nll", name: "GPT Mean NLL", color: "#818cf8" },
    { key: "gpt_p95_nll", name: "GPT P95", color: "#fbbf24" },
    { key: "bigram_mean_nll", name: "Bigram", color: "#f87171" },
  ].filter((s) => scorers[s.key]);

  legend.innerHTML = specs
    .map((s) => `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${s.name} (${scorers[s.key].roc_auc.toFixed(3)})</span>`)
    .join("");

  const W = 460, H = 260, pL = 44, pR = 16, pT = 14, pB = 38;
  const sx = (x) => pL + x * (W - pL - pR);
  const sy = (y) => pT + (1 - y) * (H - pT - pB);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = i / 4;
    grid += `<line x1="${pL}" y1="${sy(v)}" x2="${W - pR}" y2="${sy(v)}" stroke="rgba(255,255,255,0.06)"/>`;
    grid += `<line x1="${sx(v)}" y1="${pT}" x2="${sx(v)}" y2="${H - pB}" stroke="rgba(255,255,255,0.04)"/>`;
    grid += `<text x="${pL - 7}" y="${sy(v) + 4}" text-anchor="end" fill="#646f85" font-size="10" font-family="monospace">${v.toFixed(2)}</text>`;
    grid += `<text x="${sx(v)}" y="${H - 20}" text-anchor="middle" fill="#646f85" font-size="10" font-family="monospace">${v.toFixed(2)}</text>`;
  }

  const curves = specs.map((s) => {
    const pts = scorers[s.key].roc_curve || [];
    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`).join(" ");
    const w = s.key === activeKey ? 2.8 : 1.7;
    const op = s.key === activeKey ? 1 : 0.6;
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${w}" opacity="${op}"/>`;
  }).join("");

  const opDot = `<circle cx="${sx(activeMetrics.fpr).toFixed(1)}" cy="${sy(activeMetrics.recall).toFixed(1)}" r="5" fill="#fff" stroke="#0a0c11" stroke-width="2"/>`;

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="ROC curve comparing GPT vs Bigram">
    ${grid}
    <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="rgba(255,255,255,0.2)" stroke-dasharray="4,4"/>
    ${curves}
    ${opDot}
    <text x="${W / 2}" y="${H - 4}" text-anchor="middle" fill="#8f98ab" font-size="10">False Positive Rate</text>
    <text x="12" y="${H / 2}" transform="rotate(-90 12 ${H / 2})" text-anchor="middle" fill="#8f98ab" font-size="10">True Positive Rate</text>
  </svg>`;
}

function renderHistogramSvg(wrap, hist, thr, label) {
  if (!hist || !hist.edges?.length) return;
  const maxC = Math.max(...hist.normal, ...hist.anomaly, 1);
  const edges = hist.edges;
  const nBins = hist.normal.length;
  const minX = edges[0], maxX = edges[edges.length - 1];
  const W = 460, H = 250, pL = 38, pR = 14, pT = 16, pB = 38;
  const plotW = W - pL - pR, plotH = H - pT - pB;
  const barW = plotW / nBins;
  const sx = (v) => pL + ((Math.max(minX, Math.min(maxX, v)) - minX) / Math.max(maxX - minX, 1e-6)) * plotW;

  let bars = "";
  for (let i = 0; i < nBins; i++) {
    const x = pL + i * barW;
    const nh = (hist.normal[i] / maxC) * plotH;
    const ah = (hist.anomaly[i] / maxC) * plotH;
    bars += `<rect x="${x.toFixed(1)}" y="${(pT + plotH - nh).toFixed(1)}" width="${Math.max(1, barW - 1).toFixed(1)}" height="${nh.toFixed(1)}" fill="rgba(110,231,183,0.58)"/>`;
    bars += `<rect x="${x.toFixed(1)}" y="${(pT + plotH - ah).toFixed(1)}" width="${Math.max(1, barW - 1).toFixed(1)}" height="${ah.toFixed(1)}" fill="rgba(248,113,113,0.56)"/>`;
  }

  const thrX = sx(thr);
  let ticks = "";
  for (let i = 0; i <= 4; i++) {
    const v = minX + ((maxX - minX) * i) / 4;
    ticks += `<text x="${sx(v).toFixed(1)}" y="${H - 18}" text-anchor="middle" fill="#646f85" font-size="10" font-family="monospace">${v.toFixed(1)}</text>`;
  }

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Score distribution histogram">
    ${bars}
    <line x1="${thrX.toFixed(1)}" y1="${pT}" x2="${thrX.toFixed(1)}" y2="${H - pB}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="4,3"/>
    <text x="${Math.min(W - 44, Math.max(pL + 4, thrX + 4)).toFixed(1)}" y="${pT + 12}" fill="#fbbf24" font-size="10" font-family="monospace">thr ${thr.toFixed(2)}</text>
    ${ticks}
    <text x="${W / 2}" y="${H - 3}" text-anchor="middle" fill="#8f98ab" font-size="10">${escapeHtml(label)} Score (outliers clipped at ${hist.clipped_above})</text>
  </svg>`;
}

function renderCategoryBreakdown(wrap, rows) {
  wrap.innerHTML = rows
    .map((r) => {
      const pct = r.rate * 100;
      const cls = r.is_normal ? "fpr-bar" : (pct >= 90 ? "recall-good" : pct >= 70 ? "recall-mid" : "recall-low");
      const tag = r.is_normal ? "FPR" : "Rec";
      return `<div class="cat-row">
        <span class="cat-name" title="${escapeHtml(r.category)}">${escapeHtml(r.category)}</span>
        <span class="cat-track"><span class="cat-fill ${cls}" style="width:${Math.max(pct, 1.5)}%"></span></span>
        <span class="cat-meta">${tag} ${pct.toFixed(1)}%</span>
      </div>`;
    })
    .join("");
}

function renderComparisonTable(rep) {
  const order = ["gpt_hybrid", "gpt_mean_nll", "gpt_p95_nll", "bigram_mean_nll"];
  $("comparisonTableBody").innerHTML = order
    .filter((k) => rep.scorers[k])
    .map((k, idx) => {
      const s = rep.scorers[k];
      const m = s.default_metrics;
      const cls = idx === 0 ? ` class="highlight-row"` : "";
      return `<tr${cls}>
        <td>${escapeHtml(s.label)}</td>
        <td>${s.roc_auc.toFixed(4)}</td>
        <td>${s.pr_auc.toFixed(4)}</td>
        <td>${(m.precision * 100).toFixed(1)}%</td>
        <td>${(m.recall * 100).toFixed(1)}%</td>
        <td>${m.f1.toFixed(4)}</td>
        <td>${(m.fpr * 100).toFixed(2)}%</td>
        <td>${m.threshold.toFixed(3)}</td>
        <td>${s.oracle_f1_ref.f1.toFixed(4)}</td>
      </tr>`;
    })
    .join("");
}

/* Attention Lab */
$("viewSingleBtn").addEventListener("click", () => {
  state.attnView = "single";
  $("viewSingleBtn").classList.add("active");
  $("viewGridBtn").classList.remove("active");
  $("singleHeatmapWrap").hidden = false;
  $("allHeadsGrid").hidden = true;
  $("headSelectorWrap").hidden = false;
  if (state.attnData) renderHeatmap(state.attnData);
});
$("viewGridBtn").addEventListener("click", () => {
  state.attnView = "grid";
  $("viewGridBtn").classList.add("active");
  $("viewSingleBtn").classList.remove("active");
  $("singleHeatmapWrap").hidden = true;
  $("allHeadsGrid").hidden = false;
  $("headSelectorWrap").hidden = true;
  runAttention();
});

function renderAttnPills(nLayer, nHead) {
  const layerWrap = $("layerPills");
  layerWrap.innerHTML = Array.from({ length: nLayer }, (_, i) =>
    `<button type="button" class="pill${i === state.attnLayer ? " active" : ""}" data-layer="${i}">L${i}</button>`
  ).join("");
  layerWrap.querySelectorAll(".pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.attnLayer = Number(b.dataset.layer);
      renderAttnPills(nLayer, nHead);
      runAttention();
    });
  });

  const headWrap = $("headPills");
  const heads = ["mean", ...Array.from({ length: nHead }, (_, i) => i)];
  headWrap.innerHTML = heads
    .map((h) => `<button type="button" class="pill${String(state.attnHead) === String(h) ? " active" : ""}" data-head="${h}">${h === "mean" ? "Mean" : `H${h}`}</button>`)
    .join("");
  headWrap.querySelectorAll(".pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.attnHead = b.dataset.head === "mean" ? "mean" : Number(b.dataset.head);
      renderAttnPills(nLayer, nHead);
      runAttention();
    });
  });
}

$("attnRunBtn").addEventListener("click", runAttention);
$("attnValuesToggle").addEventListener("change", () => {
  if (state.attnData && state.attnView === "single") renderHeatmap(state.attnData);
});
$("attnTextInput").addEventListener("keydown", (e) => { if (e.key === "Enter") runAttention(); });

async function runAttention() {
  if (!state.activeModel) return;
  showError($("attnError"), "");
  try {
    const res = await fetch("/api/attention", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        checkpoint: state.activeModel.name,
        text: $("attnTextInput").value,
        layer: state.attnLayer,
        head: state.attnHead,
        include_all_heads: state.attnView === "grid",
        device: state.device,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Attention request failed.");
    state.attnData = data;
    $("causalPosInput").max = String(Math.max(1, data.tokens.length - 1));
    renderTokenStrip(data);
    if (state.attnView === "grid" && data.all_heads) renderAllHeadsGrid(data);
    else renderHeatmap(data);
    if (state.selectedQueryPos != null && state.selectedQueryPos < data.tokens.length) renderTokenFlow(data, state.selectedQueryPos);
    else $("tokenFlowCard").hidden = true;
  } catch (err) {
    showError($("attnError"), err.message || String(err));
  }
}

function renderTokenStrip(data) {
  const strip = $("tokenStrip");
  strip.innerHTML = "";
  data.tokens.forEach((tok, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `tok-btn${state.selectedQueryPos === i ? " selected" : ""}`;
    b.textContent = `${i}:${tok}`;
    b.addEventListener("click", () => {
      state.selectedQueryPos = i;
      renderTokenStrip(data);
      renderTokenFlow(data, i);
      if (state.attnView === "single") renderHeatmap(data);
    });
    strip.appendChild(b);
  });
}

function renderTokenFlow(data, qPos) {
  const ranked = (data.matrix[qPos] || [])
    .slice(0, qPos + 1)
    .map((w, k) => ({ k, tok: data.tokens[k], w }))
    .sort((a, b) => b.w - a.w)
    .slice(0, 6);
  $("tokenFlowCard").hidden = false;
  $("flowTitle").innerHTML = `Top attended past tokens for <code>[${qPos} "${escapeHtml(data.tokens[qPos])}"]</code> (Layer ${data.layer}, Head ${data.head})`;
  $("flowSummary").textContent = ranked[0] ? `Strongest: [${ranked[0].k} "${ranked[0].tok}"] (${(ranked[0].w * 100).toFixed(1)}%)` : "";
  $("flowBars").innerHTML = ranked.map((r) => `<span class="flow-chip"><span>[${r.k} "${escapeHtml(r.tok)}"]</span><strong>${(r.w * 100).toFixed(1)}%</strong></span>`).join("");
}

function weightColor(w) {
  const t = Math.max(0, Math.min(1, w));
  const stops = [[0, [19, 24, 38]], [0.25, [55, 48, 163]], [0.55, [99, 102, 241]], [0.8, [20, 184, 166]], [1, [110, 231, 183]]];
  for (let i = 0; i < stops.length - 1; i++) {
    const [a, ca] = stops[i], [b, cb] = stops[i + 1];
    if (t >= a && t <= b) {
      const f = (t - a) / (b - a);
      return `rgb(${Math.round(ca[0] + (cb[0] - ca[0]) * f)},${Math.round(ca[1] + (cb[1] - ca[1]) * f)},${Math.round(ca[2] + (cb[2] - ca[2]) * f)})`;
    }
  }
  return "rgb(110,231,183)";
}

function renderHeatmap(data) {
  const { tokens, matrix } = data;
  const showVals = $("attnValuesToggle").checked && tokens.length <= 22;
  const table = document.createElement("table");
  table.className = "heatmap-table";
  const thead = document.createElement("thead");
  const hrow = document.createElement("tr");
  hrow.appendChild(document.createElement("th"));
  tokens.forEach((tok) => { const th = document.createElement("th"); th.textContent = tok; hrow.appendChild(th); });
  thead.appendChild(hrow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  matrix.forEach((row, qIdx) => {
    const tr = document.createElement("tr");
    const rth = document.createElement("th");
    rth.className = "row-lbl";
    rth.textContent = `${qIdx}:${tokens[qIdx]}`;
    tr.appendChild(rth);
    row.forEach((w, kIdx) => {
      const td = document.createElement("td");
      td.className = "heatmap-cell";
      if (state.selectedQueryPos === qIdx) td.classList.add("active-row");
      if (kIdx > qIdx) td.classList.add("masked");
      else {
        td.style.background = weightColor(w);
        if (showVals) { td.style.color = w > 0.65 ? "#062118" : "#e6ebf5"; td.textContent = w.toFixed(2).replace(/^0/, ""); }
      }
      td.addEventListener("mouseenter", () => {
        $("attnHoverInfo").textContent = `Query [${qIdx} "${tokens[qIdx]}"] → Key [${kIdx} "${tokens[kIdx]}"] = ${w.toFixed(4)}${kIdx > qIdx ? " (masked future)" : ""}`;
      });
      td.addEventListener("click", () => {
        state.selectedQueryPos = qIdx;
        renderTokenStrip(data);
        renderTokenFlow(data, qIdx);
        renderHeatmap(data);
      });
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  $("heatmapContainer").innerHTML = "";
  $("heatmapContainer").appendChild(table);
}

function renderAllHeadsGrid(data) {
  const grid = $("allHeadsGrid");
  grid.innerHTML = "";
  data.all_heads.forEach((mat, hIdx) => {
    const card = document.createElement("div");
    card.className = "mini-head-card";
    const cardTitle = document.createElement("h3");
    cardTitle.textContent = `Layer ${data.layer} · Head ${hIdx} (click to zoom)`;
    card.appendChild(cardTitle);
    const tbl = document.createElement("table");
    tbl.className = "mini-heatmap";
    mat.forEach((row, q) => {
      const tr = document.createElement("tr");
      row.forEach((w, k) => {
        const td = document.createElement("td");
        td.style.background = k > q ? "#0a0c11" : weightColor(w);
        tr.appendChild(td);
      });
      tbl.appendChild(tr);
    });
    card.appendChild(tbl);
    card.addEventListener("click", () => {
      state.attnHead = hIdx;
      state.attnView = "single";
      $("viewSingleBtn").classList.add("active");
      $("viewGridBtn").classList.remove("active");
      $("singleHeatmapWrap").hidden = false;
      $("allHeadsGrid").hidden = true;
      $("headSelectorWrap").hidden = false;
      renderAttnPills(data.n_layer, data.n_head);
      runAttention();
    });
    grid.appendChild(card);
  });
}

$("causalTestBtn").addEventListener("click", async () => {
  if (!state.activeModel) return;
  const out = $("causalResult");
  out.innerHTML = `<p class="card-sub">Running forward-pass invariance check...</p>`;
  try {
    const res = await fetch("/api/causal_test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        checkpoint: state.activeModel.name,
        text: $("attnTextInput").value,
        mutate_pos: Number($("causalPosInput").value),
        device: state.device,
      }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || "Causal test failed.");
    const maxDiff = Math.max(...d.diffs, 1e-6);
    const badge = d.passed ? `<span class="badge">PASS · Past max diff = ${d.past_max_diff.toExponential(1)}</span>` : `<span class="error-msg">FAIL</span>`;
    const bars = d.diffs.map((val, i) => {
      const h = i < d.mutate_pos ? 3 : Math.max(8, Math.round((val / maxDiff) * 58));
      const cls = i < d.mutate_pos ? "past" : i === d.mutate_pos ? "mutated" : "future";
      return `<div class="causal-col" title="pos ${i}: diff=${val}"><div class="causal-bar ${cls}" style="height:${h}px"></div><span class="causal-lbl">${escapeHtml(d.tokens[i])}</span></div>`;
    }).join("");
    out.innerHTML = `<div class="causal-summary">${badge}<span>Mutated <code>[${d.mutate_pos}] "${escapeHtml(d.original_char)}" → "${escapeHtml(d.replacement_char)}"</code> · Future max diff: <code>${d.future_max_diff.toFixed(3)}</code></span></div><div class="causal-bars">${bars}</div>`;
  } catch (err) {
    out.innerHTML = `<p class="error-msg">${escapeHtml(err.message)}</p>`;
  }
});

/* Secondary Playground */
function updateContextMeter() {
  if (!state.activeModel) return;
  const maxCtx = state.activeModel.config.block_size || 288;
  const len = $("promptInput").value.length;
  $("ctxMeterFill").style.width = `${Math.min(100, (len / maxCtx) * 100)}%`;
  $("ctxMeterFill").classList.toggle("over", len > maxCtx);
  $("ctxCounter").classList.toggle("over", len > maxCtx);
  $("ctxCounter").textContent = len > maxCtx ? `${len} / ${maxCtx} (cropped)` : `${len} / ${maxCtx} chars`;
}

document.querySelectorAll("#starterChips .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    state.promptUndoStack = [];
    $("undoStepBtn").disabled = true;
    $("promptInput").value = chip.dataset.prompt;
    updateContextMeter();
    scheduleNextTokens(10);
  });
});
$("promptInput").addEventListener("input", () => { updateContextMeter(); scheduleNextTokens(120); });
$("promptInput").addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); startStreamGeneration(); } });
$("maxTokensInput").addEventListener("input", (e) => { $("maxTokensVal").textContent = e.target.value; });
$("tempInput").addEventListener("input", (e) => { $("tempVal").textContent = Number(e.target.value).toFixed(2); scheduleNextTokens(80); });
$("topKInput").addEventListener("input", (e) => { $("topKVal").textContent = e.target.value; scheduleNextTokens(80); });
$("skipUnknownInput").addEventListener("change", () => scheduleNextTokens(30));
$("copyBtn").addEventListener("click", async () => { await navigator.clipboard.writeText($("outputStream").textContent || ""); toast("Copied!"); });
$("continueBtn").addEventListener("click", () => {
  const out = $("outputStream").textContent;
  if (!out || $("outputStream").querySelector(".placeholder-text")) return;
  state.promptUndoStack.push($("promptInput").value);
  $("undoStepBtn").disabled = false;
  $("promptInput").value = out;
  updateContextMeter();
  scheduleNextTokens(20);
});
$("clearBtn").addEventListener("click", () => {
  $("outputStream").innerHTML = `<span class="placeholder-text">Click "Generate Stream" to sample synthetic normal logs from the active GPT model.</span>`;
  $("statTokens").textContent = "0"; $("statLatency").textContent = "—"; $("statSpeed").textContent = "—";
});
$("stopBtn").addEventListener("click", () => { if (state.abortController) state.abortController.abort(); });
$("generateBtn").addEventListener("click", startStreamGeneration);

function scheduleNextTokens(delay = 80) {
  clearTimeout(state.probTimer);
  state.probTimer = setTimeout(fetchNextTokens, delay);
}

async function fetchNextTokens() {
  if (!state.activeModel) return;
  try {
    const res = await fetch("/api/next_tokens", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        checkpoint: state.activeModel.name,
        prompt: $("promptInput").value,
        temperature: Number($("tempInput").value),
        top_k: Number($("topKInput").value),
        display_n: 12,
        skip_unknown: $("skipUnknownInput").checked,
        device: state.device,
      }),
    });
    const d = await res.json();
    if (!res.ok) return;
    state.lastCandidates = d.candidates || [];
    $("entropyBadge").textContent = `Entropy: ${d.entropy_bits.toFixed(2)} bits`;
    $("pplBadge").textContent = `Perplexity: ${d.perplexity.toFixed(2)}`;
    const wrap = $("probBars");
    wrap.innerHTML = "";
    state.lastCandidates.forEach((c) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `prob-row${c.kept ? "" : " filtered"}`;
      btn.innerHTML = `<span class="prob-tok">${escapeHtml(c.display)}</span><span class="prob-track"><span class="prob-fill" style="width:${Math.max((c.kept ? c.prob : c.ref_prob) * 100, 0.8)}%"></span></span><span class="prob-meta"><strong>${c.kept ? `${(c.prob * 100).toFixed(1)}%` : "cut"}</strong> · z=${c.logit.toFixed(2)}</span>`;
      btn.addEventListener("click", () => {
        state.promptUndoStack.push($("promptInput").value);
        $("undoStepBtn").disabled = false;
        $("promptInput").value += c.token;
        $("outputStream").textContent = $("promptInput").value;
        updateContextMeter();
        fetchNextTokens();
      });
      wrap.appendChild(btn);
    });
  } catch { /* ignore */ }
}

$("stepAutoBtn").addEventListener("click", () => {
  const kept = state.lastCandidates.filter((c) => c.kept && c.prob > 0);
  if (!kept.length) return;
  const r = Math.random(); let acc = 0; let pick = kept[0];
  for (const c of kept) { acc += c.prob; if (r <= acc) { pick = c; break; } }
  state.promptUndoStack.push($("promptInput").value);
  $("undoStepBtn").disabled = false;
  $("promptInput").value += pick.token;
  $("outputStream").textContent = $("promptInput").value;
  updateContextMeter();
  fetchNextTokens();
});
$("undoStepBtn").addEventListener("click", () => {
  if (!state.promptUndoStack.length) return;
  const prev = state.promptUndoStack.pop();
  $("promptInput").value = prev; $("outputStream").textContent = prev;
  $("undoStepBtn").disabled = state.promptUndoStack.length === 0;
  updateContextMeter();
  fetchNextTokens();
});

async function startStreamGeneration() {
  if (!state.activeModel) return;
  showError($("genError"), "");
  const outEl = $("outputStream"); outEl.textContent = ""; outEl.classList.add("streaming");
  $("generateBtn").disabled = true; $("stopBtn").disabled = false;
  const ctrl = new AbortController(); state.abortController = ctrl;
  const t0 = performance.now();
  try {
    const res = await fetch("/api/generate/stream", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: ctrl.signal,
      body: JSON.stringify({
        checkpoint: state.activeModel.name, prompt: $("promptInput").value,
        max_new_tokens: Number($("maxTokensInput").value), temperature: Number($("tempInput").value),
        top_k: Number($("topKInput").value), seed: Number($("seedInput").value) || 0,
        skip_unknown: $("skipUnknownInput").checked, device: state.device,
      }),
    });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "Stream failed.");
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n"); buf = parts.pop() || "";
      for (const ch of parts) {
        if (!ch.startsWith("data: ")) continue;
        const evt = JSON.parse(ch.slice(6));
        if (evt.type === "start" && evt.prompt) outEl.textContent += evt.prompt;
        else if (evt.type === "token") {
          outEl.textContent += evt.text; $("statTokens").textContent = String(evt.count);
          const dt = (performance.now() - t0) / 1000;
          if (dt > 0.05) $("statSpeed").textContent = `${(evt.count / dt).toFixed(1)} tok/s`;
        } else if (evt.type === "done") {
          $("statTokens").textContent = String(evt.tokens); $("statLatency").textContent = `${evt.elapsed_s.toFixed(2)}s`; $("statSpeed").textContent = `${evt.tok_per_s.toFixed(1)} tok/s`;
        } else if (evt.type === "error") showError($("genError"), evt.message);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") showError($("genError"), err.message || String(err));
  } finally {
    outEl.classList.remove("streaming"); $("generateBtn").disabled = false; $("stopBtn").disabled = true; state.abortController = null;
  }
}

/* Train Studio */
const dz = $("dropzone");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) { $("trainFileInput").files = e.dataTransfer.files; updateDropzoneLabel(); } });
$("trainFileInput").addEventListener("change", updateDropzoneLabel);
function updateDropzoneLabel() {
  const f = $("trainFileInput").files[0];
  $("dropzoneText").innerHTML = f ? `<strong>${escapeHtml(f.name)}</strong><span>${(f.size / 1024).toFixed(1)} KB ready</span>` : `<strong>Click or drag a file here</strong><span>Normal server logs, plain text, or code</span>`;
}
$("startTrainBtn").addEventListener("click", startTraining);
$("stopTrainBtn").addEventListener("click", async () => { await fetch("/api/train/stop", { method: "POST" }); if (state.trainAbort) state.trainAbort.abort(); });
$("useTrainedBtn").addEventListener("click", async () => { if (!state.lastTrainedCkpt) return; await loadModels(state.lastTrainedCkpt); switchTab("playground"); });

async function startTraining() {
  showError($("trainError"), ""); $("trainDoneCard").hidden = true; state.trainPoints = [];
  const fd = new FormData();
  fd.append("run_name", $("runNameInput").value || "custom_logs");
  fd.append("profile", $("trainProfileSelect").value);
  fd.append("text", $("trainTextInput").value || "");
  if ($("trainFileInput").files[0]) fd.append("file", $("trainFileInput").files[0]);
  $("startTrainBtn").disabled = true; $("stopTrainBtn").disabled = false;
  const ctrl = new AbortController(); state.trainAbort = ctrl;
  try {
    const res = await fetch("/api/train/stream", { method: "POST", body: fd, signal: ctrl.signal });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || "Training failed.");
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n"); buf = parts.pop() || "";
      for (const ch of parts) {
        if (!ch.startsWith("data: ")) continue;
        const evt = JSON.parse(ch.slice(6));
        if (evt.type === "start") { $("trainStatusBadge").textContent = `Training · ${evt.device.toUpperCase()}`; $("trainProgressLabel").textContent = `0 / ${evt.max_iters} steps`; }
        else if (evt.type === "progress") {
          $("trainProgressFill").style.width = `${Math.min(100, (evt.step / evt.max_iters) * 100)}%`;
          $("trainProgressLabel").textContent = `${evt.step} / ${evt.max_iters} steps`;
          $("tTrainLoss").textContent = evt.train_loss.toFixed(4); $("tValLoss").textContent = evt.val_loss.toFixed(4);
          $("tBestVal").textContent = evt.best_val_loss.toFixed(4); $("tElapsed").textContent = `${evt.elapsed_s.toFixed(1)}s`;
          state.trainPoints.push(evt);
          renderSvgLossChart($("liveTrainChart"), null, [{ id: "live", model: "gpt", preset: $("runNameInput").value, history: state.trainPoints }], 220);
        } else if (evt.type === "done") {
          state.lastTrainedCkpt = evt.checkpoint; $("trainStatusBadge").textContent = "Complete";
          $("trainDoneTitle").textContent = `Saved checkpoints/${evt.checkpoint}`; $("trainSampleOut").textContent = evt.sample; $("trainDoneCard").hidden = false;
          await loadModels(evt.checkpoint);
        } else if (evt.type === "error") showError($("trainError"), evt.message);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") showError($("trainError"), err.message || String(err));
  } finally { $("startTrainBtn").disabled = false; $("stopTrainBtn").disabled = true; state.trainAbort = null; }
}

/* Shared SVG Loss Chart */
function renderSvgLossChart(wrap, legend, runs, heightPx = 280) {
  if (!runs.length) { wrap.innerHTML = `<p class="card-sub">No training history JSON files found.</p>`; return; }
  const palette = ["#6ee7b7", "#818cf8", "#fbbf24", "#f472b6"];
  const series = [];
  runs.forEach((run, i) => {
    const color = palette[i % palette.length];
    const lbl = run.id.replace("_history", "");
    series.push({ label: `${lbl} val`, color, dash: "", points: run.history.map((h) => ({ x: h.step, y: h.val_loss })) });
    series.push({ label: `${lbl} train`, color, dash: "5,4", points: run.history.map((h) => ({ x: h.step, y: h.train_loss })) });
  });
  if (legend) {
    legend.innerHTML = series.map((s) => `<span class="legend-item"><span class="legend-swatch" style="background:${s.color};${s.dash ? "opacity:0.6;" : ""}"></span>${escapeHtml(s.label)}</span>`).join("");
  }
  const allPts = series.flatMap((s) => s.points);
  if (!allPts.length) return;
  const maxX = Math.max(...allPts.map((p) => p.x), 50);
  const minY = Math.floor(Math.min(...allPts.map((p) => p.y)) * 2) / 2;
  const maxY = Math.ceil(Math.max(...allPts.map((p) => p.y)) * 2) / 2;
  const W = 900, H = heightPx, pL = 48, pR = 18, pT = 16, pB = 42;
  const sx = (x) => pL + (x / maxX) * (W - pL - pR);
  const sy = (y) => pT + (1 - (y - minY) / Math.max(maxY - minY, 0.1)) * (H - pT - pB);
  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const v = minY + ((maxY - minY) * i) / 5;
    grid += `<line x1="${pL}" y1="${sy(v)}" x2="${W - pR}" y2="${sy(v)}" stroke="rgba(255,255,255,0.06)"/>`;
    grid += `<text x="${pL - 8}" y="${sy(v) + 4}" text-anchor="end" fill="#646f85" font-size="11" font-family="monospace">${v.toFixed(1)}</text>`;
  }
  const lines = series.map((s) => {
    const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    const dots = s.points.map((p) => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.5" fill="${s.color}" data-label="${escapeHtml(s.label)}" data-step="${p.x}" data-loss="${p.y.toFixed(4)}"/>`).join("");
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.1" ${s.dash ? `stroke-dasharray="${s.dash}" opacity="0.65"` : ""}/>${dots}`;
  }).join("");
  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${lines}<text x="${W / 2}" y="${H - 8}" text-anchor="middle" fill="#8f98ab" font-size="11">Training Step</text></svg>`;
  if (legend) {
    const tip = $("chartTooltip");
    wrap.querySelectorAll("circle").forEach((dot) => {
      dot.addEventListener("mouseenter", (e) => {
        const rect = wrap.parentElement.getBoundingClientRect();
        tip.textContent = `${dot.dataset.label} · step ${dot.dataset.step}: ${dot.dataset.loss}`;
        tip.style.left = `${e.clientX - rect.left + 12}px`; tip.style.top = `${e.clientY - rect.top - 10}px`; tip.hidden = false;
      });
      dot.addEventListener("mouseleave", () => { tip.hidden = true; });
    });
  }
}

/* Dataset Inspector */
async function loadDataset() {
  const res = await fetch("/api/dataset?source=logs");
  const d = await res.json();
  state.datasetLoaded = true;
  if (!d.exists) { $("datasetStats").textContent = "Dataset not found."; return; }
  $("datasetName").textContent = d.name;
  const splits = d.metadata?.splits;
  $("datasetStats").innerHTML = splits ? `
    <div class="ds-stat"><span>Train (Normal Only)</span><strong>${fmtNum(splits.train_normal.lines)} lines · ${(d.size_bytes / 1024).toFixed(0)} KB</strong></div>
    <div class="ds-stat"><span>Val (Normal Only)</span><strong>${fmtNum(splits.val_normal.lines)} lines · ${(d.val_size_bytes / 1024).toFixed(0)} KB</strong></div>
    <div class="ds-stat"><span>Test (Labeled Held-Out)</span><strong>${fmtNum(splits.test_labeled.normal_count)} norm / ${fmtNum(splits.test_labeled.anomaly_count)} anom</strong></div>
    <div class="ds-stat"><span>Vocabulary</span><strong>${d.vocab_size} tokens (incl. &lt;UNK&gt;)</strong></div>
  ` : `<div class="ds-stat"><span>Characters / Lines</span><strong>${fmtNum(d.chars)} / ${fmtNum(d.lines)}</strong></div>`;
  $("datasetSample").textContent = d.sample;
}

loadModels()
  .then(() => loadInitialReport())
  .catch((err) => showError($("scanError"), `Initialization failed: ${err.message}`));

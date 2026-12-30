(() => {
  "use strict";

  const HISTORY_KEY = "iris_herbarium_history_v1";
  const DEFAULT_VALUES = [5.1, 3.5, 1.4, 0.2];
  const KERNEL_ORDER = ["rbf", "linear", "poly", "sigmoid"];
  const KERNEL_NOTES = {
    rbf: "Radial basis function — handles curved class boundaries (notebook default).",
    linear: "Linear hyperplane — cleanly separates Iris classes with fewest support vectors.",
    poly: "Degree-3 polynomial kernel — flexible curved margin.",
    sigmoid: "Hyperbolic tangent kernel — neural-style non-linear projection.",
  };

  const SPECIES_RGB = {
    setosa: [79, 109, 154],
    versicolor: [123, 78, 163],
    virginica: [168, 62, 114],
  };

  const SPECIES_HEX = ["#4f6d9a", "#7b4ea3", "#a83e72"];
  const SPECIES_BG = [
    "rgba(79, 109, 154, 0.14)",
    "rgba(123, 78, 163, 0.14)",
    "rgba(168, 62, 114, 0.14)",
  ];

  const state = {
    metadata: null,
    kernel: "rbf",
    values: [...DEFAULT_VALUES],
    lastPrediction: null,
    boundary: null,
    xIdx: 2, // Petal length (matches notebook scatter plot)
    yIdx: 3, // Petal width
    showRegions: true,
    showSupportVectors: false,
    highlightTest: true,
    predictTimer: null,
    hoveredPoint: null,
    renderedPoints: [],
    batchResults: [],
    photoFile: null,
    photoSample: null,
    photoObjectUrl: null,
    photoLastResult: null,
  };

  const els = {};

  function cacheElements() {
    [
      "activeModelText",
      "kernelSelector",
      "presetButtons",
      "slidersContainer",
      "livePredictToggle",
      "predictBtn",
      "saveHistoryBtn",
      "resetBtn",
      "classifyError",
      "resultCard",
      "speciesImage",
      "specimenTag",
      "speciesHeading",
      "speciesCommon",
      "confidenceValue",
      "kernelMetaLine",
      "speciesDescription",
      "speciesRange",
      "probBars",
      "consensusBadge",
      "consensusGrid",
      "xAxisSelect",
      "yAxisSelect",
      "showRegionsToggle",
      "showSupportVectorsToggle",
      "highlightTestToggle",
      "boundaryAccuracyNote",
      "canvasWrap",
      "boundaryCanvas",
      "canvasTooltip",
      "canvasLoading",
      "historyList",
      "clearHistoryBtn",
      "kpiGrid",
      "kernelComparisonChart",
      "cmSubtitle",
      "confusionMatrixContainer",
      "reportSubtitle",
      "classificationReportTable",
      "datasetStatsTable",
      "loadSampleBatchBtn",
      "batchFileInput",
      "batchInput",
      "runBatchBtn",
      "downloadBatchBtn",
      "clearBatchBtn",
      "batchError",
      "batchResultsCard",
      "batchSummaryPills",
      "batchResultsTable",
      "photoKernelSelector",
      "photoDropzone",
      "photoFileInput",
      "photoEmptyState",
      "photoPreviewWrap",
      "photoPreviewImg",
      "photoFileName",
      "photoRemoveBtn",
      "photoPredictBtn",
      "photoClearBtn",
      "photoError",
      "photoResultCard",
      "photoResultEmpty",
      "photoResultBody",
      "photoRefImage",
      "photoSpecimenTag",
      "photoSpeciesHeading",
      "photoSpeciesCommon",
      "photoConfidenceValue",
      "photoKernelMetaLine",
      "photoWarning",
      "photoSpeciesDescription",
      "photoVisualProfile",
      "photoProbBars",
      "photoConsensusBadge",
      "photoConsensusGrid",
    ].forEach((id) => {
      els[id] = document.getElementById(id);
    });
  }

  /* ---------- Utilities ---------- */
  function capitalize(str) {
    return str ? str.charAt(0).toUpperCase() + str.slice(1) : "";
  }

  function formatPct(num) {
    return `${Number(num).toFixed(2)}%`;
  }

  function showError(el, msg) {
    el.textContent = msg;
    el.hidden = false;
  }

  function hideError(el) {
    el.hidden = true;
    el.textContent = "";
  }

  /* ---------- Tabs ---------- */
  function setupTabs() {
    const buttons = document.querySelectorAll(".nav-tab");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => {
          const isActive = b === btn;
          b.classList.toggle("active", isActive);
          b.setAttribute("aria-selected", String(isActive));
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `panel-${target}`);
        });
        if (target === "classify") {
          // Ensure canvas resizes properly when returning to tab
          requestAnimationFrame(drawBoundaryCanvas);
        } else if (target === "insights") {
          renderInsights();
        }
      });
    });
  }

  /* ---------- Initialization ---------- */
  async function init() {
    cacheElements();
    setupTabs();

    try {
      const resp = await fetch("/api/metadata");
      if (!resp.ok) throw new Error("Failed to load model metadata.");
      state.metadata = await resp.json();
      state.kernel = state.metadata.default_kernel || "rbf";
    } catch (err) {
      showError(els.classifyError, `Could not connect to Flask backend: ${err.message}`);
      return;
    }

    buildKernelSelector();
    buildPresets();
    buildSliders();
    buildAxisSelectors();
    buildProbBarShell();
    bindEvents();
    initPhotoUpload();
    renderHistory();
    updateActiveBadge();
    renderInsights();

    await Promise.all([runPrediction(), loadBoundary()]);
  }

  function updateActiveBadge() {
    const kInfo = state.metadata.kernels[state.kernel];
    els.activeModelText.textContent = `${state.kernel.toUpperCase()} · ${kInfo.accuracy.toFixed(2)}%`;
  }

  /* ---------- Build Controls ---------- */
  function buildKernelSelector() {
    [els.kernelSelector, els.photoKernelSelector].forEach((container) => {
      if (!container) return;
      container.innerHTML = "";
      KERNEL_ORDER.forEach((kernel) => {
        const info = state.metadata.kernels[kernel];
        if (!info) return;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `kernel-pill${kernel === state.kernel ? " active" : ""}`;
        btn.dataset.kernel = kernel;
        btn.setAttribute("role", "radio");
        btn.setAttribute("aria-checked", String(kernel === state.kernel));
        btn.innerHTML = `
          <span class="kernel-pill-name">${kernel}</span>
          <span class="kernel-pill-acc">${info.accuracy.toFixed(1)}%</span>
        `;
        btn.addEventListener("click", () => selectKernel(kernel));
        container.appendChild(btn);
      });
    });
  }

  async function selectKernel(kernel) {
    if (kernel === state.kernel) return;
    state.kernel = kernel;

    document.querySelectorAll(".kernel-pill").forEach((pill) => {
      const active = pill.dataset.kernel === kernel;
      pill.classList.toggle("active", active);
      pill.setAttribute("aria-checked", String(active));
    });

    updateActiveBadge();
    renderInsights();
    const jobs = [runPrediction(), loadBoundary()];
    if (state.photoFile || state.photoSample) jobs.push(runPhotoPrediction());
    await Promise.all(jobs);
  }

  function buildPresets() {
    els.presetButtons.innerHTML = "";
    state.metadata.presets.forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = preset.label;
      btn.title = preset.note;
      btn.addEventListener("click", () => {
        setInputValues(preset.values);
        runPrediction();
      });
      els.presetButtons.appendChild(btn);
    });
  }

  function buildSliders() {
    els.slidersContainer.innerHTML = "";
    state.metadata.feature_stats.forEach((stat, idx) => {
      const row = document.createElement("div");
      row.className = "slider-row";
      row.innerHTML = `
        <div class="slider-top">
          <div>
            <span class="slider-title">${stat.label.replace(" (cm)", "")}</span>
            <span class="slider-hint">avg ${stat.mean.toFixed(1)} · ${stat.min}–${stat.max}</span>
          </div>
          <div class="num-input-wrap">
            <input
              type="number"
              class="num-input"
              id="num-${idx}"
              min="0.1"
              max="20"
              step="0.1"
              value="${state.values[idx].toFixed(1)}"
              aria-label="${stat.label}"
            />
            <span class="num-unit">cm</span>
          </div>
        </div>
        <input
          type="range"
          class="range-slider"
          id="range-${idx}"
          min="${stat.slider_min}"
          max="${stat.slider_max}"
          step="0.1"
          value="${state.values[idx]}"
          aria-label="${stat.label} slider"
        />
      `;
      els.slidersContainer.appendChild(row);

      const rangeEl = row.querySelector(`#range-${idx}`);
      const numEl = row.querySelector(`#num-${idx}`);

      rangeEl.addEventListener("input", () => {
        const val = parseFloat(rangeEl.value);
        state.values[idx] = val;
        numEl.value = val.toFixed(1);
        drawBoundaryCanvas();
        if (els.livePredictToggle.checked) schedulePredict();
      });

      numEl.addEventListener("input", () => {
        const val = parseFloat(numEl.value);
        if (!Number.isFinite(val)) return;
        state.values[idx] = val;
        const clamped = Math.min(stat.slider_max, Math.max(stat.slider_min, val));
        rangeEl.value = clamped;
        drawBoundaryCanvas();
        if (els.livePredictToggle.checked) schedulePredict();
      });
    });
  }

  function setInputValues(values) {
    state.values = values.map((v) => Number(v));
    state.metadata.feature_stats.forEach((stat, idx) => {
      const val = state.values[idx];
      const numEl = document.getElementById(`num-${idx}`);
      const rangeEl = document.getElementById(`range-${idx}`);
      if (numEl) numEl.value = val.toFixed(1);
      if (rangeEl) rangeEl.value = Math.min(stat.slider_max, Math.max(stat.slider_min, val));
    });
    drawBoundaryCanvas();
  }

  function buildAxisSelectors() {
    const labels = state.metadata.feature_labels;
    [els.xAxisSelect, els.yAxisSelect].forEach((sel, which) => {
      sel.innerHTML = "";
      labels.forEach((lbl, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = lbl.replace(" (cm)", "");
        if ((which === 0 && idx === state.xIdx) || (which === 1 && idx === state.yIdx)) {
          opt.selected = true;
        }
        sel.appendChild(opt);
      });
    });
  }

  function buildProbBarShell() {
    els.probBars.innerHTML = "";
    state.metadata.target_names.forEach((name) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-name"><i class="dot ${name}"></i>${name}</span>
        <div class="prob-track">
          <div class="prob-fill ${name}" id="prob-fill-${name}"></div>
        </div>
        <span class="prob-pct" id="prob-pct-${name}">0.0%</span>
      `;
      els.probBars.appendChild(row);
    });
  }

  function bindEvents() {
    els.predictBtn.addEventListener("click", runPrediction);
    els.resetBtn.addEventListener("click", () => {
      setInputValues(DEFAULT_VALUES);
      runPrediction();
    });
    els.saveHistoryBtn.addEventListener("click", saveCurrentToHistory);
    els.clearHistoryBtn.addEventListener("click", clearHistory);

    els.xAxisSelect.addEventListener("change", () => {
      const nextX = Number(els.xAxisSelect.value);
      if (nextX === state.yIdx) {
        state.yIdx = state.xIdx;
        els.yAxisSelect.value = String(state.yIdx);
      }
      state.xIdx = nextX;
      loadBoundary();
    });

    els.yAxisSelect.addEventListener("change", () => {
      const nextY = Number(els.yAxisSelect.value);
      if (nextY === state.xIdx) {
        state.xIdx = state.yIdx;
        els.xAxisSelect.value = String(state.xIdx);
      }
      state.yIdx = nextY;
      loadBoundary();
    });

    els.showRegionsToggle.addEventListener("change", () => {
      state.showRegions = els.showRegionsToggle.checked;
      drawBoundaryCanvas();
    });
    els.showSupportVectorsToggle.addEventListener("change", () => {
      state.showSupportVectors = els.showSupportVectorsToggle.checked;
      drawBoundaryCanvas();
    });
    els.highlightTestToggle.addEventListener("change", () => {
      state.highlightTest = els.highlightTestToggle.checked;
      drawBoundaryCanvas();
    });

    window.addEventListener("resize", () => {
      requestAnimationFrame(drawBoundaryCanvas);
    });

    els.boundaryCanvas.addEventListener("mousemove", handleCanvasHover);
    els.boundaryCanvas.addEventListener("mouseleave", () => {
      state.hoveredPoint = null;
      els.canvasTooltip.hidden = true;
      drawBoundaryCanvas();
    });

    // Batch CSV
    els.loadSampleBatchBtn.addEventListener("click", loadSampleBatch);
    els.batchFileInput.addEventListener("change", handleBatchFile);
    els.runBatchBtn.addEventListener("click", runBatchPrediction);
    els.downloadBatchBtn.addEventListener("click", downloadBatchCsv);
    els.clearBatchBtn.addEventListener("click", () => {
      els.batchInput.value = "";
      els.batchResultsCard.hidden = true;
      els.downloadBatchBtn.disabled = true;
      state.batchResults = [];
      hideError(els.batchError);
    });
  }

  /* ---------- Prediction ---------- */
  function schedulePredict() {
    clearTimeout(state.predictTimer);
    state.predictTimer = setTimeout(runPrediction, 130);
  }

  async function runPrediction() {
    hideError(els.classifyError);
    const [sepal_length, sepal_width, petal_length, petal_width] = state.values;

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kernel: state.kernel,
          sepal_length,
          sepal_width,
          petal_length,
          petal_width,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(els.classifyError, data.error || "Prediction failed.");
        return;
      }
      state.lastPrediction = data;
      renderPrediction(data);
    } catch (err) {
      showError(els.classifyError, `Request failed: ${err.message}`);
    }
  }

  function renderPrediction(data) {
    const pred = data.prediction;
    const info = pred.species_info;

    els.resultCard.dataset.species = pred.species;
    if (els.speciesImage.getAttribute("src") !== info.image) {
      els.speciesImage.src = info.image;
    }
    els.speciesImage.alt = info.scientific_name;
    els.specimenTag.textContent = info.scientific_name;
    els.speciesHeading.textContent = capitalize(pred.species);
    els.speciesCommon.textContent = info.common_name;
    els.confidenceValue.textContent = pred.confidence.toFixed(1);
    els.kernelMetaLine.textContent = `${data.kernel.toUpperCase()} kernel · ${data.kernel_accuracy.toFixed(2)}% test accuracy`;
    els.speciesDescription.textContent = info.description;
    els.speciesRange.textContent = info.typical_range;

    // Probability bars
    state.metadata.target_names.forEach((name) => {
      const pct = pred.probabilities[name] ?? 0;
      const fill = document.getElementById(`prob-fill-${name}`);
      const label = document.getElementById(`prob-pct-${name}`);
      if (fill) fill.style.width = `${pct}%`;
      if (label) label.textContent = `${pct.toFixed(1)}%`;
    });

    // Kernel comparison strip
    const comp = data.kernel_comparison;
    const agreementCount = KERNEL_ORDER.filter(
      (k) => comp[k] && comp[k].species === pred.species
    ).length;
    els.consensusBadge.textContent = `${agreementCount} / ${KERNEL_ORDER.length} agree`;

    els.consensusGrid.innerHTML = "";
    KERNEL_ORDER.forEach((k) => {
      const entry = comp[k];
      if (!entry) return;
      const card = document.createElement("button");
      card.type = "button";
      card.className = `consensus-card${k === data.kernel ? " is-active" : ""}`;
      card.title = `Switch to ${k.toUpperCase()} kernel (${entry.test_accuracy}% accuracy)`;
      card.innerHTML = `
        <span class="consensus-kernel">${k}</span>
        <span class="consensus-species ${entry.species}">${entry.species}</span>
        <span class="consensus-conf">${entry.confidence.toFixed(1)}%</span>
      `;
      card.addEventListener("click", () => selectKernel(k));
      els.consensusGrid.appendChild(card);
    });

    drawBoundaryCanvas();
  }

  /* ---------- History Log ---------- */
  function getHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
    } catch {
      // Ignore storage quota errors
    }
  }

  function saveCurrentToHistory() {
    if (!state.lastPrediction) return;
    const entry = {
      id: Date.now(),
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      values: [...state.values],
      kernel: state.lastPrediction.kernel,
      species: state.lastPrediction.prediction.species,
      confidence: state.lastPrediction.prediction.confidence,
    };
    const items = [entry, ...getHistory()].slice(0, 12);
    saveHistory(items);
    renderHistory();
  }

  function clearHistory() {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  }

  function renderHistory() {
    const items = getHistory();
    if (items.length === 0) {
      els.historyList.innerHTML = `<p class="empty-state">No saved classifications yet. Click <strong>Save to Log</strong> to pin a specimen.</p>`;
      return;
    }

    els.historyList.innerHTML = "";
    items.forEach((item) => {
      const row = document.createElement("div");
      row.className = "history-row";
      const vals = item.values.map((v) => Number(v).toFixed(1)).join(" · ");
      row.innerHTML = `
        <span class="species-pill ${item.species}"><i class="dot ${item.species}"></i>${item.species}</span>
        <span class="history-vals">SL/SW/PL/PW: ${vals} cm</span>
        <span class="history-kernel">${item.kernel} · ${item.timestamp}</span>
        <span class="history-conf">${Number(item.confidence).toFixed(1)}%</span>
        <button class="btn btn-ghost btn-sm" type="button">Load</button>
      `;
      row.querySelector("button").addEventListener("click", () => {
        setInputValues(item.values);
        if (item.kernel && item.kernel !== state.kernel) {
          selectKernel(item.kernel);
        } else {
          runPrediction();
        }
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      els.historyList.appendChild(row);
    });
  }

  /* ---------- Interactive Decision Boundary Canvas ---------- */
  async function loadBoundary() {
    els.canvasLoading.hidden = false;
    try {
      const url = `/api/boundary?kernel=${encodeURIComponent(state.kernel)}&x_idx=${state.xIdx}&y_idx=${state.yIdx}`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error("Boundary calculation failed.");
      state.boundary = await resp.json();
      els.boundaryAccuracyNote.textContent =
        `2D projection (${state.kernel.toUpperCase()}) test accuracy: ${state.boundary.accuracy_2d_test.toFixed(1)}%.`;
      drawBoundaryCanvas();
    } catch (err) {
      console.error(err);
    } finally {
      els.canvasLoading.hidden = true;
    }
  }

  function drawBoundaryCanvas() {
    const canvas = els.boundaryCanvas;
    const rect = els.canvasWrap.getBoundingClientRect();
    if (!rect.width || !rect.height || !state.metadata) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const W = rect.width;
    const H = rect.height;
    const pad = { top: 20, right: 24, bottom: 44, left: 56 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#fafbf8";
    ctx.fillRect(0, 0, W, H);

    const xStat = state.metadata.feature_stats[state.xIdx];
    const yStat = state.metadata.feature_stats[state.yIdx];
    const xMin = state.boundary ? state.boundary.x_min : xStat.slider_min;
    const xMax = state.boundary ? state.boundary.x_max : xStat.slider_max;
    const yMin = state.boundary ? state.boundary.y_min : yStat.slider_min;
    const yMax = state.boundary ? state.boundary.y_max : yStat.slider_max;

    const toPxX = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
    const toPxY = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    // Decision region background
    if (state.showRegions && state.boundary) {
      const { grid, resolution } = state.boundary;
      const cellW = plotW / resolution;
      const cellH = plotH / resolution;

      for (let row = 0; row < resolution; row++) {
        const yVal = yMin + ((row + 0.5) / resolution) * (yMax - yMin);
        const py = toPxY(yVal) - cellH / 2;
        for (let col = 0; col < resolution; col++) {
          const cls = grid[row][col];
          ctx.fillStyle = SPECIES_BG[cls] || "transparent";
          ctx.fillRect(pad.left + col * cellW, py, cellW + 0.6, cellH + 0.6);
        }
      }

      // Draw crisp decision boundary edge lines
      ctx.strokeStyle = "rgba(27, 36, 31, 0.22)";
      ctx.lineWidth = 1;
      for (let row = 0; row < resolution - 1; row++) {
        for (let col = 0; col < resolution - 1; col++) {
          const c = grid[row][col];
          if (c !== grid[row][col + 1] || c !== grid[row + 1][col]) {
            const x = pad.left + (col + 0.5) * cellW;
            const y = pad.top + plotH - (row + 0.5) * cellH;
            ctx.fillStyle = "rgba(27, 36, 31, 0.22)";
            ctx.fillRect(x, y, 1.5, 1.5);
          }
        }
      }
    }

    // Subtle gridlines and axes
    ctx.strokeStyle = "rgba(27, 36, 31, 0.08)";
    ctx.lineWidth = 1;
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.fillStyle = "#6c7a71";

    const xTicks = 6;
    for (let i = 0; i <= xTicks; i++) {
      const val = xMin + (i / xTicks) * (xMax - xMin);
      const px = toPxX(val);
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(val.toFixed(1), px, pad.top + plotH + 8);
    }

    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + (i / yTicks) * (yMax - yMin);
      const py = toPxY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(val.toFixed(1), pad.left - 8, py);
    }

    // Plot border
    ctx.strokeStyle = "#cdd4c6";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    // Axis titles
    ctx.font = '600 12px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = "#3c4841";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(xStat.label, pad.left + plotW / 2, H - 6);

    ctx.save();
    ctx.translate(16, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(yStat.label, 0, -2);
    ctx.restore();

    // Clip to plot area for markers
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // Optional support vector rings
    if (state.showSupportVectors && state.boundary) {
      ctx.strokeStyle = "rgba(27, 36, 31, 0.72)";
      ctx.lineWidth = 1.6;
      state.boundary.support_vectors.forEach(([svX, svY]) => {
        const px = toPxX(svX);
        const py = toPxY(svY);
        ctx.beginPath();
        ctx.arc(px, py, 8, 0, Math.PI * 2);
        ctx.stroke();
      });
    }

    // Plot dataset samples
    state.renderedPoints = [];
    state.metadata.samples.forEach((s) => {
      const px = toPxX(s.values[state.xIdx]);
      const py = toPxY(s.values[state.yIdx]);
      state.renderedPoints.push({ px, py, sample: s });

      const isHovered = state.hoveredPoint && state.hoveredPoint.id === s.id;
      const color = SPECIES_HEX[s.target];
      const isTest = state.highlightTest && s.split === "test";

      ctx.save();
      ctx.fillStyle = color;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = isHovered ? 2.5 : 1.4;

      if (isTest) {
        const r = isHovered ? 7.5 : 5.4;
        ctx.translate(px, py);
        ctx.rotate(Math.PI / 4);
        ctx.fillRect(-r / 1.2, -r / 1.2, (r * 2) / 1.2, (r * 2) / 1.2);
        ctx.strokeRect(-r / 1.2, -r / 1.2, (r * 2) / 1.2, (r * 2) / 1.2);
      } else {
        const r = isHovered ? 7 : 4.8;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    });

    // Plot user's live input crosshair marker
    const userX = toPxX(state.values[state.xIdx]);
    const userY = toPxY(state.values[state.yIdx]);

    ctx.save();
    // Dashed guide lines
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(217, 119, 6, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(userX, pad.top);
    ctx.lineTo(userX, pad.top + plotH);
    ctx.moveTo(pad.left, userY);
    ctx.lineTo(pad.left + plotW, userY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Outer halo
    ctx.fillStyle = "rgba(245, 158, 11, 0.24)";
    ctx.beginPath();
    ctx.arc(userX, userY, 15, 0, Math.PI * 2);
    ctx.fill();

    // Inner marker
    ctx.fillStyle = "#f59e0b";
    ctx.strokeStyle = "#1b241f";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(userX, userY, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    ctx.restore();
  }

  function handleCanvasHover(evt) {
    if (!state.renderedPoints.length) return;
    const rect = els.boundaryCanvas.getBoundingClientRect();
    const mx = evt.clientX - rect.left;
    const my = evt.clientY - rect.top;

    let closest = null;
    let minDist = 14;
    for (const pt of state.renderedPoints) {
      const dist = Math.hypot(mx - pt.px, my - pt.py);
      if (dist < minDist) {
        minDist = dist;
        closest = pt;
      }
    }

    if (!closest) {
      if (state.hoveredPoint) {
        state.hoveredPoint = null;
        els.canvasTooltip.hidden = true;
        drawBoundaryCanvas();
      }
      return;
    }

    const s = closest.sample;
    state.hoveredPoint = s;
    const [sl, sw, pl, pw] = s.values;
    const rgb = SPECIES_RGB[s.species];
    els.canvasTooltip.innerHTML = `
      <div class="tt-species">
        <span style="color: rgb(${rgb[0] + 65}, ${rgb[1] + 65}, ${rgb[2] + 65})">${s.species}</span>
        <span style="opacity:0.75;font-weight:500;">#${s.id + 1} · ${s.split}</span>
      </div>
      <div class="tt-vals">
        Sepal: ${sl.toFixed(1)} × ${sw.toFixed(1)} cm<br/>
        Petal: ${pl.toFixed(1)} × ${pw.toFixed(1)} cm
      </div>
    `;
    const left = Math.min(rect.width - 190, Math.max(10, mx + 14));
    const top = Math.max(10, my - 64);
    els.canvasTooltip.style.left = `${left}px`;
    els.canvasTooltip.style.top = `${top}px`;
    els.canvasTooltip.hidden = false;
    drawBoundaryCanvas();
  }

  /* ---------- Model Insights Tab ---------- */
  function renderInsights() {
    if (!state.metadata) return;
    const ds = state.metadata.dataset;
    const kInfo = state.metadata.kernels[state.kernel];

    // KPI Cards
    els.kpiGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Active Kernel Accuracy</div>
        <div class="kpi-value">${kInfo.accuracy.toFixed(2)}%</div>
        <div class="kpi-note">${state.kernel.toUpperCase()} kernel on 30 test samples</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Support Vectors</div>
        <div class="kpi-value">${kInfo.support_vectors_count}</div>
        <div class="kpi-note">Out of ${ds.train_samples} training samples</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Dataset Size</div>
        <div class="kpi-value">${ds.total_samples}</div>
        <div class="kpi-note">${ds.train_samples} train / ${ds.test_samples} test (stratified 80/20)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Missing Values</div>
        <div class="kpi-value">${ds.missing_values}</div>
        <div class="kpi-note">50 setosa · 50 versicolor · 50 virginica</div>
      </div>
    `;

    // Kernel comparison bars
    els.kernelComparisonChart.innerHTML = "";
    const sorted = [...KERNEL_ORDER].sort(
      (a, b) => state.metadata.kernels[b].accuracy - state.metadata.kernels[a].accuracy
    );
    sorted.forEach((k) => {
      const info = state.metadata.kernels[k];
      const row = document.createElement("div");
      row.className = `kc-row${k === state.kernel ? " active" : ""}`;
      row.innerHTML = `
        <div class="kc-head">
          <span class="kc-name">${k}${k === state.kernel ? " (Active)" : ""}</span>
          <span class="kc-val">${info.accuracy.toFixed(2)}%</span>
        </div>
        <div class="kc-track">
          <div class="kc-bar" style="width: ${info.accuracy}%"></div>
        </div>
        <div class="kc-sub">${KERNEL_NOTES[k]} · ${info.support_vectors_count} support vectors</div>
      `;
      row.addEventListener("click", () => selectKernel(k));
      els.kernelComparisonChart.appendChild(row);
    });

    // Confusion Matrix Heatmap (Greens palette echoing notebook)
    els.cmSubtitle.textContent = `Showing ${state.kernel.toUpperCase()} kernel predictions (${kInfo.accuracy.toFixed(2)}% accuracy)`;
    const cm = kInfo.confusion_matrix;
    const maxVal = Math.max(...cm.flat(), 1);
    const names = state.metadata.target_names;

    let html = `<table class="cm-table"><thead><tr><th></th>`;
    names.forEach((n) => (html += `<th>Pred ${n}</th>`));
    html += `</tr></thead><tbody>`;
    cm.forEach((row, rIdx) => {
      html += `<tr><th>Actual ${names[rIdx]}</th>`;
      row.forEach((val) => {
        const alpha = val === 0 ? 0.04 : 0.16 + (val / maxVal) * 0.72;
        const textColor = alpha > 0.56 ? "#ffffff" : "#1b241f";
        html += `<td class="cm-cell" style="background: rgba(31, 111, 74, ${alpha.toFixed(2)}); color: ${textColor};">${val}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table><span class="cm-axis-note">Diagonal cells represent correctly classified flowers</span>`;
    els.confusionMatrixContainer.innerHTML = html;

    // Classification Report Table
    els.reportSubtitle.textContent = `${state.kernel.toUpperCase()} kernel metrics on the stratified 20% test split (30 samples)`;
    const report = kInfo.classification_report;
    const tbody = els.classificationReportTable.querySelector("tbody");
    tbody.innerHTML = "";
    const rowKeys = [...names, "macro avg", "weighted avg"];
    rowKeys.forEach((key) => {
      const m = report[key];
      if (!m) return;
      const isSummary = key.includes("avg");
      const tr = document.createElement("tr");
      if (isSummary) tr.className = "summary-row";
      tr.innerHTML = `
        <td>${
          isSummary
            ? capitalize(key)
            : `<span class="species-pill ${key}"><i class="dot ${key}"></i>${key}</span>`
        }</td>
        <td class="num">${m.precision.toFixed(2)}</td>
        <td class="num">${m.recall.toFixed(2)}</td>
        <td class="num">${m["f1-score"].toFixed(2)}</td>
        <td class="num">${m.support}</td>
      `;
      tbody.appendChild(tr);
    });

    // Dataset Feature Stats Table
    const statsBody = els.datasetStatsTable.querySelector("tbody");
    statsBody.innerHTML = "";
    state.metadata.feature_stats.forEach((st) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${st.label}</strong></td>
        <td class="num">${st.min.toFixed(2)}</td>
        <td class="num">${st.mean.toFixed(2)}</td>
        <td class="num">${st.max.toFixed(2)}</td>
        <td class="num">${st.std.toFixed(2)}</td>
      `;
      statsBody.appendChild(tr);
    });
  }

  /* ---------- Batch CSV ---------- */
  function loadSampleBatch() {
    els.batchInput.value = [
      "sepal_length,sepal_width,petal_length,petal_width",
      "5.1,3.5,1.4,0.2",
      "4.9,3.0,1.4,0.2",
      "5.9,2.8,4.3,1.3",
      "6.0,2.7,5.1,1.6",
      "6.8,3.3,6.0,2.5",
      "7.2,3.6,6.1,2.5",
    ].join("\n");
    hideError(els.batchError);
  }

  function handleBatchFile(evt) {
    const file = evt.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      els.batchInput.value = String(reader.result || "").trim();
      hideError(els.batchError);
    };
    reader.readAsText(file);
  }

  function parseCsvRows(text) {
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (!lines.length) throw new Error("Paste or upload at least one row of measurements.");

    const rows = [];
    for (let i = 0; i < lines.length; i++) {
      const parts = lines[i].split(/[,\s;]+/).filter(Boolean);
      // Skip header line if first column is non-numeric
      if (i === 0 && Number.isNaN(Number(parts[0]))) continue;
      if (parts.length < 4) {
        throw new Error(`Line ${i + 1} needs 4 numeric values (sepal L, sepal W, petal L, petal W).`);
      }
      const nums = parts.slice(0, 4).map(Number);
      if (nums.some((n) => !Number.isFinite(n))) {
        throw new Error(`Line ${i + 1} contains a non-numeric value.`);
      }
      rows.push({
        sepal_length: nums[0],
        sepal_width: nums[1],
        petal_length: nums[2],
        petal_width: nums[3],
      });
    }
    if (!rows.length) throw new Error("No valid data rows found.");
    return rows;
  }

  async function runBatchPrediction() {
    hideError(els.batchError);
    let rows;
    try {
      rows = parseCsvRows(els.batchInput.value);
    } catch (err) {
      showError(els.batchError, err.message);
      return;
    }

    try {
      const resp = await fetch("/api/batch_predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kernel: state.kernel, rows }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(els.batchError, data.error || "Batch prediction failed.");
        return;
      }
      state.batchResults = data.results;
      renderBatchResults(data);
    } catch (err) {
      showError(els.batchError, `Request failed: ${err.message}`);
    }
  }

  function renderBatchResults(data) {
    els.batchResultsCard.hidden = false;
    els.downloadBatchBtn.disabled = data.results.length === 0;

    els.batchSummaryPills.innerHTML = "";
    Object.entries(data.summary).forEach(([species, count]) => {
      const pill = document.createElement("span");
      pill.className = `species-pill ${species}`;
      pill.innerHTML = `<i class="dot ${species}"></i>${species}: ${count}`;
      els.batchSummaryPills.appendChild(pill);
    });

    const tbody = els.batchResultsTable.querySelector("tbody");
    tbody.innerHTML = "";
    data.results.forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="num">${r.row}</td>
        <td class="num">${r.input.sepal_length.toFixed(2)}</td>
        <td class="num">${r.input.sepal_width.toFixed(2)}</td>
        <td class="num">${r.input.petal_length.toFixed(2)}</td>
        <td class="num">${r.input.petal_width.toFixed(2)}</td>
        <td><span class="species-pill ${r.species}"><i class="dot ${r.species}"></i>${r.species}</span></td>
        <td class="num">${formatPct(r.confidence)}</td>
      `;
      tbody.appendChild(tr);
    });

    if (data.errors.length > 0) {
      showError(
        els.batchError,
        `${data.errors.length} row(s) skipped due to invalid values: ` +
          data.errors.map((e) => `Row ${e.row} (${e.error})`).join(", ")
      );
    }
  }

  function downloadBatchCsv() {
    if (!state.batchResults.length) return;
    const header = "row,sepal_length,sepal_width,petal_length,petal_width,predicted_species,confidence_pct\n";
    const body = state.batchResults
      .map(
        (r) =>
          `${r.row},${r.input.sepal_length},${r.input.sepal_width},${r.input.petal_length},${r.input.petal_width},${r.species},${r.confidence}`
      )
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `iris_svm_predictions_${state.kernel}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  /* ---------- Upload Flower Photo ---------- */
  function initPhotoUpload() {
    if (!els.photoDropzone) return;

    // Build probability bar shell inside Upload Photo result card
    els.photoProbBars.innerHTML = "";
    state.metadata.target_names.forEach((name) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-name"><i class="dot ${name}"></i>${name}</span>
        <div class="prob-track">
          <div class="prob-fill ${name}" id="photo-prob-fill-${name}"></div>
        </div>
        <span class="prob-pct" id="photo-prob-pct-${name}">0.0%</span>
      `;
      els.photoProbBars.appendChild(row);
    });

    els.photoDropzone.addEventListener("click", (e) => {
      if (e.target.closest("#photoRemoveBtn")) return;
      els.photoFileInput.click();
    });

    els.photoDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        els.photoFileInput.click();
      }
    });

    els.photoRemoveBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      els.photoFileInput.click();
    });

    els.photoFileInput.addEventListener("change", () => {
      const file = els.photoFileInput.files?.[0];
      if (file) handleSelectedPhotoFile(file);
    });

    ["dragenter", "dragover"].forEach((evtName) => {
      els.photoDropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        els.photoDropzone.classList.add("is-dragover");
      });
    });

    ["dragleave", "drop"].forEach((evtName) => {
      els.photoDropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        els.photoDropzone.classList.remove("is-dragover");
      });
    });

    els.photoDropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleSelectedPhotoFile(file);
    });

    document.querySelectorAll("[data-photo-sample]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sample = btn.dataset.photoSample;
        revokePhotoUrl();
        state.photoFile = null;
        state.photoSample = sample;
        els.photoFileInput.value = "";
        showPhotoPreview(`/static/images/${sample}.jpg`, `sample_${sample}.jpg`);
        runPhotoPrediction();
      });
    });

    els.photoPredictBtn.addEventListener("click", runPhotoPrediction);
    els.photoClearBtn.addEventListener("click", clearPhotoUpload);
  }

  function revokePhotoUrl() {
    if (state.photoObjectUrl) {
      URL.revokeObjectURL(state.photoObjectUrl);
      state.photoObjectUrl = null;
    }
  }

  function showPhotoPreview(src, name) {
    els.photoEmptyState.hidden = true;
    els.photoPreviewWrap.hidden = false;
    els.photoPreviewImg.src = src;
    els.photoFileName.textContent = name;
    els.photoPredictBtn.disabled = false;
    hideError(els.photoError);
  }

  function handleSelectedPhotoFile(file) {
    if (!file.type.startsWith("image/")) {
      showError(els.photoError, "Please choose a valid image file (JPG, PNG, WEBP, BMP).");
      return;
    }
    revokePhotoUrl();
    state.photoFile = file;
    state.photoSample = null;
    state.photoObjectUrl = URL.createObjectURL(file);
    showPhotoPreview(state.photoObjectUrl, file.name);
    runPhotoPrediction();
  }

  function clearPhotoUpload() {
    revokePhotoUrl();
    state.photoFile = null;
    state.photoSample = null;
    state.photoLastResult = null;
    els.photoFileInput.value = "";
    els.photoEmptyState.hidden = false;
    els.photoPreviewWrap.hidden = true;
    els.photoPreviewImg.src = "";
    els.photoPredictBtn.disabled = true;
    els.photoResultEmpty.hidden = false;
    els.photoResultBody.hidden = true;
    els.photoResultCard.removeAttribute("data-species");
    hideError(els.photoError);
  }

  async function runPhotoPrediction() {
    if (!state.photoFile && !state.photoSample) return;
    hideError(els.photoError);
    els.photoPredictBtn.disabled = true;
    els.photoPredictBtn.textContent = "Identifying…";

    try {
      let resp;
      if (state.photoFile) {
        const fd = new FormData();
        fd.append("image", state.photoFile);
        fd.append("kernel", state.kernel);
        resp = await fetch("/api/image_predict", { method: "POST", body: fd });
      } else {
        resp = await fetch("/api/image_predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kernel: state.kernel, sample: state.photoSample }),
        });
      }

      const data = await resp.json();
      if (!resp.ok) {
        showError(els.photoError, data.error || "Could not classify this image.");
        return;
      }
      state.photoLastResult = data;
      renderPhotoPrediction(data);
    } catch (err) {
      showError(els.photoError, `Request failed: ${err.message}`);
    } finally {
      els.photoPredictBtn.disabled = !(state.photoFile || state.photoSample);
      els.photoPredictBtn.textContent = "Identify Flower";
    }
  }

  function renderPhotoPrediction(data) {
    const pred = data.prediction;
    const info = pred.species_info;
    const vs = data.visual_summary;

    els.photoResultEmpty.hidden = true;
    els.photoResultBody.hidden = false;
    els.photoResultCard.dataset.species = pred.species;

    els.photoRefImage.src = info.image;
    els.photoRefImage.alt = info.scientific_name;
    els.photoSpecimenTag.textContent = info.scientific_name;
    els.photoSpeciesHeading.textContent = capitalize(pred.species);
    els.photoSpeciesCommon.textContent = info.common_name;
    els.photoConfidenceValue.textContent = pred.confidence.toFixed(1);
    els.photoKernelMetaLine.textContent = `${data.kernel.toUpperCase()} visual SVM · Visual match ${data.similarity_score}%`;
    els.photoSpeciesDescription.textContent = info.description;

    if (data.warning) {
      els.photoWarning.textContent = data.warning;
      els.photoWarning.hidden = false;
    } else {
      els.photoWarning.hidden = true;
      els.photoWarning.textContent = "";
    }

    els.photoVisualProfile.innerHTML = `
      <div class="vp-item">
        <span class="vp-label">Petal Color</span>
        <span class="vp-value"><i class="vp-swatch" style="background:${vs.dominant_hex}"></i>${vs.dominant_hex}</span>
      </div>
      <div class="vp-item">
        <span class="vp-label">Blue / Violet</span>
        <span class="vp-value">${vs.blue_violet_pct}%</span>
      </div>
      <div class="vp-item">
        <span class="vp-label">Magenta / Plum</span>
        <span class="vp-value">${vs.magenta_plum_pct}%</span>
      </div>
      <div class="vp-item">
        <span class="vp-label">Yellow Crest</span>
        <span class="vp-value">${vs.yellow_crest_pct}%</span>
      </div>
    `;

    state.metadata.target_names.forEach((name) => {
      const pct = pred.probabilities[name] ?? 0;
      const fill = document.getElementById(`photo-prob-fill-${name}`);
      const label = document.getElementById(`photo-prob-pct-${name}`);
      if (fill) fill.style.width = `${pct}%`;
      if (label) label.textContent = `${pct.toFixed(1)}%`;
    });

    const comp = data.kernel_comparison;
    const agreeCount = KERNEL_ORDER.filter(
      (k) => comp[k] && comp[k].species === pred.species
    ).length;
    els.photoConsensusBadge.textContent = `${agreeCount} / ${KERNEL_ORDER.length} agree`;

    els.photoConsensusGrid.innerHTML = "";
    KERNEL_ORDER.forEach((k) => {
      const entry = comp[k];
      if (!entry) return;
      const card = document.createElement("button");
      card.type = "button";
      card.className = `consensus-card${k === data.kernel ? " is-active" : ""}`;
      card.innerHTML = `
        <span class="consensus-kernel">${k}</span>
        <span class="consensus-species ${entry.species}">${entry.species}</span>
        <span class="consensus-conf">${entry.confidence.toFixed(1)}%</span>
      `;
      card.addEventListener("click", () => selectKernel(k));
      els.photoConsensusGrid.appendChild(card);
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();

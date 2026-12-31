(function () {
  "use strict";

  var KEY_STORAGE = "sluice_api_key";
  var SPARK_WINDOW_MS = 60000;
  var FOOTER_METRICS_MS = 5000;
  var MAX_RIPPLES = 64;
  var TIER_NAMES = ["RAM cached", "NVMe cold", "Prefetched", "Pinned"];
  // Basalt stone palette: lifted slate/teal for RAM, deep obsidian for NVMe,
  // muted violet for prefetched, luminous ice for pinned; heat glows into ember.
  var TIER_RGB = [
    [52, 82, 92],     // 0: RAM cached
    [22, 27, 32],     // 1: NVMe cold
    [79, 72, 148],    // 2: Prefetched
    [156, 224, 238]   // 3: Pinned
  ];

  var reducedMotionQuery = window.matchMedia
    ? window.matchMedia("(prefers-reduced-motion: reduce)")
    : { matches: false, addEventListener: null };

  var state = {
    locked: false,
    authRequired: false,
    activeTab: "cache",
    status: null,
    statusRaw: "",
    statusAbort: null,
    statusPollTimer: null,
    statusRetryTimer: null,
    expertsAbort: null,
    expertsPollTimer: null,
    expertsRetryTimer: null,
    footerTimer: null,
    expertsMode: "hex", // "hex" | "matrix" (defaults to crisp 576-cell hex lattice)
    expertsExpanded: false,
    experts: {
      available: false,
      nLayers: 0,
      nExperts: 0,
      total: 0,
      slotsUsed: 0,
      slotsTotal: 0,
      ramExperts: 0,
      nvmeExperts: 0,
      prefetchedExperts: 0,
      pinnedExperts: 0,
      routedTotal: 0,
      missesTotal: 0,
      tier: null,
      heat: null,
      rate: null,
      misses: null,
      prevRouted: null,
      prevMisses: null,
      prevRoutedTotal: -1,
      prevMissesTotal: -1,
      prevSumRouted: -1,
      lastSampleMs: 0
    },
    hexCells: [],
    hexCols: 0,
    hexRows: 0,
    hexGeom: null,
    matrixGeom: null,
    ripples: [],
    hover: null,
    rafId: 0,
    lastFrameMs: 0,
    loadingRafId: 0,
    loadingActive: false,
    loadingSparks: [],
    decodeHist: [],
    encodeHist: [],
    modelsLoaded: false,
    hasThinkingPreset: false,
    hasNonThinkingPreset: false,
    thinkingOn: true,
    chatOpen: false,
    chatMessages: [],
    chatAbort: null,
    chatBusy: false,
    metricsText: "",
    metricsLoaded: false
  };

  function el(id) {
    return document.getElementById(id);
  }

  function getApiKey() {
    try {
      return window.sessionStorage.getItem(KEY_STORAGE) || "";
    } catch (_) {
      return "";
    }
  }

  function setApiKey(key) {
    try {
      if (key) window.sessionStorage.setItem(KEY_STORAGE, key);
      else window.sessionStorage.removeItem(KEY_STORAGE);
    } catch (_) {
      // sessionStorage unavailable
    }
    updateKeyIndicator();
  }

  function updateKeyIndicator() {
    var hasKey = Boolean(getApiKey());
    el("key-dot").classList.toggle("hidden", !hasKey);
    el("btn-lock-clear").classList.toggle("hidden", !hasKey);
  }

  function authHeaders(extra) {
    var h = {};
    if (extra) {
      var keys = Object.keys(extra);
      for (var i = 0; i < keys.length; i++) h[keys[i]] = extra[keys[i]];
    }
    var key = getApiKey();
    if (key) h.Authorization = "Bearer " + key;
    return h;
  }

  function setConnBanner(msg) {
    var banner = el("conn-banner");
    if (!msg) {
      banner.classList.add("hidden");
      el("conn-banner-text").textContent = "";
    } else {
      el("conn-banner-text").textContent = msg;
      banner.classList.remove("hidden");
    }
  }

  function stopBackgroundStreams() {
    if (state.statusAbort) {
      state.statusAbort.abort();
      state.statusAbort = null;
    }
    if (state.expertsAbort) {
      state.expertsAbort.abort();
      state.expertsAbort = null;
    }
    if (state.statusPollTimer) {
      clearInterval(state.statusPollTimer);
      state.statusPollTimer = null;
    }
    if (state.statusRetryTimer) {
      clearTimeout(state.statusRetryTimer);
      state.statusRetryTimer = null;
    }
    if (state.expertsPollTimer) {
      clearInterval(state.expertsPollTimer);
      state.expertsPollTimer = null;
    }
    if (state.expertsRetryTimer) {
      clearTimeout(state.expertsRetryTimer);
      state.expertsRetryTimer = null;
    }
    if (state.footerTimer) {
      clearInterval(state.footerTimer);
      state.footerTimer = null;
    }
    setExpertStreamDot("off");
  }

  function showLockModal(errorMsg, forced) {
    if (forced) {
      state.locked = true;
      state.authRequired = true;
      stopBackgroundStreams();
    }
    var modal = el("lock-modal");
    var errEl = el("lock-error");
    var closeBtn = el("btn-lock-close");
    if (errorMsg) {
      errEl.textContent = errorMsg;
      errEl.classList.remove("hidden");
    } else {
      errEl.textContent = "";
      errEl.classList.add("hidden");
    }
    closeBtn.classList.toggle("hidden", state.locked);
    el("lock-key-input").value = "";
    updateKeyIndicator();
    modal.classList.remove("hidden");
    setTimeout(function () {
      el("lock-key-input").focus();
    }, 0);
  }

  function hideLockModal() {
    el("lock-modal").classList.add("hidden");
    el("lock-error").classList.add("hidden");
  }

  function handleUnauthorized(msg) {
    var hasKey = Boolean(getApiKey());
    showLockModal(
      msg || (hasKey ? "API key rejected (HTTP 401). Please try again." : "Authentication required. Enter your API key."),
      true
    );
  }

  function apiFetch(url, opts) {
    var options = opts ? Object.assign({}, opts) : {};
    options.headers = authHeaders(options.headers);
    options.cache = "no-store";
    return fetch(url, options).then(function (resp) {
      if (resp.status === 401) {
        handleUnauthorized();
      }
      return resp;
    });
  }

  function readSseStream(response, onEvent, signal) {
    if (!response.body || !response.body.getReader) {
      return Promise.reject(new Error("Streaming not supported"));
    }
    var reader = response.body.getReader();
    var decoder = new TextDecoder("utf-8");
    var buffer = "";
    var eventName = "";
    var dataLines = [];

    function dispatch() {
      if (dataLines.length > 0) {
        var payload = dataLines.join("\n");
        var ev = eventName || "message";
        eventName = "";
        dataLines = [];
        onEvent(ev, payload);
      } else {
        eventName = "";
      }
    }

    function pump() {
      if (signal && signal.aborted) {
        return reader.cancel().catch(function () {});
      }
      return reader.read().then(function (chunk) {
        if (chunk.done) {
          buffer += decoder.decode();
          if (buffer.length > 0) {
            var tail = buffer.replace(/\r$/, "");
            if (tail.indexOf("data:") === 0) {
              dataLines.push(tail.slice(5).replace(/^ /, ""));
            }
          }
          dispatch();
          return;
        }
        buffer += decoder.decode(chunk.value, { stream: true });
        var nl;
        while ((nl = buffer.indexOf("\n")) !== -1) {
          var line = buffer.slice(0, nl);
          buffer = buffer.slice(nl + 1);
          if (line.length > 0 && line.charCodeAt(line.length - 1) === 13) {
            line = line.slice(0, -1);
          }
          if (line === "") {
            dispatch();
          } else if (line.charAt(0) === ":") {
            // SSE comment / keepalive
          } else if (line.indexOf("event:") === 0) {
            eventName = line.slice(6).trim();
          } else if (line.indexOf("data:") === 0) {
            dataLines.push(line.slice(5).replace(/^ /, ""));
          }
        }
        return pump();
      });
    }

    return pump();
  }

  // ---- Formatting helpers

  function basename(path) {
    if (!path) return "--";
    var idx = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
    return idx >= 0 ? path.slice(idx + 1) : path;
  }

  function fmtNum(n, digits) {
    if (typeof n !== "number" || !isFinite(n)) return "--";
    return n.toFixed(digits === undefined ? 1 : digits);
  }

  function fmtInt(n) {
    if (typeof n !== "number" || !isFinite(n)) return "--";
    return Math.round(n).toLocaleString();
  }

  function fmtCompact(n) {
    if (typeof n !== "number" || !isFinite(n)) return "0";
    if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, "") + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, "") + "k";
    return String(Math.round(n));
  }

  function fmtBytesGiB(bytes) {
    if (typeof bytes !== "number" || !isFinite(bytes) || bytes < 0) return "--";
    return (bytes / 1073741824).toFixed(2) + " GiB";
  }

  function fmtBytesAuto(bytes) {
    if (typeof bytes !== "number" || !isFinite(bytes) || bytes < 0) return "--";
    if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(2) + " GiB";
    if (bytes >= 1048576) return (bytes / 1048576).toFixed(1) + " MiB";
    if (bytes >= 1024) return (bytes / 1024).toFixed(1) + " KiB";
    return Math.round(bytes) + " B";
  }

  function fmtTimestamp(sec) {
    if (typeof sec !== "number" || !isFinite(sec)) return "--";
    return new Date(sec * 1000).toLocaleTimeString([], { hour12: false });
  }

  function nowClock() {
    return new Date().toLocaleTimeString([], { hour12: false });
  }

  function niceMax(v) {
    var base = Math.max(10, v || 0);
    var p = Math.pow(10, Math.floor(Math.log(base) / Math.LN10));
    var f = base / p;
    if (f <= 1.2) return 1.2 * p;
    if (f <= 1.5) return 1.5 * p;
    if (f <= 2) return 2 * p;
    if (f <= 3) return 3 * p;
    if (f <= 5) return 5 * p;
    if (f <= 7.5) return 7.5 * p;
    return 10 * p;
  }

  function setExpertStreamDot(mode) {
    var dot = el("ex-stream-dot");
    dot.className = "stream-dot " + mode;
    dot.title =
      mode === "live"
        ? "Experts SSE stream connected"
        : mode === "poll"
          ? "Experts polling fallback active"
          : "Experts stream disconnected";
  }

  // ---- Sparklines (tall, minimal obsidian style)

  function pushSparkPoint(arr, value) {
    var now = Date.now();
    if (typeof value === "number" && isFinite(value) && value >= 0) {
      arr.push({ t: now, v: value });
    }
    var cutoff = now - SPARK_WINDOW_MS;
    while (arr.length > 0 && arr[0].t < cutoff) {
      arr.shift();
    }
  }

  function drawSparkline(canvasId, tickId, series, strokeColor, fillTop, floorMax) {
    var canvas = el(canvasId);
    if (!canvas) return;
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(10, Math.floor(rect.width));
    var h = Math.max(10, Math.floor(rect.height));
    var dpr = Math.max(1, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Hairline baseline
    ctx.strokeStyle = "#1c2228";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h - 1.5);
    ctx.lineTo(w, h - 1.5);
    ctx.stroke();

    var rawMax = floorMax || 40;
    for (var i = 0; i < series.length; i++) {
      if (series[i].v > rawMax) rawMax = series[i].v;
    }
    var maxVal = niceMax(rawMax);
    var tickEl = el(tickId);
    if (tickEl) {
      tickEl.textContent = maxVal >= 100 ? String(Math.round(maxVal)) : fmtNum(maxVal, maxVal < 15 ? 1 : 0);
    }

    if (!series.length) return;
    var now = Date.now();
    var start = now - SPARK_WINDOW_MS;
    var topPad = 14;
    var botPad = 3;

    var pts = [];
    for (var j = 0; j < series.length; j++) {
      var x = ((series[j].t - start) / SPARK_WINDOW_MS) * w;
      if (x < 0) x = 0;
      if (x > w) x = w;
      var y = h - botPad - (Math.min(series[j].v, maxVal) / maxVal) * (h - topPad - botPad);
      pts.push({ x: x, y: y });
    }
    if (pts.length === 1) {
      pts.unshift({ x: 0, y: pts[0].y });
    }

    var grad = ctx.createLinearGradient(0, topPad, 0, h - botPad);
    grad.addColorStop(0, fillTop);
    grad.addColorStop(1, "rgba(11, 13, 15, 0.02)");

    ctx.beginPath();
    ctx.moveTo(pts[0].x, h - 1.5);
    for (var k = 0; k < pts.length; k++) ctx.lineTo(pts[k].x, pts[k].y);
    ctx.lineTo(pts[pts.length - 1].x, h - 1.5);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (var m = 1; m < pts.length; m++) ctx.lineTo(pts[m].x, pts[m].y);
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  function redrawSparklines() {
    var s = state.status || {};
    var sp = s.speed || {};
    var liveDec = typeof sp.generation_live === "number";
    drawSparkline(
      "spark-decode",
      "tick-decode",
      state.decodeHist,
      liveDec ? "#ff7a3d" : "#a7b0b8",
      liveDec ? "rgba(255, 122, 61, 0.16)" : "rgba(167, 176, 184, 0.12)",
      40
    );
    drawSparkline(
      "spark-encode",
      "tick-encode",
      state.encodeHist,
      "#a7b0b8",
      "rgba(167, 176, 184, 0.09)",
      50
    );
  }

  // ---- Loading / idle hex lattice banner (matches unloaded stone-wall aesthetic)

  function drawLoadingLattice(ts) {
    if (!state.loadingActive || document.hidden) {
      state.loadingRafId = 0;
      return;
    }
    var canvas = el("loading-hex-canvas");
    var box = el("loading-banner");
    var rect = box.getBoundingClientRect();
    var w = Math.max(100, Math.floor(rect.width));
    var h = Math.max(100, Math.floor(rect.height));
    var dpr = Math.max(1, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b0d0f";
    ctx.fillRect(0, 0, w, h);

    var cols = 44;
    var rad = Math.max(10, w / (Math.sqrt(3) * (cols + 0.5)));
    var dx = Math.sqrt(3) * rad;
    var dy = 1.5 * rad;
    var rows = Math.ceil((h - rad) / dy) + 1;
    var ox = (w - dx * cols) / 2 + dx * 0.5;
    var oy = rad;

    // Seed occasional subtle ember sparks while loading
    if (!reducedMotionQuery.matches && state.loadingSparks.length < 3 && Math.random() < 0.04) {
      var sr = Math.floor(Math.random() * Math.max(1, rows - 1));
      var sc = Math.floor(Math.random() * cols);
      state.loadingSparks.push({ r: sr, c: sc, t0: ts, life: 1600 + Math.random() * 1400 });
    }
    var sparks = [];
    for (var si = 0; si < state.loadingSparks.length; si++) {
      var sp = state.loadingSparks[si];
      if (ts - sp.t0 < sp.life) sparks.push(sp);
    }
    state.loadingSparks = sparks;

    for (var r = 0; r < rows; r++) {
      for (var c = 0; c < cols; c++) {
        var cx = ox + c * dx + (r % 2 === 1 ? dx * 0.5 : 0);
        var cy = oy + r * dy;
        var hash = Math.sin(r * 12.9898 + c * 78.233) * 43758.5453;
        var n = hash - Math.floor(hash);
        var shade = 18 + Math.round(n * 24);
        var fill = "rgb(" + shade + "," + (shade + 5) + "," + (shade + 9) + ")";
        for (var k = 0; k < sparks.length; k++) {
          if (sparks[k].r === r && sparks[k].c === c) {
            var p = (ts - sparks[k].t0) / sparks[k].life;
            var a = Math.sin(p * Math.PI);
            if (a > 0.05) {
              var er = Math.round(shade + (255 - shade) * a);
              var eg = Math.round(shade + 5 + (122 - (shade + 5)) * a);
              var eb = Math.round(shade + 9 + (61 - (shade + 9)) * a);
              fill = "rgb(" + er + "," + eg + "," + eb + ")";
            }
          }
        }
        hexPath(ctx, cx, cy, Math.max(3, rad - 1.4));
        ctx.fillStyle = fill;
        ctx.fill();
      }
    }

    if (!reducedMotionQuery.matches) {
      state.loadingRafId = requestAnimationFrame(drawLoadingLattice);
    } else {
      state.loadingRafId = 0;
    }
  }

  function setLoadingBanner(show, label) {
    var banner = el("loading-banner");
    var hero = el("hero-grid");
    banner.classList.toggle("hidden", !show);
    hero.classList.toggle("hidden", show);
    if (label) el("loading-caption").textContent = label;
    if (show && !state.loadingActive) {
      state.loadingActive = true;
      state.loadingRafId = requestAnimationFrame(drawLoadingLattice);
    } else if (!show && state.loadingActive) {
      state.loadingActive = false;
      if (state.loadingRafId) {
        cancelAnimationFrame(state.loadingRafId);
        state.loadingRafId = 0;
      }
      state.loadingSparks = [];
    }
  }

  // ---- Footer totals (lightweight /metrics parse)

  function parseMetricsTotals(text) {
    var reqs = 0;
    var prompt = 0;
    var gen = 0;
    var lines = text.split("\n");
    for (var i = 0; i < lines.length; i++) {
      var ln = lines[i];
      if (!ln || ln.charAt(0) === "#") continue;
      if (ln.indexOf("sluice_requests_total{") === 0) {
        var sp = ln.lastIndexOf(" ");
        if (sp > 0) reqs += Number(ln.slice(sp + 1)) || 0;
      } else if (ln.indexOf("sluice_prompt_tokens_total ") === 0) {
        prompt = Number(ln.slice(27)) || 0;
      } else if (ln.indexOf("sluice_generated_tokens_total ") === 0) {
        gen = Number(ln.slice(30)) || 0;
      }
    }
    return { reqs: reqs, prompt: prompt, gen: gen };
  }

  function updateFooterTotals(text) {
    var tot = parseMetricsTotals(text);
    el("footer-totals").textContent =
      fmtInt(tot.reqs) + " requests · " + fmtCompact(tot.prompt) + " prompt · " + fmtCompact(tot.gen) + " output";
  }

  function refreshMetrics(silent) {
    if (!silent) el("diag-metrics").textContent = "Loading /metrics...";
    apiFetch("/metrics")
      .then(function (resp) {
        if (resp.status === 401) throw new Error("unauthorized");
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        return resp.text();
      })
      .then(function (txt) {
        state.metricsText = txt;
        state.metricsLoaded = true;
        updateFooterTotals(txt);
        if (state.activeTab === "diag" || !silent) {
          el("diag-metrics").textContent = txt || "(empty)";
        }
      })
      .catch(function (err) {
        if (!silent && err && err.message !== "unauthorized") {
          el("diag-metrics").textContent = "Failed to load /metrics: " + err.message;
        }
      });
  }

  // ---- Status rendering

  function applyStatus(s, rawJson) {
    var prevState = state.status ? state.status.state : null;
    state.status = s;
    state.statusRaw = rawJson || JSON.stringify(s, null, 2);
    setConnBanner("");

    var model = s.model || {};
    var modelFileEl = el("model-file");
    modelFileEl.textContent = basename(model.file);
    modelFileEl.title = model.file || "";

    var quantEl = el("model-quant");
    if (model.quantization) {
      quantEl.textContent = model.quantization;
      quantEl.classList.remove("hidden");
    } else {
      quantEl.classList.add("hidden");
    }

    var srvState = s.state || "starting";
    var badge = el("state-badge");
    badge.className = "state-badge state-" + srvState.replace(/[^a-z_]/gi, "");
    el("state-text").textContent = srvState;

    var mDot = el("model-dot");
    mDot.className =
      "model-dot " +
      (srvState === "busy" ? "busy" : srvState === "ready" ? "live" : srvState === "loading" || srvState === "starting" ? "loading" : "");

    var isLoading = srvState === "starting" || srvState === "loading";
    setLoadingBanner(isLoading, srvState === "loading" ? "loading model" : "starting server");

    var queueWaiting = s.queue && typeof s.queue.waiting === "number" ? s.queue.waiting : 0;
    var qPill = el("queue-pill");
    if (queueWaiting > 0) {
      el("queue-count").textContent = String(queueWaiting);
      qPill.classList.remove("hidden");
    } else {
      qPill.classList.add("hidden");
    }

    // Context meter
    var ctx = s.context || {};
    var cUsed = typeof ctx.used === "number" ? ctx.used : null;
    var cLimit = typeof ctx.limit === "number" ? ctx.limit : null;
    var cCfg = typeof ctx.configured === "number" ? ctx.configured : null;
    el("ctx-meter-val").textContent =
      (cUsed !== null ? fmtInt(cUsed) : "--") + " / " + (cLimit !== null ? fmtInt(cLimit) : "--");
    var cPct = cUsed !== null && cLimit ? Math.min(100, Math.max(0, (cUsed / cLimit) * 100)) : 0;
    el("ctx-bar-fill").style.width = cPct.toFixed(1) + "%";

    // GPU chip
    var gpu = s.gpu || {};
    var gpuChip = el("gpu-chip");
    var throttlePill = el("gpu-throttle");
    if (typeof gpu.clock_mhz === "number") {
      el("gpu-clock").textContent = Math.round(gpu.clock_mhz) + " MHz";
    } else if (s.gpu) {
      el("gpu-clock").textContent = "--";
    } else {
      el("gpu-clock").textContent = "CPU";
    }
    if (gpu.throttled === true) {
      throttlePill.classList.remove("hidden");
      gpuChip.classList.add("throttled");
      throttlePill.title = gpu.throttle_reasons || "GPU throttled";
      gpuChip.title = "Throttle reasons: " + (gpu.throttle_reasons || "unknown");
    } else {
      throttlePill.classList.add("hidden");
      gpuChip.classList.remove("throttled");
      gpuChip.title =
        gpu.throttled === false
          ? "Not throttled (" + (gpu.throttle_reasons || "none") + ")"
          : "GPU telemetry unavailable";
    }

    // Hero Column 1: DECODE
    var speed = s.speed || {};
    var decodeIsLive = typeof speed.generation_live === "number";
    var decodeVal = decodeIsLive ? speed.generation_live : speed.generation_last;
    var decValEl = el("decode-val");
    el("decode-mode").textContent = decodeIsLive ? "live" : "last request";
    decValEl.textContent = typeof decodeVal === "number" ? fmtNum(decodeVal, 1) : "-";
    decValEl.classList.toggle("idle", !decodeIsLive);
    decValEl.classList.toggle("live", decodeIsLive);
    if (typeof decodeVal === "number") pushSparkPoint(state.decodeHist, decodeVal);

    var dr = s.drafting;
    var decSub = "1 slot · " + (srvState === "busy" ? "active" : "idle");
    if (dr && typeof dr.max === "number" && dr.max > 0 && typeof dr.drafted === "number" && dr.drafted > 0) {
      var acc = typeof dr.accepted === "number" ? dr.accepted : 0;
      decSub += " · draft " + Math.round((acc / dr.drafted) * 100) + "% (" + fmtInt(acc) + "/" + fmtInt(dr.drafted) + ")";
    }
    el("decode-sub").textContent = decSub;

    // Hero Column 2: ENCODE
    var encodeVal = speed.prompt_last;
    var encValEl = el("encode-val");
    encValEl.textContent = typeof encodeVal === "number" ? fmtNum(encodeVal, encodeVal >= 100 ? 0 : 1) : "-";
    if (typeof encodeVal === "number") pushSparkPoint(state.encodeHist, encodeVal);
    var encSub =
      "context " +
      (cUsed !== null ? fmtInt(cUsed) : "--") +
      " / " +
      (cLimit !== null ? fmtInt(cLimit) : "--") +
      " tok";
    if (queueWaiting > 0) encSub += " · " + queueWaiting + " queued";
    el("encode-sub").textContent = encSub;

    if (!isLoading) redrawSparklines();

    // Hero Column 3: EXPERTS
    var ec = s.expert_cache || {};
    el("cache-hit").textContent = typeof ec.hit_rate === "number" ? fmtNum(ec.hit_rate, 1) + "%" : "-";
    var phase = ec.phase || "--";
    var phaseEl = el("cache-phase");
    phaseEl.textContent = phase;
    phaseEl.className = "phase-text" + (phase === "growing" ? " phase-growing" : phase === "released" ? " phase-released" : "");
    var szText = typeof ec.size_bytes === "number" ? (ec.size_bytes / 1073741824).toFixed(2) : "--";
    var tgtText = typeof ec.target_bytes === "number" ? (ec.target_bytes / 1073741824).toFixed(2) : "--";
    el("cache-size-text").textContent = szText + " / " + tgtText + " GiB";
    updateCacheBreakdown();

    // Tab inline badges
    var gov = s.governor;
    el("tab-meta-cache").textContent = gov ? (ec.phase || "gov on") : "fixed";
    el("tab-meta-system").textContent = typeof gpu.clock_mhz === "number" ? "1 GPU" : "CPU";

    // Detail tab: Cache & Governor
    el("d-cache-size").textContent = fmtBytesAuto(ec.size_bytes);
    el("d-cache-target").textContent = fmtBytesAuto(ec.target_bytes);
    el("d-cache-hit").textContent = typeof ec.hit_rate === "number" ? fmtNum(ec.hit_rate, 2) + "%" : "--";
    el("d-cache-phase").textContent = ec.phase || "--";
    el("d-cache-slots").textContent =
      state.experts.slotsTotal > 0 ? fmtInt(state.experts.slotsUsed) + " / " + fmtInt(state.experts.slotsTotal) : "--";

    if (gov) {
      el("d-gov-target").textContent = fmtBytesAuto(gov.target_bytes);
      el("d-gov-min").textContent = fmtBytesAuto(gov.min_cache_bytes);
      el("d-gov-shrinks").textContent = fmtInt(gov.shrinks);
      el("d-gov-grows").textContent = fmtInt(gov.grows);
      el("d-gov-dropped").textContent = fmtInt(gov.restore_points_dropped);
    } else {
      el("d-gov-target").textContent = "off";
      el("d-gov-min").textContent = "--";
      el("d-gov-shrinks").textContent = "--";
      el("d-gov-grows").textContent = "--";
      el("d-gov-dropped").textContent = "--";
    }

    var rp = s.restore_points || {};
    el("d-rp-count").textContent = typeof rp.count === "number" ? fmtInt(rp.count) : "--";
    el("d-rp-bytes").textContent = fmtBytesAuto(rp.bytes);
    el("d-rp-budget").textContent = fmtBytesAuto(rp.budget_bytes);
    el("d-rp-point").textContent = fmtBytesAuto(rp.point_bytes);

    renderCacheEvents(ec.events);

    // Detail tab: System & Hardware
    el("d-gpu-clock").textContent = typeof gpu.clock_mhz === "number" ? Math.round(gpu.clock_mhz) + " MHz" : "--";
    el("d-gpu-throttled").textContent =
      gpu.throttled === true ? "yes" : gpu.throttled === false ? "no" : "--";
    el("d-gpu-reasons").textContent = gpu.throttle_reasons || "--";

    var mem = s.memory || {};
    el("d-mem-avail").textContent = fmtBytesGiB(mem.available_bytes);
    el("d-mem-cgroup").textContent =
      typeof mem.cgroup_limit_bytes === "number" ? fmtBytesGiB(mem.cgroup_limit_bytes) : "unlimited";
    el("d-ctx-used").textContent = cUsed !== null ? fmtInt(cUsed) + " tok" : "--";
    el("d-ctx-limit").textContent = cLimit !== null ? fmtInt(cLimit) + " tok" : "--";
    el("d-ctx-cfg").textContent = cCfg !== null ? fmtInt(cCfg) + " tok" : "--";

    el("d-queue").textContent = fmtInt(queueWaiting);
    var th = s.thinking || {};
    el("d-think-def").textContent = th.default || "--";
    el("d-think-levels").textContent = Array.isArray(th.levels) && th.levels.length ? th.levels.join(", ") : "--";
    if (dr && typeof dr.max === "number" && dr.max > 0) {
      el("d-draft-max").textContent = String(dr.max);
      el("d-draft-stats").textContent = fmtInt(dr.drafted || 0) + " / " + fmtInt(dr.accepted || 0);
    } else {
      el("d-draft-max").textContent = "off";
      el("d-draft-stats").textContent = "--";
    }

    // Diagnostics JSON
    try {
      el("diag-status").textContent = JSON.stringify(s, null, 2);
    } catch (_) {
      el("diag-status").textContent = state.statusRaw;
    }

    // Pinned footer status line
    var parts = [nowClock(), "engine", srvState];
    if (ec.size_bytes >= 0) parts.push("cache " + szText + " / " + tgtText + " GiB");
    if (typeof gpu.clock_mhz === "number") {
      parts.push("GPU " + Math.round(gpu.clock_mhz) + " MHz" + (gpu.throttled ? " (throttled)" : ""));
    }
    el("footer-status").textContent = parts.join("  ·  ");

    if (prevState === "busy" && srvState !== "busy") {
      refreshMetrics(true);
    }
  }

  function renderCacheEvents(events) {
    var tbody = el("cache-events-body");
    tbody.textContent = "";
    if (!Array.isArray(events) || events.length === 0) {
      var emptyRow = document.createElement("tr");
      var td = document.createElement("td");
      td.colSpan = 3;
      td.className = "muted-cell";
      td.textContent = "No events reported yet.";
      emptyRow.appendChild(td);
      tbody.appendChild(emptyRow);
      return;
    }
    var sorted = events.slice().sort(function (a, b) {
      return (b.time || 0) - (a.time || 0);
    });
    for (var i = 0; i < sorted.length; i++) {
      var ev = sorted[i];
      var tr = document.createElement("tr");

      var tdTime = document.createElement("td");
      tdTime.className = "mono";
      tdTime.textContent = fmtTimestamp(ev.time);
      if (typeof ev.time === "number") tdTime.title = String(ev.time);

      var tdKind = document.createElement("td");
      var pill = document.createElement("span");
      var k = String(ev.kind || "event");
      pill.className = "ev-kind ev-" + k.replace(/[^a-z-]/gi, "");
      pill.textContent = k;
      tdKind.appendChild(pill);

      var tdSize = document.createElement("td");
      tdSize.className = "mono num";
      tdSize.textContent = fmtBytesAuto(ev.size_bytes);

      tr.appendChild(tdTime);
      tr.appendChild(tdKind);
      tr.appendChild(tdSize);
      tbody.appendChild(tr);
    }
  }

  function updateCacheBreakdown() {
    var ex = state.experts;
    if (ex.available && ex.total > 0) {
      var tot = ex.ramExperts + ex.nvmeExperts + ex.prefetchedExperts + ex.pinnedExperts;
      if (tot > 0) {
        var ramPct = ((ex.ramExperts + ex.pinnedExperts) / tot) * 100;
        var pfPct = (ex.prefetchedExperts / tot) * 100;
        var nvmePct = (ex.nvmeExperts / tot) * 100;
        el("brk-ram").textContent = fmtNum(ramPct, 1) + "%";
        el("brk-prefetch").textContent = fmtNum(pfPct, 1) + "%";
        el("brk-nvme").textContent = fmtNum(nvmePct, 1) + "%";
      }
      el("d-cache-tiers").textContent =
        fmtInt(ex.ramExperts) + " / " + fmtInt(ex.prefetchedExperts) + " / " + fmtInt(ex.pinnedExperts) + " / " + fmtInt(ex.nvmeExperts);
      updateExpertsCaption();
      return;
    }
    el("brk-ram").textContent = "--";
    el("brk-prefetch").textContent = "--";
    el("brk-nvme").textContent = "--";
    el("d-cache-tiers").textContent = "--";
    el("experts-caption").textContent = "Waiting for telemetry";
  }

  function updateExpertsCaption() {
    var ex = state.experts;
    if (!ex.available || ex.total <= 0) {
      el("experts-caption").textContent = "Waiting for telemetry";
      return;
    }
    if (state.expertsMode === "hex") {
      var perCell = state.hexCells.length > 0 ? Math.max(1, Math.round(ex.total / state.hexCells.length)) : 1;
      el("experts-caption").textContent = perCell + " experts/cell · Glow: active · Amber: NVMe miss";
    } else {
      el("experts-caption").textContent = ex.nLayers + " layers × " + ex.nExperts + " experts · Glow: active · Amber: NVMe miss";
    }
  }

  // ---- Status stream + fallback polling

  function fetchStatusOnce() {
    return apiFetch("/v1/sluice/status").then(function (resp) {
      if (resp.status === 401) throw new Error("unauthorized");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      return resp.text().then(function (txt) {
        applyStatus(JSON.parse(txt), txt);
        return true;
      });
    });
  }

  function startStatusPolling() {
    if (state.statusPollTimer || state.locked) return;
    state.statusPollTimer = setInterval(function () {
      if (state.locked || document.hidden) return;
      fetchStatusOnce().catch(function (err) {
        if (err && err.message !== "unauthorized") {
          setConnBanner("Reconnecting to server status...");
        }
      });
    }, 1000);
  }

  function stopStatusPolling() {
    if (state.statusPollTimer) {
      clearInterval(state.statusPollTimer);
      state.statusPollTimer = null;
    }
  }

  function startStatusStream() {
    if (state.locked || state.statusAbort) return;
    var ac = new AbortController();
    state.statusAbort = ac;

    apiFetch("/v1/sluice/events", {
      headers: { Accept: "text/event-stream" },
      signal: ac.signal
    })
      .then(function (resp) {
        if (resp.status === 401) throw new Error("unauthorized");
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        stopStatusPolling();
        return readSseStream(
          resp,
          function (_, data) {
            try {
              applyStatus(JSON.parse(data), data);
            } catch (_) {
              // ignore malformed event
            }
          },
          ac.signal
        );
      })
      .then(function () {
        if (ac.signal.aborted || state.locked) return;
        state.statusAbort = null;
        startStatusPolling();
        state.statusRetryTimer = setTimeout(startStatusStream, 4000);
      })
      .catch(function (err) {
        if (ac.signal.aborted || state.locked) return;
        state.statusAbort = null;
        if (err && err.message === "unauthorized") return;
        startStatusPolling();
        state.statusRetryTimer = setTimeout(startStatusStream, 5000);
      });
  }

  // ---- Active Experts telemetry & visualizer

  function rebuildHexGrouping() {
    var ex = state.experts;
    var total = ex.total;
    if (!total) {
      state.hexCells = [];
      state.hexCols = 0;
      state.hexRows = 0;
      return;
    }
    var target = Math.min(576, total);
    var cols = Math.min(36, target);
    var rows = Math.ceil(target / cols);
    if (cols * rows > 576) {
      cols = 36;
      rows = 16;
    }
    var nCells = Math.min(576, cols * rows);
    var cells = new Array(nCells);
    for (var i = 0; i < nCells; i++) {
      var start = Math.floor((i * total) / nCells);
      var end = Math.floor(((i + 1) * total) / nCells);
      if (end <= start) end = Math.min(total, start + 1);
      var l0 = Math.floor(start / ex.nExperts);
      var e0 = start % ex.nExperts;
      var l1 = Math.floor((end - 1) / ex.nExperts);
      var e1 = (end - 1) % ex.nExperts;
      cells[i] = {
        start: start,
        end: end,
        l0: l0,
        e0: e0,
        l1: l1,
        e1: e1,
        tier: 1,
        heat: 0,
        rate: 0,
        misses: 0,
        cx: 0,
        cy: 0
      };
    }
    state.hexCols = cols;
    state.hexRows = rows;
    state.hexCells = cells;
  }

  function addRipple(idx, lay, exp, strength) {
    if (reducedMotionQuery.matches) return;
    if (state.ripples.length >= MAX_RIPPLES) state.ripples.shift();
    state.ripples.push({
      idx: idx,
      lay: lay,
      exp: exp,
      age: 0,
      life: 0.9,
      strength: Math.min(1, 0.35 + strength * 0.25)
    });
  }

  function showExpertsEmpty(title, sub) {
    el("experts-empty-title").textContent = title;
    el("experts-empty-sub").textContent = sub;
    el("experts-empty").classList.remove("hidden");
  }

  function hideExpertsEmpty() {
    el("experts-empty").classList.add("hidden");
  }

  function applyExpertsPayload(d) {
    var ex = state.experts;
    if (!d || d.available === false) {
      ex.available = false;
      ex.slotsUsed = d && typeof d.slots_used === "number" ? d.slots_used : 0;
      ex.slotsTotal = d && typeof d.slots_total === "number" ? d.slots_total : 0;
      showExpertsEmpty(
        "Expert telemetry unavailable",
        "The active model is not running with an expert cache or telemetry is disabled."
      );
      updateCacheBreakdown();
      scheduleExpertsRedraw();
      return;
    }

    var nLayers = d.n_layers | 0;
    var nExperts = d.n_experts | 0;
    var total = nLayers * nExperts;
    if (total <= 0 || typeof d.tier !== "string" || d.tier.length < total) {
      return;
    }

    var now = performance.now();
    var dt = ex.lastSampleMs > 0 ? Math.max(0.05, Math.min(10, (now - ex.lastSampleMs) / 1000)) : 0.25;
    ex.lastSampleMs = now;

    var resized = ex.total !== total || ex.nLayers !== nLayers || ex.nExperts !== nExperts;
    if (resized) {
      ex.nLayers = nLayers;
      ex.nExperts = nExperts;
      ex.total = total;
      ex.tier = new Uint8Array(total);
      ex.heat = new Float32Array(total);
      ex.rate = new Float32Array(total);
      ex.misses = new Uint32Array(total);
      ex.prevRouted = new Uint32Array(total);
      ex.prevMisses = new Uint32Array(total);
      ex.prevRoutedTotal = -1;
      ex.prevMissesTotal = -1;
      ex.prevSumRouted = -1;
      state.ripples = [];
      rebuildHexGrouping();
    }

    var tierStr = d.tier;
    var routedArr = Array.isArray(d.routed) ? d.routed : null;
    var missesArr = Array.isArray(d.misses) ? d.misses : null;

    var sumRouted = 0;
    if (routedArr) {
      for (var sIdx = 0; sIdx < total; sIdx++) sumRouted += routedArr[sIdx] || 0;
    }

    var totalDelta = ex.prevRoutedTotal >= 0 ? (d.routed_total || 0) - ex.prevRoutedTotal : -1;
    var isDeltaMode = false;
    if (ex.prevRoutedTotal < 0) {
      isDeltaMode = true;
    } else if (sumRouted < ex.prevSumRouted) {
      isDeltaMode = true;
    } else if (totalDelta >= 0 && sumRouted <= totalDelta * 1.15 + 1) {
      isDeltaMode = true;
    } else if (routedArr && total > 0 && (routedArr[0] || 0) < ex.prevRouted[0]) {
      isDeltaMode = true;
    }

    var rippleCount = 0;
    for (var i = 0; i < total; i++) {
      var code = tierStr.charCodeAt(i) - 48;
      ex.tier[i] = code >= 0 && code <= 3 ? code : 1;

      var rRaw = routedArr ? routedArr[i] || 0 : 0;
      var mRaw = missesArr ? missesArr[i] || 0 : 0;
      var rDelta = isDeltaMode ? rRaw : rRaw >= ex.prevRouted[i] ? rRaw - ex.prevRouted[i] : rRaw;
      var mDelta = isDeltaMode ? mRaw : mRaw >= ex.prevMisses[i] ? mRaw - ex.prevMisses[i] : mRaw;

      ex.prevRouted[i] = rRaw;
      ex.prevMisses[i] = mRaw;
      ex.misses[i] = mDelta;

      var instRate = rDelta / dt;
      ex.rate[i] = ex.rate[i] * 0.45 + instRate * 0.55;
      if (rDelta > 0) {
        var boost = Math.min(1, 0.35 + Math.log1p(rDelta) * 0.35);
        if (boost > ex.heat[i]) ex.heat[i] = boost;
      }
      if (mDelta > 0 && rippleCount < 6) {
        var lay = Math.floor(i / nExperts);
        var exp = i % nExperts;
        addRipple(i, lay, exp, mDelta);
        rippleCount++;
      }
    }

    ex.prevSumRouted = sumRouted;
    ex.prevRoutedTotal = typeof d.routed_total === "number" ? d.routed_total : sumRouted;
    ex.prevMissesTotal = typeof d.misses_total === "number" ? d.misses_total : 0;
    ex.available = true;
    ex.slotsUsed = typeof d.slots_used === "number" ? d.slots_used : 0;
    ex.slotsTotal = typeof d.slots_total === "number" ? d.slots_total : 0;
    ex.ramExperts = typeof d.ram_experts === "number" ? d.ram_experts : 0;
    ex.nvmeExperts = typeof d.nvme_experts === "number" ? d.nvme_experts : 0;
    ex.prefetchedExperts = typeof d.prefetched_experts === "number" ? d.prefetched_experts : 0;
    ex.pinnedExperts = typeof d.pinned_experts === "number" ? d.pinned_experts : 0;
    ex.routedTotal = typeof d.routed_total === "number" ? d.routed_total : 0;
    ex.missesTotal = typeof d.misses_total === "number" ? d.misses_total : 0;

    hideExpertsEmpty();

    el("ex-slots").textContent = fmtInt(ex.slotsUsed) + " / " + fmtInt(ex.slotsTotal);
    el("ex-dims").textContent = ex.nLayers + "×" + ex.nExperts;
    el("ex-routed").textContent = fmtInt(ex.routedTotal);
    el("ex-misses").textContent = fmtInt(ex.missesTotal);
    el("d-cache-slots").textContent = fmtInt(ex.slotsUsed) + " / " + fmtInt(ex.slotsTotal);

    updateCacheBreakdown();
    scheduleExpertsRedraw();
  }

  function fetchExpertsOnce() {
    return apiFetch("/v1/sluice/experts").then(function (resp) {
      if (resp.status === 401) throw new Error("unauthorized");
      if (resp.status === 404) {
        showExpertsEmpty("Expert telemetry endpoint not present", "This server build does not expose /v1/sluice/experts.");
        setExpertStreamDot("off");
        return false;
      }
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      return resp.json().then(function (data) {
        applyExpertsPayload(data);
        return true;
      });
    });
  }

  function startExpertsPolling() {
    if (state.expertsPollTimer || state.locked) return;
    setExpertStreamDot("poll");
    fetchExpertsOnce().catch(function () {});
    state.expertsPollTimer = setInterval(function () {
      if (state.locked || document.hidden) return;
      fetchExpertsOnce().catch(function () {});
    }, 1000);
  }

  function stopExpertsPolling() {
    if (state.expertsPollTimer) {
      clearInterval(state.expertsPollTimer);
      state.expertsPollTimer = null;
    }
  }

  function startExpertsStream() {
    if (state.locked || state.expertsAbort) return;
    var ac = new AbortController();
    state.expertsAbort = ac;

    apiFetch("/v1/sluice/experts/stream", {
      headers: { Accept: "text/event-stream" },
      signal: ac.signal
    })
      .then(function (resp) {
        if (resp.status === 401) throw new Error("unauthorized");
        if (resp.status === 404) {
          showExpertsEmpty("Expert telemetry endpoint not present", "This server build does not expose /v1/sluice/experts/stream.");
          setExpertStreamDot("off");
          state.expertsAbort = null;
          return null;
        }
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        stopExpertsPolling();
        setExpertStreamDot("live");
        return readSseStream(
          resp,
          function (_, data) {
            try {
              applyExpertsPayload(JSON.parse(data));
            } catch (_) {
              // ignore malformed event
            }
          },
          ac.signal
        );
      })
      .then(function (res) {
        if (res === null || ac.signal.aborted || state.locked) return;
        state.expertsAbort = null;
        startExpertsPolling();
        state.expertsRetryTimer = setTimeout(startExpertsStream, 5000);
      })
      .catch(function (err) {
        if (ac.signal.aborted || state.locked) return;
        state.expertsAbort = null;
        if (err && err.message === "unauthorized") return;
        startExpertsPolling();
        state.expertsRetryTimer = setTimeout(startExpertsStream, 6000);
      });
  }

  // ---- Canvas drawing

  function blendColor(baseRgb, heat, miss) {
    var r = baseRgb[0];
    var g = baseRgb[1];
    var b = baseRgb[2];
    if (heat > 0.01) {
      // Ember glow: shift warm toward #ff7a3d / #ffaa70 as routing heats up
      var t = Math.min(1, heat * 0.9);
      r = Math.min(255, Math.round(r + (255 - r) * t * 0.85));
      g = Math.min(255, Math.round(g + (138 - g) * t * 0.72));
      b = Math.min(255, Math.round(b + (68 - b) * t * 0.45));
    }
    if (miss) {
      r = 255;
      g = 122;
      b = 61;
    }
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function hexPath(ctx, cx, cy, rad) {
    ctx.beginPath();
    for (var i = 0; i < 6; i++) {
      var ang = (Math.PI / 3) * i - Math.PI / 6;
      var px = cx + rad * Math.cos(ang);
      var py = cy + rad * Math.sin(ang);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }

  function resizeExpertsCanvas() {
    var canvas = el("experts-canvas");
    var stage = el("experts-stage");
    var rect = stage.getBoundingClientRect();
    var w = Math.max(100, Math.floor(rect.width));
    var h = Math.max(100, Math.floor(rect.height));
    var dpr = Math.max(1, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    return { w: w, h: h, dpr: dpr };
  }

  function drawExperts(dt) {
    var canvas = el("experts-canvas");
    var dims = resizeExpertsCanvas();
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dprScale(dims.dpr), 0, 0, dprScale(dims.dpr), 0, 0);
    ctx.fillStyle = "#0b0d0f";
    ctx.fillRect(0, 0, dims.w, dims.h);

    var ex = state.experts;
    if (!ex.available || ex.total <= 0) return false;

    var hasActiveAnim = false;
    var decay = dt > 0 && !reducedMotionQuery.matches ? Math.exp(-dt * 2.4) : 1;
    if (dt > 0 && !reducedMotionQuery.matches) {
      for (var d = 0; d < ex.total; d++) {
        if (ex.heat[d] > 0.01) {
          ex.heat[d] *= decay;
          if (ex.heat[d] > 0.01) hasActiveAnim = true;
          else ex.heat[d] = 0;
        }
      }
    }

    var padLeft = 30;
    var padRight = 6;
    var padTop = 6;
    var padBottom = 18;

    if (state.expertsMode === "matrix") {
      var plotW = Math.max(20, dims.w - padLeft - padRight);
      var plotH = Math.max(20, dims.h - padTop - padBottom);
      var cw = plotW / ex.nExperts;
      var ch = plotH / ex.nLayers;
      var gap = cw >= 4 && ch >= 4 ? 1 : 0;
      state.matrixGeom = { x: padLeft, y: padTop, w: plotW, h: plotH, cw: cw, ch: ch };

      for (var lay = 0; lay < ex.nLayers; lay++) {
        var y = padTop + lay * ch;
        var rowOff = lay * ex.nExperts;
        for (var exp = 0; exp < ex.nExperts; exp++) {
          var idx = rowOff + exp;
          var t = ex.tier[idx];
          var heat = ex.heat[idx];
          var isMiss = ex.misses[idx] > 0 && heat > 0.15;
          ctx.fillStyle = blendColor(TIER_RGB[t] || TIER_RGB[1], heat, isMiss);
          ctx.fillRect(
            padLeft + exp * cw,
            y,
            Math.max(1, cw - gap),
            Math.max(1, ch - gap)
          );
        }
      }

      ctx.fillStyle = "#5f6b76";
      ctx.font = '10px "Geist Mono", ui-monospace, monospace';
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      var yTicks = [0, Math.floor((ex.nLayers - 1) / 2), ex.nLayers - 1];
      for (var yt = 0; yt < yTicks.length; yt++) {
        var ly = yTicks[yt];
        ctx.fillText("L" + ly, padLeft - 5, padTop + (ly + 0.5) * ch);
      }
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      var xTicks = [0, Math.floor(ex.nExperts / 4), Math.floor(ex.nExperts / 2), Math.floor((ex.nExperts * 3) / 4), ex.nExperts - 1];
      for (var xt = 0; xt < xTicks.length; xt++) {
        var exi = xTicks[xt];
        ctx.fillText("E" + exi, padLeft + (exi + 0.5) * cw, padTop + plotH + 4);
      }

      if (state.hover && state.hover.mode === "matrix") {
        var hl = state.hover.layer;
        var he = state.hover.expert;
        ctx.strokeStyle = "#e9ecee";
        ctx.lineWidth = 1.4;
        ctx.strokeRect(padLeft + he * cw - 0.5, padTop + hl * ch - 0.5, Math.max(2, cw + 1), Math.max(2, ch + 1));
      }
    } else {
      // Compact 576-cell Hex Lattice (dark basalt columns aesthetic)
      var cols = state.hexCols;
      var rows = state.hexRows;
      var cells = state.hexCells;
      var availW = dims.w - 4;
      var availH = dims.h - 4;
      var radW = availW / (Math.sqrt(3) * (cols + 0.5));
      var radH = availH / (1.5 * rows + 0.5);
      var rad = Math.max(3, Math.min(radW, radH));
      var dx = Math.sqrt(3) * rad;
      var dy = 1.5 * rad;
      var gridW = dx * (cols + 0.5);
      var gridH = dy * (rows - 1) + 2 * rad;
      var ox = (dims.w - gridW) / 2 + dx * 0.5;
      var oy = (dims.h - gridH) / 2 + rad;
      state.hexGeom = { ox: ox, oy: oy, dx: dx, dy: dy, rad: rad, cols: cols, rows: rows };

      for (var ci = 0; ci < cells.length; ci++) {
        var cell = cells[ci];
        var counts = [0, 0, 0, 0];
        var maxHeat = 0;
        var sumRate = 0;
        var sumMiss = 0;
        for (var k = cell.start; k < cell.end; k++) {
          counts[ex.tier[k]]++;
          if (ex.heat[k] > maxHeat) maxHeat = ex.heat[k];
          sumRate += ex.rate[k];
          sumMiss += ex.misses[k];
        }
        var domTier = 1;
        if (counts[3] > 0) domTier = 3;
        else if (counts[2] >= counts[0] && counts[2] > 0 && counts[2] >= counts[1] * 0.4) domTier = 2;
        else if (counts[0] >= counts[1]) domTier = 0;
        cell.tier = domTier;
        cell.heat = maxHeat;
        cell.rate = sumRate;
        cell.misses = sumMiss;

        var row = Math.floor(ci / cols);
        var col = ci % cols;
        var cx = ox + col * dx + (row % 2 === 1 ? dx * 0.5 : 0);
        var cy = oy + row * dy;
        cell.cx = cx;
        cell.cy = cy;

        hexPath(ctx, cx, cy, Math.max(1.8, rad - 0.9));
        ctx.fillStyle = blendColor(TIER_RGB[domTier], maxHeat, sumMiss > 0 && maxHeat > 0.15);
        ctx.fill();
        if (domTier === 0 && maxHeat < 0.05) {
          ctx.strokeStyle = "rgba(138, 214, 226, 0.12)";
          ctx.lineWidth = 0.6;
          ctx.stroke();
        }
        if (state.hover && state.hover.mode === "hex" && state.hover.index === ci) {
          ctx.strokeStyle = "#e9ecee";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }
    }

    // NVMe miss ember ripples
    if (!reducedMotionQuery.matches && state.ripples.length > 0) {
      var alive = [];
      for (var ri = 0; ri < state.ripples.length; ri++) {
        var rp = state.ripples[ri];
        rp.age += dt;
        if (rp.age >= rp.life) continue;
        alive.push(rp);
        var prog = rp.age / rp.life;
        var rx = -1;
        var ry = -1;
        if (state.expertsMode === "matrix" && state.matrixGeom) {
          rx = padLeft + (rp.exp + 0.5) * state.matrixGeom.cw;
          ry = padTop + (rp.lay + 0.5) * state.matrixGeom.ch;
        } else if (state.expertsMode === "hex" && state.hexCells.length > 0) {
          var hIdx = Math.min(state.hexCells.length - 1, Math.floor((rp.idx * state.hexCells.length) / ex.total));
          var hc = state.hexCells[hIdx];
          if (hc && typeof hc.cx === "number") {
            rx = hc.cx;
            ry = hc.cy;
          }
        }
        if (rx < 0 || ry < 0) continue;
        var rr = 3 + prog * 24;
        ctx.beginPath();
        ctx.arc(rx, ry, rr, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255, 122, 61, " + ((1 - prog) * rp.strength).toFixed(3) + ")";
        ctx.lineWidth = 1.6 * (1 - prog * 0.5);
        ctx.stroke();
      }
      state.ripples = alive;
      if (alive.length > 0) hasActiveAnim = true;
    }

    return hasActiveAnim;
  }

  function dprScale(dpr) {
    return dpr;
  }

  function animationTick(ts) {
    state.rafId = 0;
    if (document.hidden || reducedMotionQuery.matches) return;
    var dt = state.lastFrameMs > 0 ? Math.min(0.1, (ts - state.lastFrameMs) / 1000) : 0.016;
    state.lastFrameMs = ts;
    var more = drawExperts(dt);
    if (more) {
      state.rafId = requestAnimationFrame(animationTick);
    } else {
      state.lastFrameMs = 0;
    }
  }

  function scheduleExpertsRedraw() {
    if (document.hidden || state.loadingActive) return;
    if (reducedMotionQuery.matches) {
      drawExperts(0);
      return;
    }
    if (!state.rafId) {
      state.lastFrameMs = 0;
      state.rafId = requestAnimationFrame(animationTick);
    }
  }

  // ---- Hover tooltip for visualizer

  function positionTooltip(clientX, clientY, text) {
    var tip = el("experts-tooltip");
    tip.textContent = text;
    tip.classList.remove("hidden");
    var rect = tip.getBoundingClientRect();
    var left = clientX + 14;
    var top = clientY + 14;
    if (left + rect.width > window.innerWidth - 10) left = clientX - rect.width - 14;
    if (top + rect.height > window.innerHeight - 10) top = clientY - rect.height - 14;
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = Math.max(8, top) + "px";
  }

  function hideTooltip() {
    el("experts-tooltip").classList.add("hidden");
    if (state.hover) {
      state.hover = null;
      scheduleExpertsRedraw();
    }
  }

  function handleExpertsHover(ev) {
    var ex = state.experts;
    if (!ex.available || ex.total <= 0) {
      hideTooltip();
      return;
    }
    var canvas = el("experts-canvas");
    var rect = canvas.getBoundingClientRect();
    var x = ev.clientX - rect.left;
    var y = ev.clientY - rect.top;

    if (state.expertsMode === "matrix" && state.matrixGeom) {
      var g = state.matrixGeom;
      if (x < g.x || y < g.y || x >= g.x + g.w || y >= g.y + g.h) {
        hideTooltip();
        return;
      }
      var lay = Math.min(ex.nLayers - 1, Math.max(0, Math.floor((y - g.y) / g.ch)));
      var exp = Math.min(ex.nExperts - 1, Math.max(0, Math.floor((x - g.x) / g.cw)));
      var idx = lay * ex.nExperts + exp;
      state.hover = { mode: "matrix", layer: lay, expert: exp };
      var tName = TIER_NAMES[ex.tier[idx]] || "Unknown";
      positionTooltip(
        ev.clientX,
        ev.clientY,
        "Layer " + lay + " · Expert " + exp + " · " + tName + " · " + fmtNum(ex.rate[idx], 1) + "/s · " + ex.misses[idx] + " misses"
      );
      scheduleExpertsRedraw();
    } else if (state.expertsMode === "hex" && state.hexGeom) {
      var hg = state.hexGeom;
      var best = -1;
      var bestDist = hg.rad * hg.rad * 1.1;
      for (var i = 0; i < state.hexCells.length; i++) {
        var c = state.hexCells[i];
        var ddx = x - c.cx;
        var ddy = y - c.cy;
        var dist = ddx * ddx + ddy * ddy;
        if (dist < bestDist) {
          bestDist = dist;
          best = i;
        }
      }
      if (best < 0) {
        hideTooltip();
        return;
      }
      var cell = state.hexCells[best];
      state.hover = { mode: "hex", index: best };
      var layRange = cell.l0 === cell.l1 ? "Layer " + cell.l0 : "Layers " + cell.l0 + "–" + cell.l1;
      var expRange =
        cell.l0 === cell.l1
          ? "Experts " + cell.e0 + "–" + cell.e1
          : "E" + cell.e0 + "–E" + cell.e1;
      positionTooltip(
        ev.clientX,
        ev.clientY,
        layRange + " · " + expRange + " · " + (TIER_NAMES[cell.tier] || "Unknown") + " · " + fmtNum(cell.rate, 1) + "/s · " + cell.misses + " misses"
      );
      scheduleExpertsRedraw();
    }
  }

  // ---- Tabs & Diagnostics

  function switchTab(tab) {
    state.activeTab = tab;
    var btns = document.querySelectorAll(".tab-btn");
    for (var i = 0; i < btns.length; i++) {
      var active = btns[i].getAttribute("data-tab") === tab;
      btns[i].classList.toggle("active", active);
      btns[i].setAttribute("aria-selected", active ? "true" : "false");
    }
    el("panel-cache").classList.toggle("hidden", tab !== "cache");
    el("panel-system").classList.toggle("hidden", tab !== "system");
    el("panel-diag").classList.toggle("hidden", tab !== "diag");
    if (tab === "diag" && !state.metricsLoaded) {
      refreshMetrics(false);
    }
  }

  function copyText(text, btn) {
    if (!navigator.clipboard || !navigator.clipboard.writeText) return;
    var orig = btn.textContent;
    navigator.clipboard.writeText(text).then(function () {
      btn.textContent = "Copied";
      setTimeout(function () {
        btn.textContent = orig;
      }, 1200);
    }).catch(function () {});
  }

  // ---- Chat drawer

  function updateChatModelPill() {
    var model = "sluice";
    if (state.thinkingOn && state.hasThinkingPreset) model = "sluice:thinking";
    else if (!state.thinkingOn && state.hasNonThinkingPreset) model = "sluice:non-thinking";
    el("chat-model-pill").textContent =
      model + (!state.hasThinkingPreset && !state.hasNonThinkingPreset ? (state.thinkingOn ? " · think" : " · no-think") : "");
  }

  function fetchModels() {
    apiFetch("/v1/models")
      .then(function (resp) {
        if (!resp.ok) return null;
        return resp.json();
      })
      .then(function (data) {
        if (!data || !Array.isArray(data.data)) return;
        state.modelsLoaded = true;
        state.hasThinkingPreset = false;
        state.hasNonThinkingPreset = false;
        for (var i = 0; i < data.data.length; i++) {
          var id = data.data[i] && data.data[i].id;
          if (id === "sluice:thinking") state.hasThinkingPreset = true;
          if (id === "sluice:non-thinking") state.hasNonThinkingPreset = true;
        }
        updateChatModelPill();
      })
      .catch(function () {});
  }

  function setChatOpen(open) {
    state.chatOpen = open;
    var drawer = el("chat-drawer");
    drawer.classList.toggle("open", open);
    drawer.setAttribute("aria-hidden", open ? "false" : "true");
    el("chat-backdrop").classList.toggle("hidden", !open);
    el("btn-chat-toggle").setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      if (!state.modelsLoaded) fetchModels();
      setTimeout(function () {
        el("chat-input").focus();
      }, 50);
    }
  }

  function setThinkingMode(on) {
    state.thinkingOn = on;
    el("btn-think-on").classList.toggle("active", on);
    el("btn-think-on").setAttribute("aria-pressed", on ? "true" : "false");
    el("btn-think-off").classList.toggle("active", !on);
    el("btn-think-off").setAttribute("aria-pressed", !on ? "true" : "false");
    updateChatModelPill();
  }

  function renderMarkdownSafe(targetEl, text) {
    if (globalThis.SluiceMD && typeof globalThis.SluiceMD.render === "function") {
      targetEl.innerHTML = globalThis.SluiceMD.render(text);
    } else {
      targetEl.textContent = text;
    }
  }

  function scrollChatBottom() {
    var box = el("chat-messages");
    box.scrollTop = box.scrollHeight;
  }

  function appendUserMessage(text) {
    el("chat-welcome").classList.add("hidden");
    var wrap = document.createElement("div");
    wrap.className = "msg msg-user";
    var bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    el("chat-messages").appendChild(wrap);
    scrollChatBottom();
  }

  function createAssistantMessage() {
    el("chat-welcome").classList.add("hidden");
    var wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";

    var thinkDetails = document.createElement("details");
    thinkDetails.className = "thinking-box hidden";
    var thinkSum = document.createElement("summary");
    thinkSum.textContent = "Thinking";
    var thinkBody = document.createElement("div");
    thinkBody.className = "thinking-body";
    thinkDetails.appendChild(thinkSum);
    thinkDetails.appendChild(thinkBody);

    var bubble = document.createElement("div");
    bubble.className = "msg-bubble md-content";

    var meta = document.createElement("div");
    meta.className = "msg-meta mono hidden";

    var userToggledThink = false;
    thinkDetails.addEventListener("toggle", function () {
      if (thinkDetails.dataset.programmatic === "1") {
        thinkDetails.dataset.programmatic = "";
        return;
      }
      userToggledThink = true;
    });

    wrap.appendChild(thinkDetails);
    wrap.appendChild(bubble);
    wrap.appendChild(meta);
    el("chat-messages").appendChild(wrap);
    scrollChatBottom();

    return {
      thinkDetails: thinkDetails,
      thinkSum: thinkSum,
      thinkBody: thinkBody,
      bubble: bubble,
      meta: meta,
      isUserToggledThink: function () { return userToggledThink; }
    };
  }

  function setChatBusy(busy) {
    state.chatBusy = busy;
    el("btn-chat-stop").classList.toggle("hidden", !busy);
    el("btn-chat-send").disabled = busy;
    el("chat-hint").textContent = busy ? "Streaming response..." : "Enter to send";
  }

  function clearChat() {
    if (state.chatAbort) {
      state.chatAbort.abort();
      state.chatAbort = null;
    }
    state.chatMessages = [];
    setChatBusy(false);
    var box = el("chat-messages");
    box.textContent = "";
    var welcome = document.createElement("div");
    welcome.className = "chat-welcome";
    welcome.id = "chat-welcome";
    var title = document.createElement("p");
    title.className = "empty-title";
    title.textContent = "Ready to chat";
    var sub = document.createElement("p");
    sub.className = "empty-sub";
    sub.textContent = "Streams responses from /v1/chat/completions with safe markdown rendering and live throughput stats.";
    welcome.appendChild(title);
    welcome.appendChild(sub);
    box.appendChild(welcome);
  }

  function sendChatMessage() {
    var input = el("chat-input");
    var prompt = input.value.trim();
    if (!prompt || state.chatBusy || state.locked) return;

    input.value = "";
    input.style.height = "";
    appendUserMessage(prompt);
    state.chatMessages.push({ role: "user", content: prompt });

    var ui = createAssistantMessage();
    var body = {
      model: "sluice",
      messages: state.chatMessages.slice(),
      stream: true,
      stream_options: { include_usage: true }
    };
    if (state.thinkingOn && state.hasThinkingPreset) {
      body.model = "sluice:thinking";
    } else if (!state.thinkingOn && state.hasNonThinkingPreset) {
      body.model = "sluice:non-thinking";
    } else {
      body.enable_thinking = state.thinkingOn;
    }

    var ac = new AbortController();
    state.chatAbort = ac;
    setChatBusy(true);

    var startMs = performance.now();
    var firstTokMs = 0;
    var contentAcc = "";
    var reasoningAcc = "";
    var usage = null;
    var errMsg = "";
    var thinkOpenedOnce = false;

    apiFetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal: ac.signal
    })
      .then(function (resp) {
        if (resp.status === 401) throw new Error("API key required (HTTP 401)");
        if (!resp.ok) {
          return resp.text().then(function (txt) {
            var msg = "HTTP " + resp.status;
            try {
              var parsed = JSON.parse(txt);
              if (parsed.error && parsed.error.message) msg = parsed.error.message;
            } catch (_) {}
            throw new Error(msg);
          });
        }
        return readSseStream(
          resp,
          function (_, data) {
            if (data === "[DONE]") return;
            var chunk;
            try {
              chunk = JSON.parse(data);
            } catch (_) {
              return;
            }
            if (chunk.error && chunk.error.message) {
              errMsg = chunk.error.message;
              return;
            }
            if (chunk.usage) usage = chunk.usage;
            var choice = chunk.choices && chunk.choices[0];
            var delta = choice && choice.delta;
            if (!delta) return;

            var rText =
              typeof delta.reasoning_content === "string"
                ? delta.reasoning_content
                : typeof delta.reasoning === "string"
                  ? delta.reasoning
                  : "";
            if (rText) {
              if (!firstTokMs) firstTokMs = performance.now();
              reasoningAcc += rText;
              ui.thinkDetails.classList.remove("hidden");
              ui.thinkBody.textContent = reasoningAcc;
              if (!thinkOpenedOnce && !ui.isUserToggledThink()) {
                thinkOpenedOnce = true;
                ui.thinkDetails.dataset.programmatic = "1";
                ui.thinkDetails.open = true;
              }
              scrollChatBottom();
            }
            if (typeof delta.content === "string" && delta.content.length > 0) {
              if (!firstTokMs) firstTokMs = performance.now();
              contentAcc += delta.content;
              if (thinkOpenedOnce && !ui.isUserToggledThink() && ui.thinkDetails.open) {
                ui.thinkDetails.dataset.programmatic = "1";
                ui.thinkDetails.open = false;
                ui.thinkSum.textContent = "Thinking (done)";
              }
              renderMarkdownSafe(ui.bubble, contentAcc);
              scrollChatBottom();
            }
          },
          ac.signal
        );
      })
      .then(function () {
        if (reasoningAcc) ui.thinkSum.textContent = "Thinking (done)";
        if (errMsg) {
          ui.bubble.classList.add("msg-error");
          ui.bubble.textContent = errMsg;
        } else if (contentAcc) {
          renderMarkdownSafe(ui.bubble, contentAcc);
          var msgRec = { role: "assistant", content: contentAcc };
          if (reasoningAcc) msgRec.reasoning_content = reasoningAcc;
          state.chatMessages.push(msgRec);
        } else if (!reasoningAcc) {
          ui.bubble.textContent = "(empty response)";
        }

        var elapsedSec = Math.max(0.05, (performance.now() - (firstTokMs || startMs)) / 1000);
        if (usage) {
          var pTok = usage.prompt_tokens || 0;
          var cTok = usage.completion_tokens || 0;
          var cached =
            (usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) || 0;
          var tps = cTok > 0 ? cTok / elapsedSec : 0;
          ui.meta.textContent =
            fmtNum(tps, 1) +
            " tok/s · prompt " +
            fmtInt(pTok) +
            " · cached " +
            fmtInt(cached) +
            " · completion " +
            fmtInt(cTok);
          ui.meta.classList.remove("hidden");
        }
        refreshMetrics(true);
      })
      .catch(function (err) {
        if (ac.signal.aborted) {
          if (contentAcc) {
            var abortedRec = { role: "assistant", content: contentAcc };
            if (reasoningAcc) abortedRec.reasoning_content = reasoningAcc;
            state.chatMessages.push(abortedRec);
          }
          ui.meta.textContent = "Stopped by user";
          ui.meta.classList.remove("hidden");
          return;
        }
        ui.bubble.classList.add("msg-error");
        ui.bubble.textContent = err && err.message ? err.message : "Request failed";
      })
      .finally(function () {
        if (state.chatAbort === ac) state.chatAbort = null;
        setChatBusy(false);
        scrollChatBottom();
      });
  }

  // ---- Boot & event wiring

  function beginLiveSession() {
    state.locked = false;
    state.authRequired = false;
    hideLockModal();
    startStatusStream();
    startExpertsStream();
    fetchModels();
    refreshMetrics(true);
    if (!state.footerTimer) {
      state.footerTimer = setInterval(function () {
        if (!state.locked && !document.hidden) refreshMetrics(true);
      }, FOOTER_METRICS_MS);
    }
  }

  function attemptUnlock(candidateKey) {
    setApiKey(candidateKey);
    el("btn-lock-submit").disabled = true;
    fetch("/v1/sluice/status", {
      headers: authHeaders(),
      cache: "no-store"
    })
      .then(function (resp) {
        if (resp.status === 401) {
          showLockModal("Invalid API key (HTTP 401).", true);
          return null;
        }
        if (!resp.ok) {
          showLockModal("Server returned HTTP " + resp.status + ".", false);
          return null;
        }
        return resp.text();
      })
      .then(function (txt) {
        if (txt === null) return;
        try {
          applyStatus(JSON.parse(txt), txt);
        } catch (_) {}
        beginLiveSession();
      })
      .catch(function (err) {
        showLockModal("Unable to reach server: " + (err && err.message ? err.message : "network error"), false);
      })
      .finally(function () {
        el("btn-lock-submit").disabled = false;
      });
  }

  function setExpertsMode(mode) {
    state.expertsMode = mode;
    el("btn-mode-matrix").classList.toggle("active", mode === "matrix");
    el("btn-mode-matrix").setAttribute("aria-pressed", mode === "matrix" ? "true" : "false");
    el("btn-mode-hex").classList.toggle("active", mode === "hex");
    el("btn-mode-hex").setAttribute("aria-pressed", mode === "hex" ? "true" : "false");
    state.hover = null;
    hideTooltip();
    updateExpertsCaption();
    scheduleExpertsRedraw();
  }

  function setExpertsExpanded(on) {
    state.expertsExpanded = on;
    el("hero-grid").classList.toggle("experts-expanded", on);
    var btn = el("btn-experts-expand");
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    btn.textContent = on ? "Compact" : "Expand";
    state.hover = null;
    hideTooltip();
    setTimeout(function () {
      redrawSparklines();
      scheduleExpertsRedraw();
    }, 200);
    scheduleExpertsRedraw();
  }

  function wireEvents() {
    el("btn-mode-matrix").addEventListener("click", function () { setExpertsMode("matrix"); });
    el("btn-mode-hex").addEventListener("click", function () { setExpertsMode("hex"); });
    el("btn-experts-expand").addEventListener("click", function () { setExpertsExpanded(!state.expertsExpanded); });

    var canvas = el("experts-canvas");
    canvas.addEventListener("mousemove", handleExpertsHover);
    canvas.addEventListener("mouseleave", hideTooltip);

    var tabBtns = document.querySelectorAll(".tab-btn");
    for (var i = 0; i < tabBtns.length; i++) {
      tabBtns[i].addEventListener("click", function (ev) {
        switchTab(ev.currentTarget.getAttribute("data-tab"));
      });
    }

    el("btn-metrics-refresh").addEventListener("click", function () { refreshMetrics(false); });
    el("btn-metrics-copy").addEventListener("click", function (ev) {
      copyText(el("diag-metrics").textContent || "", ev.currentTarget);
    });
    el("btn-status-refresh").addEventListener("click", function () {
      fetchStatusOnce().catch(function () {});
    });
    el("btn-status-copy").addEventListener("click", function (ev) {
      copyText(el("diag-status").textContent || "", ev.currentTarget);
    });

    el("btn-chat-toggle").addEventListener("click", function () { setChatOpen(!state.chatOpen); });
    el("btn-chat-close").addEventListener("click", function () { setChatOpen(false); });
    el("chat-backdrop").addEventListener("click", function () { setChatOpen(false); });
    el("btn-think-on").addEventListener("click", function () { setThinkingMode(true); });
    el("btn-think-off").addEventListener("click", function () { setThinkingMode(false); });
    el("btn-chat-clear").addEventListener("click", clearChat);
    el("btn-chat-stop").addEventListener("click", function () {
      if (state.chatAbort) state.chatAbort.abort();
    });

    el("chat-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      sendChatMessage();
    });
    el("chat-input").addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendChatMessage();
      }
    });
    el("chat-input").addEventListener("input", function (ev) {
      var ta = ev.currentTarget;
      ta.style.height = "auto";
      ta.style.height = Math.min(180, ta.scrollHeight) + "px";
    });

    el("btn-key-open").addEventListener("click", function () {
      showLockModal("", false);
    });
    el("btn-lock-close").addEventListener("click", hideLockModal);
    el("btn-lock-clear").addEventListener("click", function () {
      setApiKey("");
      attemptUnlock("");
    });
    el("lock-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      attemptUnlock(el("lock-key-input").value.trim());
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape") {
        if (!el("lock-modal").classList.contains("hidden") && !state.locked) {
          hideLockModal();
        } else if (state.chatOpen) {
          setChatOpen(false);
        }
      }
    });

    document.addEventListener("visibilitychange", function () {
      if (document.hidden) {
        if (state.rafId) {
          cancelAnimationFrame(state.rafId);
          state.rafId = 0;
        }
        if (state.loadingRafId) {
          cancelAnimationFrame(state.loadingRafId);
          state.loadingRafId = 0;
        }
      } else {
        if (state.loadingActive && !state.loadingRafId) {
          state.loadingRafId = requestAnimationFrame(drawLoadingLattice);
        }
        redrawSparklines();
        scheduleExpertsRedraw();
      }
    });

    if (reducedMotionQuery.addEventListener) {
      reducedMotionQuery.addEventListener("change", function () {
        if (reducedMotionQuery.matches) {
          if (state.rafId) {
            cancelAnimationFrame(state.rafId);
            state.rafId = 0;
          }
          if (state.loadingRafId) {
            cancelAnimationFrame(state.loadingRafId);
            state.loadingRafId = 0;
          }
          state.ripples = [];
          state.loadingSparks = [];
        }
        if (state.loadingActive) drawLoadingLattice(performance.now());
        scheduleExpertsRedraw();
      });
    }

    if (typeof ResizeObserver === "function") {
      var ro = new ResizeObserver(function () {
        redrawSparklines();
        scheduleExpertsRedraw();
        if (state.loadingActive && reducedMotionQuery.matches) {
          drawLoadingLattice(performance.now());
        }
      });
      ro.observe(el("experts-stage"));
      ro.observe(el("hero-grid"));
      ro.observe(el("loading-banner"));
    } else {
      window.addEventListener("resize", function () {
        redrawSparklines();
        scheduleExpertsRedraw();
      });
    }
  }

  function init() {
    updateKeyIndicator();
    updateChatModelPill();
    wireEvents();
    redrawSparklines();

    fetchStatusOnce()
      .then(function () {
        beginLiveSession();
      })
      .catch(function (err) {
        if (err && err.message === "unauthorized") return;
        setConnBanner("Unable to reach /v1/sluice/status yet; retrying...");
        beginLiveSession();
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

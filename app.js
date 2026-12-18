"use strict";
/* Dashboard logic. Bundled mode uses coefficients exported by train.py
 * (window.BUNDLED_MODEL). Live mode fetches daily closes via /api/prices (Yahoo Finance
 * chart API, Stooq fallback; no API key) and retrains the identical ridge pipeline in the browser.
 * Any fetch/CORS/parse failure falls back to bundled data, labelled. */

var FEATURE_NAMES = ["lag1", "lag2", "ma3", "ma5", "change1"];
var RIDGE_LAMBDA = 1.0;
var FORECAST_DAYS = 5;
var LIVE_ROWS = 180; // most recent trading days used in live mode

function features(closes, i) {
  return [
    closes[i],
    closes[i - 1],
    (closes[i - 2] + closes[i - 1] + closes[i]) / 3,
    (closes[i - 4] + closes[i - 3] + closes[i - 2] + closes[i - 1] + closes[i]) / 5,
    closes[i] - closes[i - 1],
  ];
}

function solve(A, b) {
  var n = b.length, M = A.map(function (row, i) { return row.concat([b[i]]); });
  for (var col = 0; col < n; col++) {
    var piv = col;
    for (var r = col + 1; r < n; r++)
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    if (Math.abs(M[piv][col]) < 1e-12) throw new Error("singular matrix");
    var tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
    for (var r2 = 0; r2 < n; r2++) {
      if (r2 === col) continue;
      var f = M[r2][col] / M[col][col];
      for (var c = col; c <= n; c++) M[r2][c] -= f * M[col][c];
    }
  }
  return M.map(function (row, i) { return row[n] / row[i]; });
}

function fitRidge(X, y, lam) {
  var n = X.length, d = X[0].length, means = [], stds = [], i, j, r;
  for (j = 0; j < d; j++) {
    var m = 0; for (r = 0; r < n; r++) m += X[r][j]; m /= n; means.push(m);
    var v = 0; for (r = 0; r < n; r++) v += Math.pow(X[r][j] - m, 2);
    stds.push(Math.sqrt(v / n) || 1);
  }
  var yMean = y.reduce(function (a, b) { return a + b; }, 0) / n;
  var Z = X.map(function (row) {
    return row.map(function (val, j2) { return (val - means[j2]) / stds[j2]; });
  });
  var A = [], b = [];
  for (i = 0; i < d; i++) {
    A.push([]);
    for (j = 0; j < d; j++) {
      var s = 0; for (r = 0; r < n; r++) s += Z[r][i] * Z[r][j];
      A[i].push(s + (i === j ? lam : 0));
    }
    var sb = 0; for (r = 0; r < n; r++) sb += Z[r][i] * (y[r] - yMean);
    b.push(sb);
  }
  var w = solve(A, b);
  var coefs = w.map(function (wj, j2) { return wj / stds[j2]; });
  var intercept = yMean - coefs.reduce(function (s, c, j2) { return s + c * means[j2]; }, 0);
  return { intercept: intercept, coefficients: coefs };
}

function predict(model, x) {
  return model.intercept + model.coefficients.reduce(function (s, c, i) { return s + c * x[i]; }, 0);
}

function mae(actual, pred) {
  return actual.reduce(function (s, a, i) { return s + Math.abs(a - pred[i]); }, 0) / actual.length;
}
function r2(actual, pred) {
  var mean = actual.reduce(function (a, b) { return a + b; }, 0) / actual.length;
  var tot = actual.reduce(function (s, a) { return s + Math.pow(a - mean, 2); }, 0);
  var res = actual.reduce(function (s, a, i) { return s + Math.pow(a - pred[i], 2); }, 0);
  return tot ? 1 - res / tot : NaN;
}

/* Same evaluation protocol as train.py: time split, last testDays held out. */
function evaluate(dates, closes, testDays) {
  var X = [], y = [], idx = [], i;
  for (i = 4; i < closes.length - 1; i++) {
    X.push(features(closes, i)); y.push(closes[i + 1]); idx.push(i + 1);
  }
  var split = X.length - testDays;
  var model = fitRidge(X.slice(0, split), y.slice(0, split), RIDGE_LAMBDA);
  var yTest = y.slice(split);
  var pred = X.slice(split).map(function (x) { return predict(model, x); });
  var naive = X.slice(split).map(function (x) { return x[0]; });
  var full = fitRidge(X, y, RIDGE_LAMBDA);
  var hist = closes.slice(), forecast = [];
  for (i = 0; i < FORECAST_DAYS; i++) {
    var nxt = predict(full, features(hist, hist.length - 1));
    forecast.push(nxt); hist.push(nxt);
  }
  return {
    dates: dates, closes: closes, forecast: forecast,
    intercept: full.intercept, coefficients: full.coefficients,
    testPredictions: yTest.map(function (a, k) {
      return { date: dates[idx[split + k]], actual: a, predicted: pred[k], naive: naive[k] };
    }),
    metrics: {
      rows: closes.length, trainSamples: split, testSamples: testDays,
      modelMae: mae(yTest, pred), naiveMae: mae(yTest, naive),
      modelR2: r2(yTest, pred), naiveR2: r2(yTest, naive),
      beatsNaive: mae(yTest, pred) < mae(yTest, naive),
    },
  };
}

/* ---------- rendering ---------- */
function fmt(v, digits) {
  return Number(v).toLocaleString("en-IN", {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  });
}

function drawChart(state) {
  var canvas = document.getElementById("chart");
  var dpr = window.devicePixelRatio || 1;
  var W = canvas.clientWidth, H = 360;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.height = H + "px";
  var ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  var dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  var ink = dark ? "#e8e8e8" : "#222", grid = dark ? "#444" : "#ddd";
  var closes = state.closes, fc = state.forecast;
  var test = state.testPredictions;
  var n = closes.length + fc.length;
  var all = closes.concat(fc, test.map(function (t) { return t.predicted; }));
  var min = Math.min.apply(null, all), max = Math.max.apply(null, all);
  var pad = (max - min) * 0.08 || 1; min -= pad; max += pad;
  var L = 78, R = 14, T = 14, B = 34;
  function X(i) { return L + (W - L - R) * (n === 1 ? 0 : i / (n - 1)); }
  function Y(v) { return T + (H - T - B) * (1 - (v - min) / (max - min)); }
  ctx.clearRect(0, 0, W, H);
  ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = ink;
  for (var g = 0; g <= 4; g++) {
    var v = min + (max - min) * g / 4, y = Y(v);
    ctx.strokeStyle = grid; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - R, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(fmt(v, 0), L - 6, y + 4);
  }
  ctx.textAlign = "center";
  var step = Math.max(1, Math.floor(state.dates.length / 6));
  for (var i = 0; i < state.dates.length; i += step)
    ctx.fillText(state.dates[i].slice(5), X(i), H - 12);
  ctx.fillText("+" + fc.length + "d fcst", X(n - 1), H - 12);

  function line(points, color, dashed, width) {
    ctx.strokeStyle = color; ctx.lineWidth = width || 2;
    ctx.setLineDash(dashed ? [6, 4] : []);
    ctx.beginPath();
    points.forEach(function (p, k) { k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
    ctx.stroke(); ctx.setLineDash([]);
  }
  line(closes.map(function (c, i) { return [X(i), Y(c)]; }), "#2563eb");
  var startIdx = closes.length - test.length;
  line(test.map(function (t, k) { return [X(startIdx + k), Y(t.predicted)]; }), "#dc2626");
  line(test.map(function (t, k) { return [X(startIdx + k), Y(t.naive)]; }), "#f59e0b", true, 1.5);
  var fcPts = [[X(closes.length - 1), Y(closes[closes.length - 1])]]
    .concat(fc.map(function (v, k) { return [X(closes.length + k), Y(v)]; }));
  line(fcPts, "#16a34a", true);
  ctx.fillStyle = "#dc2626";
  test.forEach(function (t, k) {
    ctx.beginPath(); ctx.arc(X(startIdx + k), Y(t.predicted), 3, 0, 7); ctx.fill();
  });
}

function render(state, sourceLabel) {
  document.getElementById("sourceLabel").textContent = sourceLabel;
  document.getElementById("rowCount").textContent = state.metrics.rows;
  var m = state.metrics;
  var rows = [
    ["Rows used", m.rows + " (" + state.dates[0] + " → " + state.dates[state.dates.length - 1] + ")"],
    ["Train / test samples", m.trainSamples + " / " + m.testSamples + " (time split, last days held out)"],
    ["Model MAE (test)", fmt(m.modelMae, 2)],
    ["Naive MAE (tomorrow = today)", fmt(m.naiveMae, 2)],
    ["Model R² (test)", fmt(m.modelR2, 4)],
    ["Naive R² (test)", fmt(m.naiveR2, 4)],
    ["Next-day forecast", fmt(state.forecast[0], 2)],
    ["5-day forecast", state.forecast.map(function (v) { return fmt(v, 0); }).join(" → ")],
  ];
  document.querySelector("#metricsTable tbody").innerHTML = rows.map(function (r) {
    return "<tr><th>" + r[0] + "</th><td>" + r[1] + "</td></tr>";
  }).join("");
  document.getElementById("verdict").textContent = m.beatsNaive
    ? "Verdict: model MAE is slightly lower than the naive baseline on these " +
      m.testSamples + " test days — with so few points that gap is not " +
      "meaningful evidence of predictive skill (check R² too)."
    : "Verdict: the model does NOT beat the naive 'tomorrow = today' baseline " +
      "on the held-out days. That is the honest result — shown, not hidden.";
  var coefRows = [["intercept", state.intercept]].concat(
    FEATURE_NAMES.map(function (name, i) { return [name, state.coefficients[i]]; }));
  document.querySelector("#coefTable tbody").innerHTML = coefRows.map(function (r) {
    return "<tr><th>" + r[0] + "</th><td>" + fmt(r[1], 6) + "</td></tr>";
  }).join("");
  drawChart(state);
  window.__state = state;
}

function bundledState() {
  var b = window.BUNDLED_MODEL;
  return {
    dates: b.dates, closes: b.closes, forecast: b.forecast,
    intercept: b.intercept, coefficients: b.coefficients,
    testPredictions: b.testPredictions, metrics: b.metrics,
  };
}

function setStatus(msg) { document.getElementById("status").textContent = msg; }

function loadBundled(note) {
  render(bundledState(), "bundled sample data, ticker unknown");
  document.getElementById("coefNote").textContent =
    "Coefficients exported by train.py (refit on all bundled rows; metrics " +
    "come from the held-out test slice).";
  setStatus(note || "Showing bundled sample data from prices.csv (29 rows, ticker unknown).");
}

function parseStooqCsv(text) {
  var lines = text.trim().split(/\r?\n/);
  if (lines.length < 30 || !/^Date,/i.test(lines[0]))
    throw new Error("unexpected Stooq response (unknown symbol?)");
  var dates = [], closes = [];
  for (var i = 1; i < lines.length; i++) {
    var p = lines[i].split(",");
    var close = parseFloat(p[4]);
    if (p[0] && isFinite(close)) { dates.push(p[0]); closes.push(close); }
  }
  if (closes.length < 30) throw new Error("too few rows returned");
  return { dates: dates.slice(-LIVE_ROWS), closes: closes.slice(-LIVE_ROWS) };
}

var CLIENT_CACHE_MS = 15 * 60 * 1000; // repeat symbol in same tab = instant
function clientCacheGet(symbol) {
  try {
    var raw = sessionStorage.getItem("prices:" + symbol);
    if (!raw) return null;
    var hit = JSON.parse(raw);
    return Date.now() - hit.at < CLIENT_CACHE_MS ? hit.body : null;
  } catch (e) { return null; }
}
function clientCacheSet(symbol, body) {
  try { sessionStorage.setItem("prices:" + symbol, JSON.stringify({ at: Date.now(), body: body })); }
  catch (e) { /* storage full/blocked: live fetch still works */ }
}

function showLive(symbol, body, fromCache) {
  var data = { dates: body.dates.slice(-LIVE_ROWS), closes: body.closes.slice(-LIVE_ROWS) };
  var testDays = Math.max(6, Math.round(data.closes.length * 0.2));
  var state = evaluate(data.dates, data.closes, testDays);
  var label = "live data: " + (body.resolvedSymbol || symbol) +
    (body.exchange ? " (" + body.exchange + (body.currency ? ", " + body.currency : "") + ")" : "") +
    " via " + (body.source || "/api/prices proxy") +
    " — last " + data.closes.length + " trading days";
  render(state, label);
  document.getElementById("coefNote").textContent =
    "Coefficients retrained in your browser on the live series (same " +
    "pipeline as train.py).";
  setStatus("Live data loaded for " + (body.resolvedSymbol || symbol) +
    (fromCache ? " (from this tab's 15-min cache — no network call)" : "") +
    ". Metrics are held-out test results on this series — still not financial advice.");
}

function loadLive() {
  var raw = document.getElementById("ticker").value.trim().toLowerCase();
  if (!raw) { setStatus("Enter a ticker first, e.g. AAPL."); return; }
  if (!/^[a-z0-9^][a-z0-9^._-]{0,24}$/.test(raw)) {
    setStatus("Invalid ticker \"" + raw + "\" — use letters/numbers, e.g. AAPL, ^spx or reliance.in.");
    return;
  }
  var symbol = raw.indexOf(".") >= 0 || raw[0] === "^" ? raw : raw + ".us";
  var cached = clientCacheGet(symbol);
  if (cached) { showLive(symbol, cached, true); return; }
  var btn = document.getElementById("loadLive");
  btn.disabled = true;
  setStatus("Fetching " + symbol + " via serverless proxy (/api/prices)…");
  var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  var timer = controller ? setTimeout(function () { controller.abort(); }, 20000) : null;
  fetch("/api/prices?symbol=" + encodeURIComponent(symbol),
        controller ? { signal: controller.signal } : undefined)
    .then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (body) {
        if (!res.ok || !body.ok) throw new Error(body.error || ("proxy HTTP " + res.status));
        if (!body.dates || !body.closes || body.closes.length < 30)
          throw new Error("proxy returned too few rows");
        return body;
      });
    })
    .then(function (body) {
      clientCacheSet(symbol, body);
      showLive(symbol, body, false);
    })
    .catch(function (err) {
      var msg = err && err.name === "AbortError" ? "request timed out after 20s" : err.message;
      loadBundled("Live fetch via proxy failed (" + msg + ") — showing " +
        "bundled sample data instead (labelled fallback, ticker unknown). " +
        "The symbol may be unknown or both live sources may be unreachable.");
    })
    .then(function () { if (timer) clearTimeout(timer); btn.disabled = false; });
}

document.getElementById("loadLive").addEventListener("click", loadLive);
document.getElementById("loadBundled").addEventListener("click", function () { loadBundled(); });
document.getElementById("ticker").addEventListener("keydown", function (e) {
  if (e.key === "Enter") loadLive();
});
window.addEventListener("resize", function () { if (window.__state) drawChart(window.__state); });

loadBundled();

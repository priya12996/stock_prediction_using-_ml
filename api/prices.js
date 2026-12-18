"use strict";
/**
 * GET /api/prices?symbol=AAPL — Vercel serverless proxy for daily closes.
 * No API key anywhere. Source order (all free, no key):
 *   1. Yahoo Finance chart API (query1, then query2) — tested reliable
 *      from datacenter IPs where Stooq bot-checks (HTTP 403 on Vercel).
 *   2. Stooq daily CSV — kept as last fallback.
 * If every source fails the frontend falls back to the bundled sample
 * data, labelled as such. Responses are CDN-cached (s-maxage) and also
 * kept in a warm-instance memory cache so repeat symbols are instant
 * and upstream is not hammered.
 * Symbol input stays backward compatible: AAPL, aapl.us, ^spx and
 * reliance.in all work; they are mapped per source.
 */
var SYMBOL_RE = /^[A-Za-z0-9^][A-Za-z0-9^._-]{0,24}$/;
var MAX_ROWS = 365;
var TIMEOUT_MS = 6000;
var CACHE_TTL_MS = 60 * 60 * 1000; // 1h in warm instance
var UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
         "(KHTML, like Gecko) Chrome/120.0 Safari/537.36";
var cache = {}; // symbol -> {at, payload}

function normalizeSymbol(raw) {
  if (typeof raw !== "string") return null;
  var s = raw.trim().toLowerCase();
  if (!SYMBOL_RE.test(s)) return null;
  if (s.indexOf(".") === -1 && s[0] !== "^") s += ".us";
  return s;
}

/* stooq-style symbol -> Yahoo symbol */
var INDEX_MAP = { "^spx": "^GSPC", "^dji": "^DJI", "^ndq": "^IXIC", "^nsei": "^NSEI" };
function toYahooSymbol(s) {
  if (INDEX_MAP[s]) return INDEX_MAP[s];
  if (s.slice(-3) === ".us") return s.slice(0, -3).toUpperCase().replace(/\./g, "-");
  if (s.slice(-3) === ".in") return s.slice(0, -3).toUpperCase() + ".NS";
  return s.toUpperCase(); // already Yahoo-style, e.g. reliance.ns, ^gspc
}

function parseStooqCsv(text) {
  var lines = String(text || "").trim().split(/\r?\n/);
  if (lines.length < 31 || !/^Date,/i.test(lines[0])) return null;
  var dates = [], closes = [];
  for (var i = 1; i < lines.length; i++) {
    var p = lines[i].split(",");
    var close = parseFloat(p[4]);
    if (/^\d{4}-\d{2}-\d{2}$/.test(p[0]) && isFinite(close) && close > 0) {
      dates.push(p[0]); closes.push(close);
    }
  }
  if (closes.length < 30) return null;
  return { dates: dates.slice(-MAX_ROWS), closes: closes.slice(-MAX_ROWS) };
}

function parseYahooChart(json) {
  var result = json && json.chart && json.chart.result && json.chart.result[0];
  if (!result || !result.timestamp || !result.indicators) return null;
  var quote = result.indicators.quote && result.indicators.quote[0];
  var adj = result.indicators.adjclose && result.indicators.adjclose[0];
  var series = (adj && adj.adjclose) || (quote && quote.close);
  if (!series) return null;
  var gmtoffset = (result.meta && result.meta.gmtoffset) || 0;
  var dates = [], closes = [];
  for (var i = 0; i < result.timestamp.length; i++) {
    var c = series[i];
    if (typeof c !== "number" || !isFinite(c) || c <= 0) continue;
    // shift into exchange-local date so the label is the trading day
    var d = new Date((result.timestamp[i] + gmtoffset) * 1000);
    dates.push(d.toISOString().slice(0, 10));
    closes.push(Math.round(c * 10000) / 10000);
  }
  if (closes.length < 30) return null;
  return {
    dates: dates.slice(-MAX_ROWS), closes: closes.slice(-MAX_ROWS),
    currency: (result.meta && result.meta.currency) || null,
    exchange: (result.meta && result.meta.fullExchangeName) || null,
    yahooSymbol: (result.meta && result.meta.symbol) || null
  };
}

async function fetchWithTimeout(url, headers) {
  var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  var timer = controller ? setTimeout(function () { controller.abort(); }, TIMEOUT_MS) : null;
  try {
    return await fetch(url, {
      signal: controller ? controller.signal : undefined,
      headers: headers
    });
  } finally {
    if (timer) clearTimeout(timer);
  }
}

async function fromYahoo(symbol) {
  var ys = toYahooSymbol(symbol);
  var hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"];
  var lastErr = "no attempt";
  for (var h = 0; h < hosts.length; h++) {
    try {
      var url = "https://" + hosts[h] + "/v8/finance/chart/" +
        encodeURIComponent(ys) + "?range=2y&interval=1d";
      var res = await fetchWithTimeout(url, { "User-Agent": UA, "Accept": "application/json" });
      if (!res.ok) { lastErr = "Yahoo HTTP " + res.status; continue; }
      var data = parseYahooChart(await res.json());
      if (!data) { lastErr = "Yahoo response had no usable closes (unknown symbol?)"; continue; }
      data.source = "Yahoo Finance chart API via serverless proxy";
      return data;
    } catch (err) {
      lastErr = "Yahoo fetch failed: " + (err && err.message ? err.message : "network error");
    }
  }
  throw new Error(lastErr);
}

async function fromStooq(symbol) {
  var url = "https://stooq.com/q/d/l/?s=" + encodeURIComponent(symbol) + "&i=d";
  var res = await fetchWithTimeout(url, { "User-Agent": UA, "Accept": "text/csv" });
  if (!res.ok) throw new Error("Stooq HTTP " + res.status);
  var data = parseStooqCsv(await res.text());
  if (!data) throw new Error("Stooq response was not usable price CSV");
  data.source = "Stooq daily CSV via serverless proxy";
  data.currency = null; data.exchange = null; data.yahooSymbol = null;
  return data;
}

async function handler(req, res) {
  if (req.method !== "GET") {
    res.setHeader("Allow", "GET");
    return res.status(405).json({ ok: false, error: "Method not allowed — use GET" });
  }
  var raw = (req.query && req.query.symbol) || null;
  if (!raw && req.url) {
    try { raw = new URL(req.url, "http://localhost").searchParams.get("symbol"); } catch (e) { /* ignore */ }
  }
  var symbol = normalizeSymbol(raw || "");
  if (!symbol) {
    return res.status(400).json({
      ok: false,
      error: "Invalid or missing symbol. Use e.g. ?symbol=AAPL or ?symbol=reliance.in"
    });
  }
  var hit = cache[symbol];
  if (hit && Date.now() - hit.at < CACHE_TTL_MS) {
    res.setHeader("Cache-Control", "public, s-maxage=3600, stale-while-revalidate=86400");
    res.setHeader("X-Cache", "memory");
    return res.status(200).json(hit.payload);
  }
  var errors = [];
  var providers = [fromYahoo, fromStooq];
  for (var i = 0; i < providers.length; i++) {
    try {
      var data = await providers[i](symbol);
      var payload = {
        ok: true, symbol: symbol, source: data.source,
        currency: data.currency, exchange: data.exchange,
        resolvedSymbol: data.yahooSymbol || symbol,
        rows: data.closes.length, dates: data.dates, closes: data.closes
      };
      cache[symbol] = { at: Date.now(), payload: payload };
      res.setHeader("Cache-Control", "public, s-maxage=3600, stale-while-revalidate=86400");
      return res.status(200).json(payload);
    } catch (err) {
      errors.push(err && err.message ? err.message : "fetch failed");
    }
  }
  // Short negative cache at the CDN so a bot-check storm is not amplified.
  res.setHeader("Cache-Control", "public, s-maxage=60, stale-while-revalidate=300");
  return res.status(502).json({
    ok: false, symbol: symbol,
    error: "All live sources failed (" + errors.join("; ") + ")"
  });
}

module.exports = handler;
module.exports.normalizeSymbol = normalizeSymbol;
module.exports.toYahooSymbol = toYahooSymbol;
module.exports.parseStooqCsv = parseStooqCsv;
module.exports.parseYahooChart = parseYahooChart;

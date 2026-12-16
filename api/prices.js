"use strict";
/**
 * GET /api/prices?symbol=AAPL — Vercel serverless proxy for Stooq daily CSV.
 * Browsers often cannot fetch stooq.com directly (CORS / bot-check), so the
 * fetch happens server-side here. No API key involved. The symbol is
 * whitelist-validated; upstream failures return error JSON and the frontend
 * falls back to the bundled sample data, labelled as such.
 */
var SYMBOL_RE = /^[A-Za-z0-9^][A-Za-z0-9^._-]{0,19}$/;
var MAX_ROWS = 365;
var TIMEOUT_MS = 8000;

function normalizeSymbol(raw) {
  if (typeof raw !== "string") return null;
  var s = raw.trim().toLowerCase();
  if (!SYMBOL_RE.test(s)) return null;
  if (s.indexOf(".") === -1 && s[0] !== "^") s += ".us";
  return s;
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
  var url = "https://stooq.com/q/d/l/?s=" + encodeURIComponent(symbol) + "&i=d";
  var controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  var timer = controller ? setTimeout(function () { controller.abort(); }, TIMEOUT_MS) : null;
  try {
    var upstream = await fetch(url, {
      signal: controller ? controller.signal : undefined,
      headers: { "User-Agent": "Mozilla/5.0 (compatible; stock-prediction-demo/1.0)", "Accept": "text/csv" }
    });
    if (!upstream.ok) {
      return res.status(502).json({ ok: false, symbol: symbol, error: "Stooq returned HTTP " + upstream.status });
    }
    var text = await upstream.text();
    var data = parseStooqCsv(text);
    if (!data) {
      return res.status(502).json({
        ok: false, symbol: symbol,
        error: "Stooq response was not usable price CSV (unknown symbol or bot-check page)"
      });
    }
    res.setHeader("Cache-Control", "public, s-maxage=3600, stale-while-revalidate=86400");
    return res.status(200).json({
      ok: true, symbol: symbol, source: "Stooq daily CSV via serverless proxy",
      rows: data.closes.length, dates: data.dates, closes: data.closes
    });
  } catch (err) {
    var timedOut = err && (err.name === "AbortError" || /abort/i.test(String(err.message)));
    return res.status(timedOut ? 504 : 502).json({
      ok: false, symbol: symbol,
      error: timedOut ? "Stooq fetch timed out after " + TIMEOUT_MS + "ms"
                      : "Stooq fetch failed: " + (err && err.message ? err.message : "network error")
    });
  } finally {
    if (timer) clearTimeout(timer);
  }
}

module.exports = handler;
module.exports.normalizeSymbol = normalizeSymbol;
module.exports.parseStooqCsv = parseStooqCsv;

# Stock Price Prediction using Machine Learning

> **Live demo:** 🟢 [stockpredictionusing-ml.vercel.app](https://stockpredictionusing-ml.vercel.app) (static site: `index.html` + `app.js`
> + `model.js`, no build step, no API keys).
>
> ⚠️ **Learning demo, not financial advice.** The bundled dataset has only
> 29 daily rows and its **ticker and currency are unknown** (`prices.csv`
> never says which instrument this is). Do not invest based on this.

## What this is

A next-day price forecaster: ridge regression on lag / moving-average
features (today's close, yesterday's close, 3-day & 5-day moving averages,
1-day change), evaluated honestly against a naive "tomorrow = today"
baseline on held-out future days. A static dashboard charts the actual
series, held-out predictions, the naive baseline, and a 5-day recursive
forecast, with an optional live mode that fetches real daily prices
(Yahoo Finance chart API, Stooq fallback — no API key) and retrains the
same model in the browser.

## Honest results (bundled data)

`prices.csv`: 29 rows, 2026-02-06 → 2026-03-06 (file is newest-first;
pipeline sorts ascending). 24 samples after feature warm-up; time-based
split — train on the first 18, test on the last 6 days
(2026-03-01 → 2026-03-06), never shuffled.

| Model | Test MAE | Test R² |
|---|---|---|
| Ridge (λ=1, lag/MA features) | **2,182.48** | −0.6933 |
| Naive baseline (tomorrow = today) | 2,251.80 | −0.3921 |
| Train-mean baseline | 2,376.30 | — |

Read this honestly: the model's MAE is ~3% below naive on 6 test days, but
its R² is *worse* than naive and both are negative (worse than predicting
the test mean). With 29 rows this is noise, not evidence of predictive
skill. λ was fixed at 1.0 in advance, not tuned on the test set (trying
λ ∈ {0.01…100} swings test MAE between ~2,050 and ~2,289 — that
instability is itself the finding). The exported dashboard coefficients
(intercept 44070.3979; lag1 0.423239, lag2 0.196522, ma3 −0.467687,
ma5 0.197241, change1 0.237583) are refit on all 24 samples; the metrics
above come from the train-only fit. 5-day recursive forecast from
2026-03-06: 67,096.76 → 67,127.30 → 67,741.83 → 68,057.15 → 67,978.91
(illustrative only).

## What was wrong in the original notebook

`git.ipynb` (kept unchanged) reported R² = −0.397. Audit found:

1. **Reversed time:** `prices.csv` is newest-first, so `shift(-5)` labelled
   each row with a price from the *past* — the "forecast" pointed backwards.
2. **Shuffled split:** `train_test_split` on time-series data leaks the
   future into training.
3. **Scaler leakage:** preprocessing was fit on the whole dataset pre-split.
4. **No baseline:** a single-feature model with negative R² was presented
   without comparing to "tomorrow = today".

`train.py` fixes all four: ascending sort (asserted), past-only lag/MA
features, time-based split, train-only standardisation, MAE/R² vs naive
and mean baselines.

## How to retrain

Pure Python standard library — no pandas/sklearn needed:

```bash
python3 train.py        # reads prices.csv, rewrites model.js, prints metrics
```

To use your own data, replace `prices.csv` (same columns:
`Date,Price,Open,High,Low,Vol.,Change %`, dates `MM/DD/YYYY`, either row
order) and re-run. Then refresh the dashboard.

## Run / deploy

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

**Vercel:** import this repo, framework preset "Other", no build command,
output directory = repo root. `vercel.json` is already included. No
environment variables or API keys are needed.

**Live mode:** prices come through the `/api/prices` serverless proxy
(see below). Stooq bot-checks datacenter IPs (HTTP 403 from Vercel,
confirmed 2026-12-19), so the proxy tries the Yahoo Finance chart API
first (query1, then query2 — no key, tested working for `AAPL` and
`RELIANCE.NS`) and Stooq second. Symbols: `AAPL` (US), `reliance.in`
(NSE), `^spx` (S&P 500). If every live source fails, the page falls back
to the bundled sample data and labels it as fallback. Repeat symbols are
cached (1h CDN + warm-instance memory cache server-side, 15 min in the
browser tab).

## Files

| File | Purpose |
|---|---|
| `train.py` | Fixed pipeline (stdlib only): sort, features, time split, ridge, honest metrics → `model.js` |
| `model.js` | Generated: bundled series + exported coefficients + metrics |
| `index.html` / `app.js` / `styles.css` | Static dashboard (hand-rolled canvas chart, live mode + labelled fallback) |
| `prices.csv` | Original bundled sample data (29 rows, ticker unknown) |
| `git.ipynb` | Original notebook, kept for reference (see bugs above) |
| `vercel.json` | Static deploy config |

## Technologies

Python (stdlib), JavaScript, HTML/CSS. Original notebook used
Pandas / NumPy / Scikit-learn.

## Live prices API

`GET /api/prices?symbol=AAPL` is a Vercel serverless proxy (symbol whitelist, 6s per-source timeout, 1h CDN + memory cache, short negative cache on failure). It fetches daily closes server-side — Yahoo Finance chart API first, Stooq CSV as fallback — and returns the resolved symbol, exchange, currency and source so the page can label exactly where the data came from. The dashboard falls back to the bundled sample data, labelled as fallback, only if all sources fail.

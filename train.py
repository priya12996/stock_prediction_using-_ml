#!/usr/bin/env python3
"""Fixed stock-price prediction pipeline (pure standard library, no deps).

What was wrong in the original notebook (git.ipynb):
  * prices.csv is newest-first, so shift(-5) labelled each row with a price
    from the PAST -- the model learned to "forecast" backwards in time.
  * train_test_split shuffled time-series rows (future leaked into train).
  * The scaler was fit on the whole dataset before splitting (leakage).
  * Single feature (today's price) and R^2 = -0.397 (worse than the mean),
    reported without any baseline comparison.

This script fixes all of that:
  * sorts ascending by date and asserts chronological order,
  * lag / moving-average features built only from past values,
  * time-based split (last N days = test, never shuffled),
  * standardisation statistics computed on the TRAIN slice only,
  * ridge regression solved in closed form (normal equations),
  * honest metrics: MAE/R^2 vs a naive "tomorrow = today" baseline.

It writes model.js (bundled series + exported coefficients + metrics) which
the static dashboard (index.html/app.js) consumes. Re-run after replacing
prices.csv with newer data:  python3 train.py
"""
import csv
import json
import math
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "prices.csv"
OUT_PATH = HERE / "model.js"
TEST_DAYS = 6          # last 6 days held out (time-based split)
RIDGE_LAMBDA = 1.0     # on standardised features
FORECAST_DAYS = 5


def load_prices(path=CSV_PATH):
    """Return [(date_iso, close)] sorted ASCENDING. Ticker is unknown --
    prices.csv never states which instrument or currency this is."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            date = datetime.strptime(r["Date"].strip(), "%m/%d/%Y").date()
            close = float(r["Price"].replace(",", "").strip())
            rows.append((date.isoformat(), close))
    rows.sort(key=lambda x: x[0])                      # oldest -> newest
    assert all(rows[i][0] < rows[i + 1][0] for i in range(len(rows) - 1)), \
        "dates must be strictly increasing after sort"
    return rows


def features(closes, i):
    """Features known at end of day i, used to predict day i+1.
    Only closes[..i] are touched -- no future information."""
    return [
        closes[i],                                   # lag1: today's close
        closes[i - 1],                               # lag2
        sum(closes[i - 2:i + 1]) / 3.0,              # 3-day moving average
        sum(closes[i - 4:i + 1]) / 5.0,              # 5-day moving average
        closes[i] - closes[i - 1],                   # 1-day change
    ]


FEATURE_NAMES = ["lag1", "lag2", "ma3", "ma5", "change1"]


def build_dataset(closes):
    """(X, y, target_index): predict closes[i+1] from features at day i."""
    X, y, idx = [], [], []
    for i in range(4, len(closes) - 1):              # need 5 days of history
        X.append(features(closes, i))
        y.append(closes[i + 1])
        idx.append(i + 1)
    return X, y, idx


def solve(A, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col:
                factor = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_ridge(X, y, lam=RIDGE_LAMBDA):
    """Ridge on standardised features; returns raw-space (intercept, coefs)
    so the browser can apply the model directly to raw feature values."""
    n, d = len(X), len(X[0])
    means = [sum(X[r][c] for r in range(n)) / n for c in range(d)]
    stds = []
    for c in range(d):
        var = sum((X[r][c] - means[c]) ** 2 for r in range(n)) / n
        stds.append(math.sqrt(var) or 1.0)
    y_mean = sum(y) / n
    Z = [[(X[r][c] - means[c]) / stds[c] for c in range(d)] for r in range(n)]
    A = [[sum(Z[r][i] * Z[r][j] for r in range(n)) + (lam if i == j else 0.0)
          for j in range(d)] for i in range(d)]
    b = [sum(Z[r][i] * (y[r] - y_mean) for r in range(n)) for i in range(d)]
    w = solve(A, b)                                   # standardised-space coefs
    coefs = [w[c] / stds[c] for c in range(d)]        # back to raw space
    intercept = y_mean - sum(coefs[c] * means[c] for c in range(d))
    return intercept, coefs


def predict(intercept, coefs, x):
    return intercept + sum(c * v for c, v in zip(coefs, x))


def mae(actual, pred):
    return sum(abs(a - p) for a, p in zip(actual, pred)) / len(actual)


def r2(actual, pred):
    mean = sum(actual) / len(actual)
    ss_tot = sum((a - mean) ** 2 for a in actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, pred))
    return 1.0 - ss_res / ss_tot if ss_tot else float("nan")


def recursive_forecast(intercept, coefs, closes, days=FORECAST_DAYS):
    """Roll the one-step model forward, feeding predictions back as lags."""
    hist = list(closes)
    out = []
    for _ in range(days):
        nxt = predict(intercept, coefs, features(hist, len(hist) - 1))
        out.append(nxt)
        hist.append(nxt)
    return out


def main():
    rows = load_prices()
    dates = [d for d, _ in rows]
    closes = [c for _, c in rows]
    X, y, idx = build_dataset(closes)
    split = len(X) - TEST_DAYS
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    # Sanity: every train target date precedes every test target date.
    assert dates[idx[split - 1]] < dates[idx[split]], "time split violated"

    intercept, coefs = fit_ridge(X_train, y_train)
    test_pred = [predict(intercept, coefs, x) for x in X_test]
    train_pred = [predict(intercept, coefs, x) for x in X_train]
    naive_pred = [x[0] for x in X_test]               # tomorrow = today
    mean_pred = [sum(y_train) / len(y_train)] * len(y_test)

    # Refit on ALL data for the exported dashboard model (metrics above stay
    # honest: they come from the held-out test slice of the train-only fit).
    full_intercept, full_coefs = fit_ridge(X, y)
    forecast = recursive_forecast(full_intercept, full_coefs, closes)

    metrics = {
        "rows": len(rows),
        "dateRange": [dates[0], dates[-1]],
        "trainSamples": len(X_train),
        "testSamples": len(X_test),
        "testDates": [dates[idx[split]], dates[idx[-1]]],
        "modelMae": round(mae(y_test, test_pred), 2),
        "naiveMae": round(mae(y_test, naive_pred), 2),
        "meanMae": round(mae(y_test, mean_pred), 2),
        "modelR2": round(r2(y_test, test_pred), 4),
        "naiveR2": round(r2(y_test, naive_pred), 4),
        "trainMae": round(mae(y_train, train_pred), 2),
        "beatsNaive": mae(y_test, test_pred) < mae(y_test, naive_pred),
    }
    payload = {
        "source": "bundled sample data (prices.csv), ticker unknown",
        "dates": dates,
        "closes": closes,
        "featureNames": FEATURE_NAMES,
        "intercept": full_intercept,
        "coefficients": full_coefs,
        "forecastDays": FORECAST_DAYS,
        "forecast": [round(v, 2) for v in forecast],
        "testPredictions": [
            {"date": dates[idx[split + k]], "actual": y_test[k],
             "predicted": round(test_pred[k], 2),
             "naive": naive_pred[k]}
            for k in range(len(y_test))
        ],
        "metrics": metrics,
        "ridgeLambda": RIDGE_LAMBDA,
    }
    OUT_PATH.write_text(
        "// Generated by train.py -- do not edit by hand. Re-run: python3 train.py\n"
        "window.BUNDLED_MODEL = " + json.dumps(payload, indent=2) + ";\n",
        encoding="utf-8")

    print(f"rows={len(rows)}  {dates[0]} .. {dates[-1]} (ascending)")
    print(f"samples={len(X)}  train={len(X_train)}  test={len(X_test)} "
          f"({metrics['testDates'][0]} .. {metrics['testDates'][1]})")
    print(f"TEST  model MAE={metrics['modelMae']}  R2={metrics['modelR2']}")
    print(f"TEST  naive MAE={metrics['naiveMae']}  R2={metrics['naiveR2']}  "
          f"(tomorrow = today)")
    print(f"TEST  mean  MAE={metrics['meanMae']}")
    print(f"model beats naive baseline: {metrics['beatsNaive']}")
    print("exported coefficients (refit on all data):")
    print(f"  intercept={full_intercept:.4f}")
    for name, c in zip(FEATURE_NAMES, full_coefs):
        print(f"  {name}: {c:.6f}")
    print(f"{FORECAST_DAYS}-day recursive forecast: "
          f"{[round(v, 2) for v in forecast]}")
    print(f"wrote {OUT_PATH.name}")


if __name__ == "__main__":
    main()

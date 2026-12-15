"""Grouped paired sign-flip tests of DWGF against each baseline, with Holm adjustment.

Reproduces paired-tests.csv from test-predictions.csv (24 comparisons: eight baselines on
three datasets). For each exact-feature group g, d_g is the number of rows DWGF classifies
correctly minus the number the baseline classifies correctly. Under paired exchangeability
each d_g changes sign with probability 1/2, so the exact null distribution of T = sum_g d_g
is obtained by convolving the two-point distributions {+d_g, -d_g}. The two-sided p-value is
P(|T| >= |t_obs|). Holm's step-down procedure covers all 24 p-values.

Usage: python paired_tests.py test-predictions.csv paired-tests.csv
"""
import sys
import numpy as np
import pandas as pd

DWGF = "Gradient fusion 3 (tuned)"
BASELINES = ["Random forest", "XGBoost", "LightGBM", "CatBoost", "MLP", "TabNet", "CNN-LSTM",
             "Uniform 3 (tuned)"]
LABEL = {"Uniform 3 (tuned)": "Equal weights"}


def sign_flip_p(d):
    d = np.abs(d[d != 0]).astype(int)
    total = int(d.sum())
    dist = np.zeros(2 * total + 1)  # index k represents the sum k - total
    dist[total] = 1.0
    for v in d:
        dist = 0.5 * (np.roll(dist, v) + np.roll(dist, -v))
    return dist, total


def test(y, a, b, groups):
    diff = pd.Series((a == y).astype(int) - (b == y).astype(int)).groupby(groups).sum().to_numpy()
    t = int(diff.sum())
    dist, total = sign_flip_p(diff)
    sums = np.arange(-total, total + 1)
    return float(min(1.0, dist[np.abs(sums) >= abs(t)].sum()))


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1.0)
    out = np.empty(m); out[order] = adj
    return out


def main(src, dst):
    pred = pd.read_csv(src)
    rows = []
    for dataset, g in pred.groupby("dataset", sort=False):
        y = g["phishing"].to_numpy()
        a = g[f"pred_{DWGF}"].to_numpy()
        for base in BASELINES:
            b = g[f"pred_{base}"].to_numpy()
            rows.append({"dataset": dataset, "baseline": LABEL.get(base, base), "n": len(y),
                         "accuracy": float((b == y).mean()),
                         "delta_pp": float(100 * ((a == y).mean() - (b == y).mean())),
                         "dwgf_only": int(((a == y) & (b != y)).sum()),
                         "baseline_only": int(((a != y) & (b == y)).sum()),
                         "p": test(y, a, b, g["group"].to_numpy())})
    out = pd.DataFrame(rows)
    out["holm"] = holm(out["p"])
    out.to_csv(dst, index=False)
    print(f"wrote {len(out)} comparisons to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

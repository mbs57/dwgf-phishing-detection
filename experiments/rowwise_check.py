"""Row-wise split check for D1_U (UCI phishing websites).

Refits the DWGF pipeline of the paper (random forest, XGBoost, LightGBM; same
configuration grid; floor 0.05, lambda 0.01; cutoff grid 0.20-0.80) on a
row-wise 70/15/15 split (train_test_split, random_state=42, no grouping), the
protocol used by prior D1_U studies. The 15% validation rows choose
configurations by log loss and fit the weights and all cutoffs. DWGF test
accuracy is broken down by whether the test predictor vector also occurs in
the training rows; the single models and the equal-weight ensemble are scored
with their own validation cutoffs for comparison.

Usage: python rowwise_check.py "path/to/Training Dataset.arff" [out.json]
"""
import sys, json
import numpy as np, pandas as pd
from scipy.io import arff
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits

JOBS, SEED = 4, 347

def grid():
    return {
        "Random forest": [RandomForestClassifier(n_estimators=220, min_samples_leaf=l, random_state=SEED, n_jobs=JOBS) for l in (1, 3)],
        "XGBoost": [XGBClassifier(n_estimators=400, max_depth=d, learning_rate=.06, subsample=.85, colsample_bytree=.9,
                                  tree_method="hist", random_state=SEED, n_jobs=JOBS) for d in (4, 8)],
        "LightGBM": [LGBMClassifier(n_estimators=400, num_leaves=n, learning_rate=.06, colsample_bytree=.9, verbosity=-1,
                                    random_state=SEED, n_jobs=JOBS, deterministic=True, force_col_wise=True) for n in (31, 63)],
    }

def cutoff(p, y):
    g = sorted(np.arange(20, 81) / 100, key=lambda t: (round(abs(t - .5), 4), t))
    return max(g, key=lambda t: accuracy_score(y, p >= t))

def dwgf(p, y, floor=.05, lam=.01):
    k = p.shape[1]; u = np.full(k, 1 / k); p = np.clip(p, 1e-6, 1 - 1e-6)
    def f(w):
        q = p @ w
        return (-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)) + lam * np.sum((w - u) ** 2),
                p.T @ ((q - y) / (q * (1 - q))) / len(y) + 2 * lam * (w - u))
    r = minimize(f, u, jac=True, method="SLSQP", bounds=[(floor, 1)] * k,
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(k)},
                 options={"ftol": 1e-10})
    assert r.success
    return r.x

def main(arff_path, out=None):
    raw = pd.DataFrame(arff.loadarff(arff_path)[0]).astype(int)
    x, y = raw.drop(columns="Result"), raw["Result"].map({-1: 1, 1: 0}).to_numpy()   # phishing = 1
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=.30, random_state=42)
    va, te = train_test_split(rest, test_size=.50, random_state=42)
    keys = pd.factorize(pd.MultiIndex.from_frame(x), sort=False)[0]
    rep = np.isin(keys[te], keys[tr])
    xx = x.to_numpy(float)
    models = {}
    for fam, cands in grid().items():
        best = None
        for c in cands:
            c.fit(xx[tr], y[tr])
            ll = log_loss(y[va], np.clip(c.predict_proba(xx[va])[:, 1], 1e-6, 1 - 1e-6))
            if best is None or ll < best[0]: best = (ll, c)
        models[fam] = best[1]
    pv = np.column_stack([m.predict_proba(xx[va])[:, 1] for m in models.values()])
    pt = np.column_stack([m.predict_proba(xx[te])[:, 1] for m in models.values()])
    w = dwgf(pv, y[va]); c = cutoff(pv @ w, y[va])
    ok = (pt @ w >= c).astype(int) == y[te]
    lab = pd.Series(y[tr]).groupby(keys[tr]).mean()
    look = (lab.reindex(keys[te][rep]).to_numpy() >= .5).astype(int)
    res = {"split_sizes": [len(tr), len(va), len(te)],
           "test_rows_repeating_a_training_vector": int(rep.sum()),
           "weights_rf_xgb_lgbm": np.round(w, 3).tolist(), "cutoff": float(c),
           "dwgf_correct_all": int(ok.sum()), "dwgf_acc_all": float(ok.mean()),
           "dwgf_correct_repeated": int(ok[rep].sum()), "dwgf_acc_repeated": float(ok[rep].mean()),
           "dwgf_correct_new": int(ok[~rep].sum()), "dwgf_acc_new": float(ok[~rep].mean()),
           "lookup_acc_repeated": float((look == y[te][rep]).mean())}
    singles = {fam: pt[:, j] for j, fam in enumerate(models)}
    singles["Equal weights"] = pt.mean(axis=1)
    val = {fam: pv[:, j] for j, fam in enumerate(models)}
    val["Equal weights"] = pv.mean(axis=1)
    res["single_model_acc"] = {fam: float(((singles[fam] >= cutoff(val[fam], y[va])).astype(int) == y[te]).mean())
                               for fam in singles}
    print(json.dumps(res, indent=1))
    if out: json.dump(res, open(out, "w"), indent=1)

if __name__ == "__main__":
    with threadpool_limits(limits=JOBS):
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

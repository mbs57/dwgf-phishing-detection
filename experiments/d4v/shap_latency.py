"""SHAP explanations of DWGF and per-URL scoring latency.

DWGF is a linear pool q(x) = sum_j w_j p_j(x). With a common background set and
interventional TreeSHAP on the probability scale, SHAP values are linear in the
model, so phi_DWGF = sum_j w_j phi_j exactly (base value likewise).

(1) Benchmark model: D1_U, all 30 predictors, paper split/grid/selection.
    Global mean |SHAP| and beeswarm on the grouped test rows.
(2) Deployment-aligned model (24 features, see d4v_eval.py), risk mapping:
    waterfall for D4_V URLs; per-URL latency of scoring and of explanation.
Usage: python shap_latency.py <arff> <d4v.csv> <split_membership.csv> <outdir>
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from scipy.io import arff
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).parent))
import importlib.util

ARFF, D4, SPLIT, OUT = sys.argv[1:5]; OUT = Path(OUT); OUT.mkdir(exist_ok=True, parents=True)
spec = importlib.util.spec_from_file_location("ev", Path(__file__).parent / "d4v_lib.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

raw = pd.DataFrame(arff.loadarff(ARFF)[0]).astype(int)
y = raw["Result"].map({-1: 1, 1: 0}).to_numpy()
sp = pd.read_csv(SPLIT); sp = sp[sp.dataset == "UCI"]
part = {k: g.row.to_numpy() for k, g in sp.groupby("split")}
tr, se, ca, te = part["train"], part["selection"], part["calibration"], part["test"]
rng = np.random.default_rng(350)

def explainer(m, bg):
    e = shap.TreeExplainer(m, data=bg, feature_perturbation="interventional", model_output="probability")
    # shap 0.52 reads XGBoost 3.x's enable_categorical config as True although these models
    # are fitted on numeric float arrays and contain no categorical splits; clear the flag.
    e.model._xgb_enable_categorical = False
    return e

def dwgf_shap(models, w, bg, X):
    vals, base = 0, 0
    for (name, m), wj in zip(models.items(), w):
        e = explainer(m, bg)
        v = e.shap_values(X)
        v = v[:, :, 1] if np.ndim(v) == 3 else (v[1] if isinstance(v, list) else v)
        b = np.atleast_1d(e.expected_value); b = b[-1]
        vals = vals + wj * v; base = base + wj * b
    return vals, base

res = {}
with threadpool_limits(limits=4):
    # ---------- (1) benchmark model, all 30 predictors
    feats30 = [c for c in raw.columns if c != "Result"]
    x30 = raw[feats30].to_numpy(float)
    m30, w30, c30 = ev.fit_dwgf(x30, y, tr, se, ca)
    s_te = ev.score(m30, w30, x30[te]); acc = ((s_te >= c30) == y[te]).mean()
    res["benchmark"] = {"test_accuracy": acc, "weights": np.round(w30, 3).tolist(), "cutoff": c30}
    bg = x30[rng.choice(ca, 100, replace=False)]
    sub = np.sort(rng.choice(te, 1000, replace=False))
    t0 = time.time(); phi, base = dwgf_shap(m30, w30, bg, x30[sub]); res["benchmark"]["shap_seconds_1000_rows"] = round(time.time() - t0, 1)
    add_err = np.abs(base + phi.sum(1) - ev.score(m30, w30, x30[sub])).max()
    res["benchmark"]["additivity_max_abs_error"] = float(add_err)
    imp = pd.Series(np.abs(phi).mean(0), index=feats30).sort_values(ascending=False)
    res["benchmark"]["mean_abs_shap_top10"] = imp.head(10).round(4).to_dict()
    ex = shap.Explanation(values=phi, base_values=np.full(len(sub), base), data=x30[sub], feature_names=feats30)
    plt.figure(); shap.plots.beeswarm(ex, max_display=11, show=False)
    plt.xlabel("SHAP value (change in DWGF phishing probability)"); plt.tight_layout()
    plt.savefig(OUT / "shap-beeswarm-d1u.pdf", bbox_inches="tight"); plt.close("all")
    pd.DataFrame(phi, columns=feats30, index=sub).to_csv(OUT / "shap-d1u-test-sample.csv")

    # ---------- (2) deployment-aligned model, D4_V
    d4 = pd.read_csv(D4); y4 = d4["Results"].to_numpy()
    x24 = raw[ev.FEATS].to_numpy(float)
    m24, w24, c24 = ev.fit_dwgf(x24, y, tr, se, ca)
    X4 = ev.map_d4(d4, raw[ev.FEATS], y, tr)[ev.FEATS].to_numpy(float)
    s4 = ev.score(m24, w24, X4); p4 = (s4 >= c24).astype(int)
    res["aligned"] = {"uci_test_accuracy": ((ev.score(m24, w24, x24[te]) >= c24) == y[te]).mean(),
                      "d4v_accuracy": (p4 == y4).mean(), "weights": np.round(w24, 3).tolist(), "cutoff": c24}
    bg24 = x24[rng.choice(ca, 100, replace=False)]
    # latency: one URL at a time, already-extracted features
    lat, lat_shap = [], []
    explainers = {n: explainer(m, bg24) for n, m in m24.items()}
    for i in range(len(X4)):
        row = X4[i:i + 1]
        t0 = time.perf_counter(); q = sum(wj * m.predict_proba(row)[0, 1] for m, wj in zip(m24.values(), w24)); lat.append(time.perf_counter() - t0)
        if i < 200:
            t0 = time.perf_counter()
            for e in explainers.values(): e.shap_values(row)
            lat_shap.append(time.perf_counter() - t0)
    q = lambda a: {"median_ms": round(1000 * np.median(a), 1), "p95_ms": round(1000 * np.quantile(a, .95), 1), "max_ms": round(1000 * np.max(a), 1), "n": len(a)}
    res["latency_scoring"] = q(lat); res["latency_shap_explanation"] = q(lat_shap)
    # waterfall: highest-scoring correctly detected phishing URL whose host is not an IP
    phi4, base4 = dwgf_shap(m24, w24, bg24, X4)
    res["aligned"]["d4v_additivity_max_abs_error"] = float(np.abs(base4 + phi4.sum(1) - s4).max())
    cand = np.where((y4 == 1) & (p4 == 1))[0]
    i = cand[np.argsort(-s4[cand])][len(cand) // 2]          # median-score correct detection
    res["waterfall_url"] = {"row": int(i), "url": d4.URL[i], "score": float(s4[i])}
    ex = shap.Explanation(values=phi4[i], base_values=base4, data=X4[i], feature_names=ev.FEATS)
    plt.figure(); shap.plots.waterfall(ex, max_display=10, show=False); plt.tight_layout()
    plt.savefig(OUT / "shap-waterfall-d4v.pdf", bbox_inches="tight"); plt.close("all")
    imp4 = pd.Series(np.abs(phi4).mean(0), index=ev.FEATS).sort_values(ascending=False)
    res["aligned"]["d4v_mean_abs_shap_top8"] = imp4.head(8).round(4).to_dict()
    # which features push missed phishing URLs towards legitimate
    miss = (y4 == 1) & (p4 == 0)
    res["aligned"]["missed_phishing_mean_shap_most_negative"] = pd.Series(phi4[miss].mean(0), index=ev.FEATS).sort_values().head(5).round(4).to_dict()
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(OUT / "shap_latency_result.json", "w"), indent=1, default=float)

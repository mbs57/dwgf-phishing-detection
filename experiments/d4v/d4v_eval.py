"""D4_V external evaluation of a deployment-aligned DWGF trained on UCI (D1_U).

Feature alignment (no D4_V labels are used to build it):
  * The prototype extractor codes 1 = phishing indicator, 0 = neutral/unknown,
    -1 = legitimate (its own label printer: 1 Phishing, 0 Suspicious, -1 Legitimate).
    UCI codes are not uniformly documented in practice, so two mappings are used:
    risk  : D4 value 1 -> the UCI value with the highest phishing rate in the UCI
            *training* rows, -1 -> the value with the lowest rate; 0 -> UCI 0 when
            the feature has three levels, otherwise the UCI training majority value.
    sign  : documentation mapping, UCI value = -(D4 value).
  * Shared features: the 27 extractor features minus web_traffic and
    Links_pointing_to_page (identical columns in D4_V; the released extractor
    returns a constant placeholder for both) and Google_Index (constant in D4_V).
    port, RightClick and Iframe are not extracted. 24 features remain.
Model: same three tree families and grid as the paper, trained on the paper's
D1_U train rows, configuration chosen on selection rows, DWGF weights and cutoff
fitted on calibration rows. Reports UCI grouped-test and D4_V accuracy.

Usage: python d4v_eval.py <arff> <d4v.csv> <split_membership.csv> <outdir>
"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import arff
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score, f1_score, roc_auc_score
from urllib.parse import urlparse
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits

JOBS, SEED = 4, 347
ARFF, D4, SPLIT, OUT = sys.argv[1:5]
OUT = Path(OUT); OUT.mkdir(exist_ok=True, parents=True)

MAP = {'Using the IP Address': 'having_IP_Address', 'Long URL': 'URL_Length', 'URL Shortening Services': 'Shortining_Service',
       'URL having @ Symbol': 'having_At_Symbol', 'Redirecting using //': 'double_slash_redirecting',
       'Prefix/Suffix with - in Domain': 'Prefix_Suffix', 'Sub Domain and Multi Sub Domains': 'having_Sub_Domain',
       'HTTPS': 'SSLfinal_State', 'Domain Registration Length': 'Domain_registeration_length', 'Favicon': 'Favicon',
       'HTTPS Token in Domain': 'HTTPS_token', 'Request URL': 'Request_URL', 'URL of Anchor': 'URL_of_Anchor',
       'Links in Meta/Script/Link Tags': 'Links_in_tags', 'Server Form Handler (SFH)': 'SFH',
       'Submitting to Email': 'Submitting_to_email', 'Abnormal URL': 'Abnormal_URL', 'Website Forwarding': 'Redirect',
       'Status Bar Customization': 'on_mouseover', 'Using Pop-up Window': 'popUpWidnow', 'Age of Domain': 'age_of_domain',
       'DNS Record': 'DNSRecord', 'PageRank': 'Page_Rank', 'Statistical-Reports Based Feature': 'Statistical_report'}
FEATS = list(MAP.values())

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
                 constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(k)}, options={"ftol": 1e-10})
    assert r.success
    return r.x

def metrics(y, pred, score):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, score),
            "pred_phishing_rate": float(np.mean(pred))}

def group_boot(ok, groups, n=3000, seed=349):
    t = pd.Series(ok.astype(float)).groupby(groups).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed); e = np.empty(n)
    for i in range(n):
        s = t[rng.integers(len(t), size=len(t))].sum(0); e[i] = s[0] / s[1]
    return (np.quantile(e, [.025, .975]) * 100).round(2).tolist()

raw = pd.DataFrame(arff.loadarff(ARFF)[0]).astype(int)
x, y = raw[FEATS], raw["Result"].map({-1: 1, 1: 0}).to_numpy()
sp = pd.read_csv(SPLIT); sp = sp[sp.dataset == "UCI"]
part = {k: g.row.to_numpy() for k, g in sp.groupby("split")}
tr, se, ca, te = part["train"], part["selection"], part["calibration"], part["test"]

d4 = pd.read_csv(D4); y4 = d4["Results"].to_numpy()          # 1 = phishing (first 500 rows)
host = d4.URL.map(lambda u: (urlparse(u).hostname or "").lower()).to_numpy()

def map_risk(col_d4, f):
    rate = pd.Series(y[tr]).groupby(x[f].to_numpy()[tr]).mean()
    hi, lo = rate.idxmax(), rate.idxmin()
    zero = 0 if 0 in rate.index else int(x[f].iloc[tr].mode()[0])
    return col_d4.map({1: hi, -1: lo, 0: zero}).astype(int), {"1->": int(hi), "-1->": int(lo), "0->": int(zero)}

X4 = {"risk": pd.DataFrame(index=d4.index), "sign": pd.DataFrame(index=d4.index)}; mapping = {}
for c, f in MAP.items():
    X4["risk"][f], mapping[f] = map_risk(d4[c], f)
    X4["sign"][f] = -d4[c]
# alignment diagnostics: share of D4 rows whose mapped value is outside the UCI training value set
diag = {m: {f: float((~X4[m][f].isin(set(x[f].iloc[tr]))).mean()) for f in FEATS} for m in X4}

res = {"n_features": len(FEATS), "features": FEATS, "risk_mapping": mapping,
       "share_outside_uci_values": {m: {k: round(v, 3) for k, v in d.items() if v > 0} for m, d in diag.items()}}
with threadpool_limits(limits=JOBS):
    xx = x.to_numpy(float); models = {}
    for fam, cands in grid().items():
        best = None
        for i, c in enumerate(cands):
            c.fit(xx[tr], y[tr]); ll = log_loss(y[se], np.clip(c.predict_proba(xx[se])[:, 1], 1e-6, 1 - 1e-6))
            if best is None or ll < best[0]: best = (ll, c, i + 1)
        models[fam] = best[1]; res.setdefault("configs", {})[fam] = best[2]
    P = lambda X: np.column_stack([m.predict_proba(X)[:, 1] for m in models.values()])
    pc = P(xx[ca]); w = dwgf(pc, y[ca]); cut = cutoff(pc @ w, y[ca])
    res["weights"] = np.round(w, 3).tolist(); res["cutoff"] = float(cut)
    s = P(xx[te]) @ w; res["uci_test"] = metrics(y[te], (s >= cut).astype(int), s)
    # The partitions group identical 30-predictor vectors; count exact overlaps of the 24-predictor inputs
    key = pd.Series([tuple(r) for r in x.to_numpy()])
    seen = key[te].isin(set(key[tr])).to_numpy()
    seen_dev = key[te].isin(set(key[np.concatenate([tr, se, ca])])).to_numpy()
    ok_te = (s >= cut).astype(int) == y[te]
    res["uci_test_24pred_overlap"] = {"test_rows": int(len(te)), "match_train": int(seen.sum()),
                                      "match_train_selection_calibration": int(seen_dev.sum()),
                                      "acc_matching_train": float(ok_te[seen].mean()), "acc_not_matching": float(ok_te[~seen].mean())}
    t0 = time.perf_counter();
    for m, X in X4.items():
        s4 = P(X[FEATS].to_numpy(float)) @ w; p4 = (s4 >= cut).astype(int)
        r = metrics(y4, p4, s4); r["acc_ci_host_bootstrap"] = group_boot(p4 == y4, host)
        r["acc_phishing_rows"] = float((p4[y4 == 1] == 1).mean()); r["acc_legit_rows"] = float((p4[y4 == 0] == 0).mean())
        res["d4v_" + m] = r
        pd.DataFrame({"URL": d4.URL, "label": y4, "score": s4, "pred": p4}).to_csv(OUT / f"d4v_predictions_{m}.csv", index=False)
    # single-feature artefact check: best one-feature rule on D4_V (descriptive only)
    best1 = max(((c, v, max(((d4[c] == v) == (y4 == 1)).mean(), ((d4[c] != v) == (y4 == 1)).mean()))
                 for c in MAP for v in d4[c].unique()), key=lambda t: t[2])
    res["best_single_feature_rule_on_d4v"] = {"feature": best1[0], "value": int(best1[1]), "accuracy": float(best1[2])}
    # duplicates in the 24 extractor columns (before alignment) and in the aligned model inputs
    res["d4v_duplicates_extractor_24"] = int(d4[list(MAP)].duplicated().sum())
    res["d4v_duplicates_aligned_inputs"] = int(X4["risk"][FEATS].duplicated().sum())
    res["d4v_distinct_aligned_inputs"] = int(len(X4["risk"][FEATS].drop_duplicates()))
    # URL form: legitimate URLs are home pages; count phishing URLs with a non-root path or query
    def nonroot(u):
        q = urlparse(u if "://" in u else "//" + u)
        return (q.path not in ("", "/")) or bool(q.query)
    nr = d4.URL.map(nonroot).to_numpy()
    res["d4v_url_form"] = {"legit_nonroot": int(nr[y4 == 0].sum()), "phishing_nonroot": int(nr[y4 == 1].sum()),
                           "rule_nonroot_is_phishing_accuracy": float((nr.astype(int) == y4).mean())}
    p4r = pd.read_csv(OUT / "d4v_predictions_risk.csv")
    res["d4v_risk_confusion"] = {"TP": int(((p4r.pred == 1) & (p4r.label == 1)).sum()), "FN": int(((p4r.pred == 0) & (p4r.label == 1)).sum()),
                                 "FP": int(((p4r.pred == 1) & (p4r.label == 0)).sum()), "TN": int(((p4r.pred == 0) & (p4r.label == 0)).sum())}
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(OUT / "d4v_result.json", "w"), indent=1, default=float)

"""Shared pieces for the D4_V, SHAP and latency scripts (same definitions as d4v_eval.py)."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

JOBS, SEED = 4, 347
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
    return float(max(g, key=lambda t: accuracy_score(y, p >= t)))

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

def score(models, w, X):
    return np.column_stack([m.predict_proba(X)[:, 1] for m in models.values()]) @ w

def fit_dwgf(xx, y, tr, se, ca):
    models = {}
    for fam, cands in grid().items():
        best = None
        for c in cands:
            c.fit(xx[tr], y[tr]); ll = log_loss(y[se], np.clip(c.predict_proba(xx[se])[:, 1], 1e-6, 1 - 1e-6))
            if best is None or ll < best[0]: best = (ll, c)
        models[fam] = best[1]
    pc = np.column_stack([m.predict_proba(xx[ca])[:, 1] for m in models.values()])
    w = dwgf(pc, y[ca])
    return models, w, cutoff(pc @ w, y[ca])

def map_d4(d4, xuci, y, tr):
    """Risk mapping (see d4v_eval.py): uses UCI training rows only, never D4_V labels."""
    out = pd.DataFrame(index=d4.index)
    for c, f in MAP.items():
        rate = pd.Series(y[tr]).groupby(xuci[f].to_numpy()[tr]).mean()
        zero = 0 if 0 in rate.index else int(xuci[f].iloc[tr].mode()[0])
        out[f] = d4[c].map({1: rate.idxmax(), -1: rate.idxmin(), 0: zero}).astype(int)
    return out

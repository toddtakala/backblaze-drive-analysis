"""If the 7-day failure model had been watched every quarter, what would the watching have been worth?

    PYTHONPATH=src python scripts/monitoring_rehearsal.py [--from 2019-10-01]

A rehearsal on past quarters of what will happen when a new quarter is loaded. The model is the logistic one, the best in
every test year. It starts as trained on the three years before the first quarter. Then, once a quarter's outcomes are known:

  watch     the model in service is scored on that quarter
  release   a candidate trained on the three years before that quarter is scored on it too. Neither has seen it. The candidate
            goes into service for the next quarter only if its PR-AUC there is at least 5% higher

Rules for an alert, fixed before any result was seen:

  readings  population stability index above 0.25 for any reading, against the data the model was trained on
  flagged   more than twice, or less than half, the 0.5% of healthy drive-days the threshold was set to flag
  accuracy  PR-AUC more than 25% under what the model scored when it was released

An alert is worth something if the model does worse, compared with a freshly trained one, in the quarter after it than in quarters
without one. Three ways of working are compared on the same quarters: never retrain, always retrain, and the release rule.

Writes <reports>/monitoring.json and <reports>/tables/monitoring_{quarters,readings}.csv.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from bbrel import predict as p
from bbrel.paths import DATA, REPORTS, TABLES

FLAG, PSI_LIMIT, ACCURACY_DROP, BETTER = 0.005, 0.25, 0.25, 0.05
JOBS = int(os.environ.get("BBREL_JOBS", 4))
D = lambda s: np.datetime64(s, "D")  # noqa: E731


def window(day, start, end):
    return (day >= D(start)) & (day <= D(end))


def psi(ref, new, w_ref, w_new, bins: int = 10) -> float:
    """Population stability index, with missing readings as a group of their own."""
    ok = ~np.isnan(ref)
    edges = np.unique(np.quantile(ref[ok], np.linspace(0, 1, bins + 1)[1:-1])) if ok.any() else np.array([])
    def share(x, w):
        g = np.where(np.isnan(x), len(edges) + 1, np.searchsorted(edges, np.nan_to_num(x), side="right"))
        return np.maximum(np.bincount(g, w, minlength=len(edges) + 2) / w.sum(), 1e-4)
    a, b = share(ref, w_ref), share(new, w_new)
    return float(((b - a) * np.log(b / a)).sum())


def one_model(args) -> tuple[pd.Timestamp, dict, list, list]:
    """Train on the three years before `start`, then score every quarter from there on."""
    start, quarters, path = args
    lo = start - pd.DateOffset(years=3)
    feats = pd.read_parquet(path, filters=[("date", ">=", lo)])
    day = np.asarray(feats.date, dtype="datetime64[D]")
    tr = feats[window(day, lo, start - pd.Timedelta(p.GAP_DAYS, "D"))]
    m = make_pipeline(FunctionTransformer(p._signed_log1p), StandardScaler(), LogisticRegression(max_iter=2000))
    m.fit(p._linear_matrix(p._matrix(tr)), tr.label.to_numpy(bool), logisticregression__sample_weight=tr.weight.to_numpy(float))
    healthy = tr[~tr.label]
    thr = p._weighted_quantile(m.predict_proba(p._linear_matrix(p._matrix(healthy)))[:, 1], healthy.weight.to_numpy(float), 1 - FLAG)
    ref = tr.sample(min(len(tr), 300_000), random_state=0)
    rows, readings = [], []
    for q in quarters:
        te = feats[window(day, q, q + pd.DateOffset(months=3) - pd.Timedelta(p.HORIZON, "D"))]
        s = m.predict_proba(p._linear_matrix(p._matrix(te)))[:, 1]
        y, w = te.label.to_numpy(bool), te.weight.to_numpy(float)
        shifts = {c: psi(ref[c].to_numpy(float), te[c].to_numpy(float), ref.weight.to_numpy(float), w) for c in p.SMART}
        worst = max(shifts, key=shifts.get)
        rows.append({"trained_to": start, "quarter": q, "pr_auc": p._pr(te, s)[0], "roc_auc": p._pr(te, s)[1], "flagged": float(w[(s >= thr) & ~y].sum() / w[~y].sum()),
                     "recall": float((s[y] >= thr).mean()), "max_psi": shifts[worst], "worst_reading": worst})
        readings += [{"trained_to": start, "quarter": q, "reading": c, "psi": v} for c, v in shifts.items()]
    return rows, readings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="first", default="2019-10-01")
    a = ap.parse_args()
    path = DATA / "features_all.parquet"
    last = pd.to_datetime(pd.read_parquet(path, columns=["date"]).date.max())
    quarters = [q for q in pd.date_range(a.first, last, freq="QS") if q + pd.DateOffset(months=3) - pd.Timedelta(1, "D") <= last]
    with ProcessPoolExecutor(JOBS) as ex:
        got = list(ex.map(one_model, [(q, quarters[i:], path) for i, q in enumerate(quarters)]))
    t = pd.DataFrame([r for rows, _ in got for r in rows])
    pd.DataFrame([r for _, x in got for r in x]).to_csv(TABLES / "monitoring_readings.csv", index=False)
    s = t.set_index(["trained_to", "quarter"])
    # `trained_to` q means trained on data before q, so on quarter q both it and the model in service are unseen by it
    service, released_at, out = quarters[0], s.pr_auc[quarters[0], quarters[0]], []
    for i, q in enumerate(quarters):
        now, fresh = s.loc[(service, q)], s.loc[(q, q)]
        row = {"quarter": q, "in_service": service, "gated": now.pr_auc, "always": fresh.pr_auc, "never": s.pr_auc[quarters[0], q], "gated_recall": now.recall,
               "flagged": now.flagged, "max_psi": now.max_psi, "worst_reading": now.worst_reading,
               "alert_readings": bool(now.max_psi > PSI_LIMIT), "alert_flagged": bool(not FLAG / 2 <= now.flagged <= 2 * FLAG),
               "alert_accuracy": bool(now.pr_auc < (1 - ACCURACY_DROP) * released_at), "released": False}
        if q != service and fresh.pr_auc >= (1 + BETTER) * now.pr_auc:
            service, released_at, row["released"] = q, fresh.pr_auc, True
        out.append(row)
    r = pd.DataFrame(out)
    r["behind_fresh_next"] = (r.gated / r.always).shift(-1)
    r.to_csv(TABLES / "monitoring_quarters.csv", index=False)
    x = r.iloc[1:]
    res = {"quarters": len(r), "releases": int(r.released.sum()), "mean_pr_auc": {k: float(x[k].mean()) for k in ("never", "always", "gated")},
           "quarters_better_than_never": {k: int((x[k] > x.never).sum()) for k in ("always", "gated")}, "compared": len(x),
           "sign_test_always_vs_never": float(stats.binomtest(int((x.always > x.never).sum()), len(x)).pvalue), "alerts": {}}
    for k in ("readings", "flagged", "accuracy"):
        on = r[f"alert_{k}"]
        v = r.behind_fresh_next
        res["alerts"][k] = {"quarters": int(on.sum()), "next_quarter_vs_fresh_after_alert": float(v[on].mean()), "next_quarter_vs_fresh_otherwise": float(v[~on].mean())}
    (REPORTS / "monitoring.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    print(r.drop(columns=["in_service"]).to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()

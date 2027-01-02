"""Was gradient boosting beaten by logistic regression, or by its training weights? And are the 7-day probabilities right?

    BBREL_DATA=<full history> PYTHONPATH=src python scripts/training_weights.py --year 2022     # one test year, run in parallel
    PYTHONPATH=src python scripts/training_weights.py --combine

The yearly contest (predict.yearly_eval) keeps 1 in 100 healthy drive-days and gives each a weight of 100 in training as well
as in scoring. Boosting reacts badly to those weights. Here the same rows, settings and rule for choosing the number of
trees are used, and only the training weights go: a constant shift in log-odds puts the probability back to the true rate,
and the ranking does not need it. Scoring stays weighted. 90 % intervals for the paired difference resample drives.

Calibration: expected against observed failing drive-days, for the published logistic model and for the unweighted models after
the shift, over all rows and in the top 0.05 % of scores.

Writes reports/tables/training_weights.csv and reports/training_weights.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from bbrel import predict as P

PROC = Path(os.environ.get("BBREL_DATA", "data/processed"))
TABLES, OUT = Path("reports/tables"), Path("reports/training_weights.json")
PARTS = Path(os.environ.get("BBREL_PARTS", "reports/tables/_training_weights"))
YEARS, NEG_WEIGHT, BUDGET, BOOT, TOP = range(2019, 2026), 100.0, 0.0065, 200, 0.0005


def one_year(y: int) -> dict:
    td = lambda n: np.timedelta64(n, "D")  # noqa: E731
    f = pd.read_parquet(PROC / "features_all.parquet")
    day = np.asarray(f.date, dtype="datetime64[D]")
    y0 = np.datetime64(f"{y}-10-01")
    tr_end, te_end = y0 - td(P.GAP_DAYS), np.datetime64(f"{y + 1}-09-30") - td(P.HORIZON - 1)
    tr, te = f[(day >= np.datetime64(f"{y - P.TRAIN_YEARS}-10-01")) & (day <= tr_end)], f[(day >= y0) & (day <= te_end)]
    val0, d = tr_end - td(P.SEL_DAYS - 1), np.asarray(tr.date, dtype="datetime64[D]")
    fit, val = d <= val0 - td(P.GAP_DAYS), d >= val0
    X, Xt = P._matrix(tr), P._matrix(te)
    Y, Yt = tr.label.to_numpy(bool), te.label.to_numpy(bool)
    w, wt = tr.weight.to_numpy(float), te.weight.to_numpy(float)
    assert set(np.unique(w)) <= {1.0, NEG_WEIGHT}

    def boost(W):
        make = lambda n: HistGradientBoostingClassifier(  # noqa: E731
            max_iter=n, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            categorical_features=[X.columns.get_loc("manufacturer")], early_stopping=False, random_state=0)
        sel = make(P.MAX_ITER).fit(X[fit], Y[fit], sample_weight=None if W is None else W[fit])
        n = int(np.argmax([average_precision_score(Y[val], p[:, 1], sample_weight=w[val])
                           for p in sel.staged_predict_proba(X[val])])) + 1
        return n, make(n).fit(X, Y, sample_weight=W).predict_proba(Xt)[:, 1]

    shift = lambda p: p / (p + (1 - p) * NEG_WEIGHT)  # noqa: E731
    A = P._linear_matrix(X)
    B = P._linear_matrix(Xt).reindex(columns=A.columns, fill_value=0.0)
    sc = StandardScaler().fit(P._signed_log1p(A))
    lu = LogisticRegression(max_iter=2000).fit(sc.transform(P._signed_log1p(A)), Y).predict_proba(sc.transform(P._signed_log1p(B)))[:, 1]
    nw, gw = boost(w)
    nu, gu = boost(None)
    S = {"logistic_weighted": P._logit_scores(tr, te), "logistic_unweighted": shift(lu), "boosting_weighted": gw, "boosting_unweighted": shift(gu)}
    lead = (pd.to_datetime(te.fail_date) - pd.to_datetime(te.date)).dt.days.to_numpy()
    pre, sn = Yt & (lead > 0), te.serial_number.to_numpy()
    r = {"study_year": y, "trees_weighted": nw, "trees_unweighted": nu, "observed": float((Yt * wt).sum())}
    for k, s in S.items():
        o = np.argsort(-s, kind="stable")
        cum = np.cumsum(wt[o]) / wt.sum()
        thr = s[o][np.searchsorted(cum, BUDGET)]
        top = o[: np.searchsorted(cum, TOP) + 1]
        r |= {f"{k}_pr_auc": average_precision_score(Yt, s, sample_weight=wt),
              f"{k}_caught": pd.Series(s[pre] >= thr).groupby(sn[pre]).max().mean(),
              f"{k}_expected": float((s * wt).sum()), f"{k}_top_expected": float((s * wt)[top].sum()),
              f"{k}_top_observed": float((Yt * wt)[top].sum())}
    codes, n = pd.factorize(sn)[0], te.serial_number.nunique()
    rng = np.random.default_rng(0)
    diffs = {"vs_published": [], "vs_unweighted": []}
    for _ in range(BOOT):
        b = wt * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        k = b > 0
        ap = {m: average_precision_score(Yt[k], S[m][k], sample_weight=b[k]) for m in ("boosting_unweighted", "logistic_weighted", "logistic_unweighted")}
        diffs["vs_published"].append(ap["boosting_unweighted"] - ap["logistic_weighted"])
        diffs["vs_unweighted"].append(ap["boosting_unweighted"] - ap["logistic_unweighted"])
    for k, v in diffs.items():
        r[f"diff_{k}_lo"], r[f"diff_{k}_hi"] = np.quantile(v, [0.05, 0.95])
    return r


def combine() -> None:
    t = pd.DataFrame([json.loads((PARTS / f"{y}.json").read_text()) for y in YEARS])
    t.to_csv(TABLES / "training_weights.csv", index=False)
    b, lw, lu = t.boosting_unweighted_pr_auc, t.logistic_weighted_pr_auc, t.logistic_unweighted_pr_auc
    res = {"years": len(t), "boosting_beats_published_logistic": int((b > lw).sum()), "boosting_beats_unweighted_logistic": int((b > lu).sum()),
           "clear_wins": int((t.diff_vs_unweighted_lo > 0).sum()), "clear_losses": int((t.diff_vs_unweighted_hi < 0).sum()),
           "median_pr_auc": {k: float(t[f"{k}_pr_auc"].median()) for k in
                             ("logistic_weighted", "logistic_unweighted", "boosting_weighted", "boosting_unweighted")},
           "expected_over_observed": {k: (t[f"{k}_expected"] / t.observed).round(3).tolist() for k in
                                      ("logistic_weighted", "logistic_unweighted", "boosting_unweighted")},
           "top_expected_over_observed": {k: (t[f"{k}_top_expected"] / t[f"{k}_top_observed"]).round(3).tolist() for k in
                                          ("logistic_weighted", "logistic_unweighted", "boosting_unweighted")}}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(t.T.to_string())
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int)
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.combine:
        combine()
    else:
        PARTS.mkdir(parents=True, exist_ok=True)
        (PARTS / f"{a.year}.json").write_text(json.dumps(one_year(a.year), default=float))

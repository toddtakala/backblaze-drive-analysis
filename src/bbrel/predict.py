"""Predict drive failure within the next 7 days from SMART telemetry.

Design choices (each is a common way these projects leak or mislead):
  * Label: drive fails on day t..t+6 (H = 7-day horizon). Each failing drive yields
    up to 7 positive rows; all other rows are negative.
  * Time split with a label gap: train on rows dated <= Jun 23 2026 (labels fully known
    by Jun 30), test on Jul 1 - Sep 24 2026 (labels fully known by Sep 30). Each drive fails
    at most once, so no failure event contributes positives to both sides.
  * Model selection on time too: the number of boosting iterations is chosen on the last
    four weeks of the training window (May 27 - Jun 23, fit on rows <= May 19, same 7-day
    label gap), then the model is refit on the whole training window. A random validation
    fraction would put the same drives and adjacent days on both sides.
  * Class imbalance (~1 positive per 4,000 rows): keep every positive, hash-sample
    negatives, and carry inverse-sampling weights into training *and* metrics, so
    precision/PR-AUC reflect true fleet prevalence rather than the sampled ratio.
  * Baselines: Backblaze's published rule of thumb (any of SMART 5/187/188/197/198 > 0)
    and an L2 logistic regression, so the gradient-boosting lift is measured, not assumed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .prep import CANONICAL_MODEL_SQL, MANUFACTURER_SQL, MIN_DATA_HDD_BYTES, connect

HORIZON = 7
TRAIN_END, TEST_START, TEST_END = "2026-06-23", "2026-07-01", "2026-09-24"
SEL_FIT_END, SEL_VAL_START = "2026-05-19", "2026-05-27"  # iteration selection inside train
MAX_ITER = 600
NEG_RATE_TRAIN, NEG_RATE_TEST = 0.01, 0.025
CRITICAL = ["reallocated_sectors", "reported_uncorrectable", "command_timeout",
            "pending_sectors", "offline_uncorrectable"]
SMART = CRITICAL + ["power_on_hours", "power_cycle_count", "load_cycle_count",
                    "temperature_c", "udma_crc_errors"]
DELTA = ["reallocated_sectors", "reported_uncorrectable", "pending_sectors",
         "offline_uncorrectable", "command_timeout", "udma_crc_errors"]
MFRS = ["Seagate", "Toshiba", "WDC", "HGST"]


def build_features(daily: Path, out: Path) -> pd.DataFrame:
    con = connect()
    deltas = ",\n".join(
        f"{c} - first_value({c}) OVER w AS d7_{c}" for c in DELTA)
    sample = (f"CASE WHEN date <= DATE '{TRAIN_END}' THEN {NEG_RATE_TRAIN} "
              f"ELSE {NEG_RATE_TEST} END")
    con.execute(f"""
      COPY (
        WITH d AS (
          SELECT * REPLACE ({CANONICAL_MODEL_SQL} AS model), {MANUFACTURER_SQL} AS manufacturer
          FROM '{daily}'
          WHERE capacity_bytes >= {MIN_DATA_HDD_BYTES}
        ),
        f AS (SELECT serial_number, min(date) AS fail_date FROM d WHERE failure GROUP BY 1),
        x AS (
          SELECT d.date, d.serial_number, d.model, d.manufacturer,
                 round(d.capacity_bytes / 1e12) AS capacity_tb,
                 {", ".join("d." + c for c in SMART)},
                 {deltas},
                 coalesce(f.fail_date BETWEEN d.date AND d.date + {HORIZON - 1}, false) AS label,
                 f.fail_date
          FROM d LEFT JOIN f USING (serial_number)
          WINDOW w AS (PARTITION BY d.serial_number ORDER BY d.date
                       RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW)
        )
        SELECT *, CASE WHEN label THEN 1.0 ELSE 1.0 / ({sample}) END AS weight,
               CASE WHEN date <= DATE '{TRAIN_END}' THEN 'train' ELSE 'test' END AS split
        FROM x
        WHERE (date <= DATE '{TRAIN_END}' OR date BETWEEN DATE '{TEST_START}' AND DATE '{TEST_END}')
          AND (label OR (hash(serial_number || date::VARCHAR) % 100000) < 100000 * ({sample}))
        ORDER BY date, serial_number  -- fixed row order: tree binning subsamples rows, so order must not
                                      -- depend on how the CSVs were read
      ) TO '{out}' (FORMAT parquet)
    """)
    return pd.read_parquet(out)


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[SMART + [f"d7_{c}" for c in DELTA] + ["capacity_tb"]].astype(float).copy()
    X["manufacturer"] = pd.Categorical(df.manufacturer, categories=MFRS).codes.astype(float)
    return X


def train_eval(feats: pd.DataFrame, seed: int = 0) -> dict:
    tr, te = feats[feats.split == "train"], feats[feats.split == "test"]
    Xtr, Xte = _matrix(tr), _matrix(te)
    ytr, yte = tr.label.to_numpy(), te.label.to_numpy()
    wtr, wte = tr.weight.to_numpy(), te.weight.to_numpy()

    def make_gbm(n_iter):
        return HistGradientBoostingClassifier(
            max_iter=n_iter, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, categorical_features=[Xtr.columns.get_loc("manufacturer")],
            early_stopping=False, random_state=seed)

    # choose the iteration count on a later time window inside train
    day = np.asarray(tr.date, dtype="datetime64[D]")
    fit_m = day <= np.datetime64(SEL_FIT_END)
    val_m = day >= np.datetime64(SEL_VAL_START)
    sel = make_gbm(MAX_ITER).fit(Xtr[fit_m], ytr[fit_m], sample_weight=wtr[fit_m])
    val_ap = [average_precision_score(ytr[val_m], p[:, 1], sample_weight=wtr[val_m])
              for p in sel.staged_predict_proba(Xtr[val_m])]
    best_iter = int(np.argmax(val_ap)) + 1

    gbm = make_gbm(best_iter).fit(Xtr, ytr, sample_weight=wtr)
    p_gbm = gbm.predict_proba(Xte)[:, 1]

    logit = make_pipeline(
        FunctionTransformer(_signed_log1p), StandardScaler(), LogisticRegression(max_iter=2000))
    logit.fit(_linear_matrix(Xtr), ytr, logisticregression__sample_weight=wtr)
    p_log = logit.predict_proba(_linear_matrix(Xte))[:, 1]

    rule = (te[CRITICAL].fillna(0) > 0).any(axis=1).to_numpy().astype(float)

    def metrics(score):
        return {"pr_auc": float(average_precision_score(yte, score, sample_weight=wte)),
                "roc_auc": float(roc_auc_score(yte, score, sample_weight=wte))}

    prevalence = float((yte * wte).sum() / wte.sum())
    res = {"prevalence": prevalence,
           "n_train_rows": int(len(tr)), "n_test_rows": int(len(te)),
           "train_pos": int(ytr.sum()), "test_pos": int(yte.sum()),
           "test_failed_drives": int(te.loc[te.label, "serial_number"].nunique()),
           "gbm": metrics(p_gbm), "logistic": metrics(p_log), "rule": metrics(rule),
           "gbm_iterations": best_iter, "gbm_val_pr_auc": float(val_ap[best_iter - 1]),
           "gbm_val_pr_auc_by_iter": [float(v) for v in val_ap[::25]],
           "val_pos": int(ytr[val_m].sum())}

    # rule as an operating point
    tp = (rule * yte * wte).sum()
    res["rule"]["precision"] = float(tp / (rule * wte).sum())
    res["rule"]["recall"] = float(tp / (yte * wte).sum())
    res["rule"]["flag_rate"] = float((rule * wte).sum() / wte.sum())

    # GBM at the same flag budget as the rule -> apples-to-apples lift
    order = np.argsort(-p_gbm)
    cum_w = np.cumsum(wte[order]) / wte.sum()
    k = np.searchsorted(cum_w, res["rule"]["flag_rate"])
    sel = np.zeros_like(yte, dtype=bool)
    sel[order[: k + 1]] = True
    res["gbm_at_rule_budget"] = {
        "precision": float((sel * yte * wte).sum() / (sel * wte).sum()),
        "recall": float((sel * yte * wte).sum() / (yte * wte).sum())}

    # drive-level: share of test failures flagged on >=1 day before failure day,
    # at a threshold that flags 0.5% of healthy drive-days
    neg = ~yte.astype(bool)
    thr = _weighted_quantile(p_gbm[neg], wte[neg], 0.995)
    te2 = te.assign(score=p_gbm)
    pre = te2[te2.label & (te2.date < te2.fail_date)]
    caught = pre.groupby("serial_number").score.max() >= thr
    res["drive_level"] = {"healthy_flag_rate": 0.005, "threshold": float(thr),
                          "failures_with_lead_time": int(len(caught)),
                          "share_caught": float(caught.mean())}

    # drive-clustered bootstrap: positives from one drive are correlated, so resample drives
    res["bootstrap"] = _cluster_bootstrap(te.serial_number.to_numpy(), yte, wte,
                                          {"gbm": p_gbm, "logistic": p_log}, seed=seed)

    curves = {}
    for name, s in [("Gradient boosting", p_gbm), ("Logistic regression", p_log)]:
        p, r, _ = precision_recall_curve(yte, s, sample_weight=wte)
        curves[name] = (r, p)
    res["curves"] = curves

    sub = np.random.default_rng(seed).choice(len(te), size=min(60_000, len(te)), replace=False)
    sub = np.union1d(sub, np.flatnonzero(yte))
    imp = permutation_importance(gbm, Xte.iloc[sub], yte[sub], sample_weight=wte[sub],
                                 scoring="average_precision", n_repeats=5, random_state=seed)
    res["importance"] = (pd.DataFrame({"feature": Xte.columns, "drop_in_pr_auc": imp.importances_mean,
                                       "std": imp.importances_std})
                         .sort_values("drop_in_pr_auc", ascending=False).reset_index(drop=True))
    return res


def _cluster_bootstrap(groups, y, w, scores: dict, reps: int = 200, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    rows_by_group = pd.Series(np.arange(len(y))).groupby(codes).apply(np.asarray).to_numpy()
    draws = {k: [] for k in scores} | {"gbm_minus_logistic": []}
    for _ in range(reps):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate(rows_by_group[pick])
        if y[idx].sum() == 0:
            continue
        ap = {k: average_precision_score(y[idx], s[idx], sample_weight=w[idx]) for k, s in scores.items()}
        for k, v in ap.items():
            draws[k].append(v)
        draws["gbm_minus_logistic"].append(ap["gbm"] - ap["logistic"])
    return {k: {"pr_auc_lo": float(np.percentile(v, 2.5)), "pr_auc_hi": float(np.percentile(v, 97.5))}
            for k, v in draws.items()}


def _signed_log1p(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


def _linear_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Linear-model view: missing SMART -> 0 plus a missingness flag, manufacturer one-hot."""
    out = X.drop(columns="manufacturer").copy()
    for c in out.columns:
        if out[c].isna().any():
            out[f"{c}_missing"] = out[c].isna().astype(float)
    out = out.fillna(0.0)
    for i, m in enumerate(MFRS[1:], start=1):
        out[f"mfr_{m}"] = (X.manufacturer == i).astype(float)
    return out


def _weighted_quantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(cw, q)]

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
    X["manufacturer"] = pd.Index(MFRS).get_indexer(df.manufacturer).astype(float)  # -1 for any other maker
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
    pre = te2[te2.label & (pd.to_datetime(te2.date) < pd.to_datetime(te2.fail_date))]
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


# ------------------------------------------------------------------ yearly test sets (full history)
NEG_RATE_YEARLY = 0.01
TRAIN_YEARS = 3
GAP_DAYS = 8         # train rows end GAP_DAYS before the test year: their 7-day labels are known by then
SEL_DAYS = 28        # iterations chosen on the last 4 weeks of the train window


def build_features_all(daily: Path, out: Path, neg_rate: float = NEG_RATE_YEARLY) -> pd.DataFrame:
    """Features for every drive-day at one negative sampling rate (all positives kept), for yearly splits.
    Rows after a drive's first failure are left out (prep.py)."""
    con = connect()
    deltas = ",\n".join(f"{c} - first_value({c}) OVER w AS d7_{c}" for c in DELTA)
    con.execute(f"""
      COPY (
        WITH d AS (
          SELECT * REPLACE ({CANONICAL_MODEL_SQL} AS model), {MANUFACTURER_SQL} AS manufacturer
          FROM '{daily}' WHERE capacity_bytes >= {MIN_DATA_HDD_BYTES}),
        f AS (SELECT serial_number, min(date) AS fail_date FROM d WHERE failure GROUP BY 1),
        x AS (
          SELECT d.date, d.serial_number, d.model, d.manufacturer, round(d.capacity_bytes / 1e12) AS capacity_tb,
                 {", ".join("d." + c for c in SMART)}, {deltas},
                 coalesce(f.fail_date BETWEEN d.date AND d.date + {HORIZON - 1}, false) AS label, f.fail_date
          FROM d LEFT JOIN f USING (serial_number)
          WHERE f.fail_date IS NULL OR d.date <= f.fail_date
          WINDOW w AS (PARTITION BY d.serial_number ORDER BY d.date
                       RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW))
        SELECT *, (CASE WHEN label THEN 1.0 ELSE {1 / neg_rate} END)::DOUBLE AS weight
        FROM x WHERE label OR (hash(serial_number || date::VARCHAR) % 100000) < {int(100000 * neg_rate)}
        ORDER BY date, serial_number
      ) TO '{out}' (FORMAT parquet)""")
    return pd.read_parquet(out)


def _fit_score(tr: pd.DataFrame, te: pd.DataFrame, sel_fit_end, sel_val_start, seed: int = 0) -> dict:
    """train_eval's models and test metrics, without the bootstrap, curves and importance."""
    Xtr, Xte = _matrix(tr), _matrix(te)
    ytr, yte = tr.label.to_numpy(bool), te.label.to_numpy(bool)
    wtr, wte = tr.weight.to_numpy(float), te.weight.to_numpy(float)

    def make_gbm(n_iter):
        return HistGradientBoostingClassifier(
            max_iter=n_iter, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            categorical_features=[Xtr.columns.get_loc("manufacturer")], early_stopping=False, random_state=seed)

    day = np.asarray(tr.date, dtype="datetime64[D]")
    fit_m, val_m = day <= np.datetime64(sel_fit_end), day >= np.datetime64(sel_val_start)
    sel = make_gbm(MAX_ITER).fit(Xtr[fit_m], ytr[fit_m], sample_weight=wtr[fit_m])
    val_ap = [average_precision_score(ytr[val_m], p[:, 1], sample_weight=wtr[val_m])
              for p in sel.staged_predict_proba(Xtr[val_m])]
    best = int(np.argmax(val_ap)) + 1
    p_gbm = make_gbm(best).fit(Xtr, ytr, sample_weight=wtr).predict_proba(Xte)[:, 1]
    logit = make_pipeline(FunctionTransformer(_signed_log1p), StandardScaler(), LogisticRegression(max_iter=2000))
    logit.fit(_linear_matrix(Xtr), ytr, logisticregression__sample_weight=wtr)
    p_log = logit.predict_proba(_linear_matrix(Xte))[:, 1]
    rule = (te[CRITICAL].fillna(0) > 0).any(axis=1).to_numpy().astype(float)
    out = {"train_rows": int(len(tr)), "train_pos": int(ytr.sum()), "test_rows": int(len(te)),
           "test_pos": int(yte.sum()), "test_failed_drives": int(te.loc[te.label, "serial_number"].nunique()),
           "prevalence": float((yte * wte).sum() / wte.sum()), "gbm_iterations": best,
           "val_pos": int(ytr[val_m].sum())}
    for name, sc in (("gbm", p_gbm), ("logistic", p_log), ("rule", rule)):
        out[f"{name}_pr_auc"] = float(average_precision_score(yte, sc, sample_weight=wte))
        out[f"{name}_roc_auc"] = float(roc_auc_score(yte, sc, sample_weight=wte))
    tp = (rule * yte * wte).sum()
    out["rule_flag_rate"] = float((rule * wte).sum() / wte.sum())
    out["rule_recall"] = float(tp / (yte * wte).sum())
    out["rule_precision"] = float(tp / (rule * wte).sum()) if (rule * wte).sum() else np.nan
    order = np.argsort(-p_gbm)
    k = np.searchsorted(np.cumsum(wte[order]) / wte.sum(), out["rule_flag_rate"])
    s = np.zeros(len(yte), bool)
    s[order[: k + 1]] = True
    out["gbm_recall_at_rule_budget"] = float((s * yte * wte).sum() / (yte * wte).sum())
    out["gbm_precision_at_rule_budget"] = float((s * yte * wte).sum() / (s * wte).sum())
    neg = ~yte.astype(bool)
    thr = _weighted_quantile(p_gbm[neg], wte[neg], 0.995)
    te2 = te.assign(score=p_gbm)
    pre = te2[te2.label & (pd.to_datetime(te2.date) < pd.to_datetime(te2.fail_date))]
    out["drive_share_caught_at_0.5pct"] = float((pre.groupby("serial_number").score.max() >= thr).mean())
    return out


def yearly_eval(feats: pd.DataFrame, years, train_years: int = TRAIN_YEARS, seed: int = 0) -> pd.DataFrame:
    """One test set per study year Y (Oct 1 to Sep 24, labels known by Sep 30): train on the `train_years`
    before it, ending GAP_DAYS before Oct 1; iterations chosen on the train window's last SEL_DAYS days, fit on
    rows ending GAP_DAYS before those."""
    day = np.asarray(feats.date, dtype="datetime64[D]")
    td = lambda n: np.timedelta64(n, "D")  # noqa: E731
    rows = []
    for y in years:
        y0 = np.datetime64(f"{y}-10-01", "D")
        test_end = np.datetime64(f"{y + 1}-09-30", "D") - td(HORIZON - 1)
        if test_end > day.max() - td(HORIZON - 1):
            continue
        tr_end, tr_start = y0 - td(GAP_DAYS), np.datetime64(f"{y - train_years}-10-01", "D")
        val_start = tr_end - td(SEL_DAYS - 1)
        tr = feats[(day >= tr_start) & (day <= tr_end)]
        te = feats[(day >= y0) & (day <= test_end)]
        r = _fit_score(tr, te, str(val_start - td(GAP_DAYS)), str(val_start), seed)
        rows.append({"study_year": y, "train": f"{tr_start} – {tr_end}", "test": f"{y0} – {test_end}", **r})
    return pd.DataFrame(rows)


def _logit_scores(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    logit = make_pipeline(FunctionTransformer(_signed_log1p), StandardScaler(), LogisticRegression(max_iter=2000))
    logit.fit(_linear_matrix(_matrix(tr)), tr.label.to_numpy(bool),
              logisticregression__sample_weight=tr.weight.to_numpy(float))
    return logit.predict_proba(_linear_matrix(_matrix(te)))[:, 1]


def _pr(te: pd.DataFrame, s: np.ndarray) -> tuple[float, float]:
    y, w = te.label.to_numpy(bool), te.weight.to_numpy(float)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan, np.nan
    return float(average_precision_score(y, s, sample_weight=w)), float(roc_auc_score(y, s, sample_weight=w))


def relabel(feats: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Label = failure within `horizon` days (horizon >= HORIZON). Rows already sampled with their weights stay
    a valid weighted sample: rows HORIZON..horizon-1 days before a failure were sampled as negatives, at the
    negative rate, and become positives carrying that rate's weight."""
    f = pd.to_datetime(feats.fail_date)
    gap = (f - pd.to_datetime(feats.date)).dt.days
    return feats.assign(label=gap.between(0, horizon - 1).fillna(False).to_numpy(bool))


def drift_eval(feats: pd.DataFrame, years, horizons=(7, 30, 90), train_years: int = TRAIN_YEARS,
               new_model_months: int = 12) -> pd.DataFrame:
    """The logistic model (the best of the three in every year) and the SMART rule under three changes:
      * training on every earlier year instead of the last `train_years`;
      * a 30- or 90-day horizon instead of 7 days (train window ends horizon + 1 days before the test year;
        the test year ends horizon - 1 days before Sep 30);
      * test drives split by whether their model had been in the fleet less than `new_model_months` at the
        start of the test year (a model the training set has barely seen)."""
    day = np.asarray(feats.date, dtype="datetime64[D]")
    td = lambda n: np.timedelta64(n, "D")  # noqa: E731
    first_seen = feats.groupby("model").date.min()
    rows = []
    for h in horizons:
        fh = feats if h == HORIZON else relabel(feats, h)
        for y in years:
            y0 = np.datetime64(f"{y}-10-01", "D")
            test_end = np.datetime64(f"{y + 1}-09-30", "D") - td(h - 1)
            if test_end > day.max() - td(h - 1):
                continue
            tr_end = y0 - td(max(GAP_DAYS, h + 1))
            te = fh[(day >= y0) & (day <= test_end)]
            rule = (te[CRITICAL].fillna(0) > 0).any(axis=1).to_numpy().astype(float)
            windows = [("3y", np.datetime64(f"{y - train_years}-10-01", "D"))]
            if h == HORIZON:
                windows.append(("all", day.min()))
            for name, tr_start in windows:
                tr = fh[(day >= tr_start) & (day <= tr_end)]
                p = _logit_scores(tr, te)
                base = {"study_year": y, "horizon_d": h, "train": name, "train_from": str(tr_start),
                        "test_pos": int(te.label.sum())}
                lp, lr = _pr(te, p)
                rp, rr = _pr(te, rule)
                prev = float((te.label * te.weight).sum() / te.weight.sum())
                rows.append({**base, "subset": "all", "prevalence": prev, "logistic_pr_auc": lp,
                             "logistic_roc_auc": lr, "rule_pr_auc": rp, "rule_roc_auc": rr})
                if name == "3y" and h == HORIZON:
                    age_m = (pd.Timestamp(str(y0)) - pd.to_datetime(te.model.map(first_seen))).dt.days / 30.44
                    new = (age_m < new_model_months).to_numpy()
                    for sub, msk in (("new models", new), ("established models", ~new)):
                        t2 = te[msk]
                        lp2, lr2 = _pr(t2, p[msk])
                        rp2, rr2 = _pr(t2, rule[msk])
                        rows.append({**base, "subset": sub, "test_pos": int(t2.label.sum()),
                                     "models": int(t2.model.nunique()),
                                     "prevalence": float((t2.label * t2.weight).sum() / t2.weight.sum()) if len(t2) else np.nan,
                                     "logistic_pr_auc": lp2, "logistic_roc_auc": lr2, "rule_pr_auc": rp2,
                                     "rule_roc_auc": rr2})
    out = pd.DataFrame(rows)
    out["logistic_lift"] = out.logistic_pr_auc / out.prevalence
    return out

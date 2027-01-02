"""The 7-day failure model the prediction service runs, as a plain JSON file.

On the full history the L2 logistic regression beat gradient boosting on PR-AUC in every one of the 7
yearly test sets (reports/tables/prediction_by_year.csv), so the service runs the logistic model. That holds only
with the sampling weights in training: without them boosting leads in 5 of 7 (training_weights.csv). A
logistic model is a list of numbers: it is stored as JSON, not a pickle, so a model file can be read,
diffed and checked byte for byte, and scoring needs numpy and nothing else.

The recipe is predict.yearly_eval's: train on the 3 years before a study year, ending GAP_DAYS before it,
with every positive row and 1 % of negatives at weight 100 (features_all.parquet). `fit` reproduces
predict._logit_scores exactly; `score` reproduces the fitted pipeline's predict_proba.

One thing the study code did not have to care about: predict._linear_matrix adds a `<col>_missing` flag
only for columns that have a gap *in the frame it is given*. A request with no gaps would get fewer
columns than training. The model file lists its columns, and `linear_matrix` always builds all of them.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .prep import MIN_DATA_HDD_BYTES as MIN_CAPACITY_BYTES  # noqa: F401  (the model's scope)
from .predict import CRITICAL, DELTA, HORIZON, MFRS, SMART, _signed_log1p, _weighted_quantile

SCHEMA = 1
BASE = SMART + [f"d7_{c}" for c in DELTA] + ["capacity_tb"]   # predict._matrix, without manufacturer
ALARM_QUANTILE = 0.995      # alarm on the top 0.5 % of healthy drive-days, the study's operating point
THRESHOLD_DAYS = 28         # ... measured on the last 4 weeks of the training window


def linear_matrix(df: pd.DataFrame, missing_flags: list[str]) -> np.ndarray:
    """predict._linear_matrix with a fixed column set: BASE, then a flag per column in `missing_flags`,
    then manufacturer one-hot (Seagate is the reference; 'Other' is all zeros)."""
    X = df[BASE].astype(float)
    cols = [X[c].fillna(0.0).to_numpy() for c in BASE]
    cols += [X[c].isna().to_numpy(float) for c in missing_flags]
    cols += [(df.manufacturer == m).to_numpy(float) for m in MFRS[1:]]
    return np.asfortranarray(np.column_stack(cols))  # column-major, as pandas hands it to scikit-learn:
    # the scaler sums in memory order, and a different order moves the fit by ~1e-8


def columns(missing_flags: list[str]) -> list[str]:
    return BASE + [f"{c}_missing" for c in missing_flags] + [f"mfr_{m}" for m in MFRS[1:]]


def fit(train: pd.DataFrame) -> dict:
    """Fit the logistic model on `train` (rows of features_all.parquet) and return it as a dict."""
    flags = [c for c in BASE if train[c].isna().any()]
    Z = _signed_log1p(linear_matrix(train, flags))
    scaler = StandardScaler().fit(Z)
    lr = LogisticRegression(max_iter=2000).fit(scaler.transform(Z), train.label.to_numpy(bool),
                                               sample_weight=train.weight.to_numpy(float))
    model = {"schema": SCHEMA, "kind": "logistic", "horizon_days": HORIZON,
             "base_features": BASE, "missing_flags": flags, "manufacturers": MFRS, "columns": columns(flags),
             "transform": "signed_log1p", "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    # alarm threshold: from training data only, on its last THRESHOLD_DAYS days
    day = pd.to_datetime(train.date)
    recent = (day > day.max() - pd.Timedelta(THRESHOLD_DAYS, "D")) & ~train.label.to_numpy(bool)
    s = score(model, train[recent.to_numpy()])
    model["alarm"] = {"threshold": float(_weighted_quantile(s, train.weight.to_numpy(float)[recent.to_numpy()],
                                                            ALARM_QUANTILE)),
                      "rule": f"weighted {ALARM_QUANTILE:.1%} quantile of healthy drive-days' scores, "
                              f"last {THRESHOLD_DAYS} days of the training window"}
    model["smart_rule"] = {"attributes": CRITICAL, "rule": "any of these raw values > 0 (Backblaze's rule)"}
    return model


def score(model: dict, df: pd.DataFrame) -> np.ndarray:
    """Probability of failure within the horizon, for each row of `df` (BASE columns and manufacturer)."""
    Z = _signed_log1p(linear_matrix(df, model["missing_flags"]))
    z = (Z - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return 1.0 / (1.0 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))


def rule_flag(df: pd.DataFrame) -> np.ndarray:
    return (df[CRITICAL].fillna(0) > 0).any(axis=1).to_numpy()


def data_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the rows a model was trained on: the columns it reads, the label and the weight, in order."""
    cols = ["date", "serial_number", "model", "manufacturer"] + BASE + ["label", "weight"]
    h = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()


def dumps(obj: dict) -> str:
    """Canonical JSON: floats round-trip exactly, so two fits are identical iff their files are."""
    return json.dumps(obj, indent=1, sort_keys=False, allow_nan=False) + "\n"


def evaluate(model: dict, test: pd.DataFrame, reps: int = 200, seed: int = 0) -> dict:
    """Held-out metrics at fleet prevalence (rows carry inverse-sampling weights), with the SMART rule beside."""
    y, w = test.label.to_numpy(bool), test.weight.to_numpy(float)
    s = score(model, test)
    rule = rule_flag(test)
    alarm = s >= model["alarm"]["threshold"]
    before = y & (pd.to_datetime(test.date) < pd.to_datetime(test.fail_date)).to_numpy()  # rows before the failure day
    out = {"rows": int(len(test)), "positive_rows": int(y.sum()),
           "failed_drives": int(test.loc[y, "serial_number"].nunique()),
           "prevalence": float((y * w).sum() / w.sum()),
           "pr_auc": float(average_precision_score(y, s, sample_weight=w)),
           "roc_auc": float(roc_auc_score(y, s, sample_weight=w)),
           "rule_pr_auc": float(average_precision_score(y, rule, sample_weight=w))}
    for name, flag in (("alarm", alarm), ("rule", rule)):
        tp = (flag * y * w).sum()
        pre = test[before].assign(f=flag[before])
        out[name] = {"flag_rate": float((flag * w).sum() / w.sum()),
                     "recall": float(tp / (y * w).sum()),
                     "precision": float(tp / (flag * w).sum()) if (flag * w).sum() else None,
                     "drives_caught_before_failure": float(pre.groupby("serial_number").f.max().mean())}
    # interval for PR-AUC, resampling drives (a drive's rows are not independent)
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(test.serial_number)
    groups = pd.Series(np.arange(len(y))).groupby(codes).apply(np.asarray).to_numpy()
    draws = []
    for _ in range(reps):
        idx = np.concatenate(groups[rng.integers(0, len(uniq), len(uniq))])
        if y[idx].any():
            draws.append(average_precision_score(y[idx], s[idx], sample_weight=w[idx]))
    out["pr_auc_lo"], out["pr_auc_hi"] = (float(np.percentile(draws, q)) for q in (2.5, 97.5))
    return out

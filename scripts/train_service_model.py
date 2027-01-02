"""Train the prediction service's 7-day failure model and write it with its model card.

    PYTHONPATH=src python scripts/train_service_model.py              # model as of the last day of data
    PYTHONPATH=src python scripts/train_service_model.py --as-of 2025-09-30

Writes models/lr7d-<as-of>/model.json and card.json. The recipe is the full-history run's yearly one
(predict.yearly_eval): train on the 3 years before the day after --as-of, ending GAP_DAYS before it.

Before writing, it checks the recipe on the latest year with known labels: the same recipe one year earlier
must give the logistic PR-AUC that run_all.py published for that year (reports/tables/prediction_by_year.csv),
and the JSON model must score exactly as the scikit-learn pipeline the study used. Either mismatch stops it.

A model is written once. Run again on the same data and the script checks that the new fit is identical,
byte for byte, to the one on disk, and exits 1 if it is not: that is the reproducibility test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import sklearn

from bbrel import predict, service_model as sm
from bbrel.paths import DATA as PROC

MODELS = Path("models")
FEATURES = PROC / "features_all.parquet"
DAILY = PROC / "drive_days.parquet"
MANIFEST = Path("data/history/manifest.json")
BY_YEAR = Path("reports/tables/prediction_by_year.csv")
COLS = ["date", "serial_number", "model", "manufacturer"] + sm.BASE + ["label", "fail_date", "weight"]


def window(feats: pd.DataFrame, day: np.ndarray, y0: np.datetime64) -> pd.DataFrame:
    """The training rows for a model that starts scoring on day y0."""
    start = np.datetime64(str(pd.Timestamp(str(y0)) - pd.DateOffset(years=predict.TRAIN_YEARS))[:10])
    return feats[(day >= start) & (day <= y0 - np.timedelta64(predict.GAP_DAYS, "D"))]


def span(df: pd.DataFrame) -> list[str]:
    return [str(df.date.min()), str(df.date.max())]


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--as-of", help="last day of data the model may use (default: the last day in the data)")
    p.add_argument("--reps", type=int, default=200, help="bootstrap resamples for the holdout interval")
    a = p.parse_args()

    if FEATURES.stat().st_mtime < DAILY.stat().st_mtime:
        sys.exit(f"{FEATURES} is older than {DAILY}: rerun scripts/run_all.py first")
    feats = pd.read_parquet(FEATURES, columns=COLS)
    day = np.asarray(feats.date, dtype="datetime64[D]")
    as_of = np.datetime64(a.as_of, "D") if a.as_of else day.max()
    if as_of > day.max():
        sys.exit(f"--as-of {as_of} is after the last day of data, {day.max()}")
    y0 = as_of + np.timedelta64(1, "D")

    # ---- 1. the recipe, one year back, on a year whose labels are all known
    y0h = np.datetime64(str(pd.Timestamp(str(y0)) - pd.DateOffset(years=1))[:10])
    tr_h = window(feats, day, y0h)
    te_h = feats[(day >= y0h) & (day <= as_of - np.timedelta64(predict.HORIZON - 1, "D"))]
    m_h = sm.fit(tr_h)
    exact = predict._logit_scores(tr_h, te_h)
    skew = float(np.max(np.abs(sm.score(m_h, te_h) - exact)))
    if skew > 1e-12:
        sys.exit(f"the JSON model scores differently from the scikit-learn pipeline (max difference {skew:.3g})")
    holdout = sm.evaluate(m_h, te_h, reps=a.reps)
    check = {"json_vs_sklearn_max_abs_diff": skew}
    ref = pd.read_csv(BY_YEAR) if BY_YEAR.exists() else pd.DataFrame()
    year = int(str(y0h)[:4])
    if str(y0h)[5:] == "10-01" and year in set(ref.get("study_year", [])):
        published = float(ref.loc[ref.study_year == year, "logistic_pr_auc"].iloc[0])
        check |= {"run_all_logistic_pr_auc": published, "difference": holdout["pr_auc"] - published}
        if abs(holdout["pr_auc"] - published) > 1e-9:
            sys.exit(f"holdout PR-AUC {holdout['pr_auc']:.6f} does not match run_all's {published:.6f} for {year}")
    print(f"holdout {span(te_h)}: PR-AUC {holdout['pr_auc']:.4f} ({holdout['pr_auc_lo']:.4f}-"
          f"{holdout['pr_auc_hi']:.4f}); matches run_all: {'difference' in check}; scorer skew {skew:.1e}")

    # ---- 2. the model the service runs: the same recipe, on the latest 3 years
    tr = window(feats, day, y0)
    model = sm.fit(tr)
    version = f"lr7d-{as_of}"
    model = {"version": version, **model}
    text = sm.dumps(model)

    con = duckdb.connect()
    fleet = con.execute(f"SELECT count(*) FROM '{DAILY}' WHERE date = DATE '{as_of}' "
                        f"AND capacity_bytes >= {sm.MIN_CAPACITY_BYTES}").fetchone()[0]
    seen = (tr.groupby("model").agg(rows=("label", "size"), drives=("serial_number", "nunique"),
                                    positive_rows=("label", "sum")).sort_index())
    manifest = json.load(open(MANIFEST)) if MANIFEST.exists() else {}
    archives = {k: v["zip_sha256"] for k, v in sorted(manifest.items(), key=lambda kv: kv[1]["first_date"])
                if v["first_date"] <= str(tr.date.max())}
    card = {
        "version": version, "model_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "task": f"probability that a drive fails within {predict.HORIZON} days, from one day's SMART readings "
                f"and their change over the previous 7 days",
        "model": "L2 logistic regression on signed-log1p, standardized features; Backblaze's SMART rule alongside",
        "why_this_model": "beat gradient boosting on PR-AUC in all 7 yearly test sets of the full history "
                          "(reports/tables/prediction_by_year.csv), when both were trained with the sampling weights; trained without them, "
                          "boosting leads in 5 of 7 (reports/tables/training_weights.csv) and is the first challenger",
        "training": {"as_of": str(as_of), "window": span(tr), "rows": int(len(tr)),
                     "positive_rows": int(tr.label.sum()),
                     "failed_drives": int(tr.loc[tr.label, "serial_number"].nunique()),
                     "negative_sampling": f"every positive row; {predict.NEG_RATE_YEARLY:.0%} of the others, "
                                          f"hashed on serial and date, at weight {1 / predict.NEG_RATE_YEARLY:.0f}",
                     "data_sha256": sm.data_hash(tr), "features_file": str(FEATURES),
                     "archives": archives,
                     "archives_sha256": hashlib.sha256(json.dumps(archives).encode()).hexdigest()},
        "holdout": {"recipe": "the same recipe one year earlier, scored on the following year",
                    "train_window": span(tr_h), "test_window": span(te_h), **holdout, "checks": check,
                    "alarms_per_day_at_fleet_size": round(holdout["alarm"]["flag_rate"] * fleet),
                    "fleet_drives_on_as_of": int(fleet)},
        "alarm": model["alarm"],
        "scope": {"min_capacity_bytes": sm.MIN_CAPACITY_BYTES, "hard_drives_only": True,
                  "abstain_on": "a drive model with no rows in the training window, or a drive under 4 TB",
                  "models_seen": seen.astype(int).to_dict("index")},
        "built_with": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "src", "scripts")),
                       "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "scikit_learn": sklearn.__version__},
        "limitations": [
            "A failure date is the day Backblaze removed the drive. Drives pulled on a SMART warning count as "
            "failures, so part of what the model learns is the technicians' rule.",
            f"Positives are about 1 row in {round(1 / holdout['prevalence']):,}. Precision is reported at that "
            f"prevalence; most alarms are on drives that do not fail within the week.",
            "Scores are for Backblaze's fleet and workload. Another fleet's base rate and SMART reporting differ.",
        ],
    }

    out = MODELS / version
    if (out / "model.json").exists():
        old = (out / "model.json").read_text()
        if old != text:
            sys.exit(f"{out}/model.json exists and the new fit differs from it: the model is not reproducible")
        print(f"{out}/model.json reproduced byte for byte")
    else:
        out.mkdir(parents=True)
        (out / "model.json").write_text(text)
        print(f"wrote {out}/model.json")
    (out / "card.json").write_text(sm.dumps(card))
    print(f"wrote {out}/card.json: trained on {span(tr)}, {len(tr):,} rows, {int(tr.label.sum()):,} positive; "
          f"alarm threshold {model['alarm']['threshold']:.3g}")


if __name__ == "__main__":
    main()

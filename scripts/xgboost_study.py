"""XGBoost in two roles: an entrant in the 7-day prediction contest, and a survival model that learns from drives still running.

    PYTHONPATH=src python scripts/xgboost_study.py            # needs xgboost and the processed data; figure 95
    PYTHONPATH=src python scripts/xgboost_study.py --survival # the survival part only, keeping the contest's table
    PYTHONPATH=src python scripts/xgboost_study.py --figure   # redraw figure 95 from the tables

    contest    bbrel.predict's yearly test, unchanged: train on the three years before each study year, pick the number
               of trees on the last four weeks of that window, refit, test on the year. Three entrants: XGBoost as it comes,
               XGBoost told that more errors can never mean less risk (monotone constraints), and XGBoost trained without
               the weight of 100 that each sampled healthy day carries (scripts/training_weights.py says why; scoring keeps
               it). Their scores sit beside the published ones for logistic regression and scikit-learn's gradient boosting,
               on the same rows, and beside those two trained without the weights.
    survival   a different question: of the drives in service on October 1, which fail in the next year, and when? Each
               drive is one row with its SMART state that day. A drive that leaves without failing is censored: it is
               known to have lasted at least that long. XGBoost's survival objectives (accelerated failure time, and Cox)
               use that; a yes/no classifier can't. Fitted on October 2022 to 2024, judged on October 2025. The classical
               comparison is this study's own Cox regression (bbrel.landmark.fit_cox). The boosted models are told which
               drive model each row is, so Cox is also fitted with that, and XGBoost without it.

Writes reports/xgboost_study.json, reports/tables/xgboost_*.csv and reports/figures/95_xgboost.png.
"""
from __future__ import annotations

import argparse
import json
import sys

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from bbrel import landmark as lm, predict, ranking  # noqa: E402
from bbrel.paths import DATA, FIGURES, REPORTS, TABLES  # noqa: E402

OUT = REPORTS / "xgboost_study.json"
TREES, SEED = 600, 0
RISING = predict.CRITICAL + [f"d7_{c}" for c in predict.DELTA]          # counters where more can only mean worse
LANDMARKS_FIT, LANDMARK_TEST, FOLLOW = ("2022-10-01", "2023-10-01", "2024-10-01"), "2025-10-01", 364      # October 1 to September 30
PARAMS = {"tree_method": "hist", "max_depth": 6, "learning_rate": 0.05, "min_child_weight": 5, "reg_lambda": 1.0, "subsample": 0.8,
          "colsample_bytree": 0.8, "n_jobs": 12, "random_state": SEED}


# ---- the contest ----
def enter(tr: pd.DataFrame, te: pd.DataFrame, fit_end, val_start, monotone: bool, weighted: bool = True) -> tuple[np.ndarray, int]:
    """Scores for the test rows, and the number of trees, by the contest's own rule for choosing it."""
    import xgboost as xgb

    Xtr, Xte = predict._matrix(tr), predict._matrix(te)
    y, w = tr.label.to_numpy(int), tr.weight.to_numpy(float)
    day = np.asarray(tr.date, dtype="datetime64[D]")
    fit_m, val_m = day <= np.datetime64(fit_end), day >= np.datetime64(val_start)
    extra = {"monotone_constraints": "(" + ",".join("1" if c in RISING else "0" for c in Xtr.columns) + ")"} if monotone else {}
    probe = xgb.XGBClassifier(n_estimators=TREES, eval_metric="aucpr", **PARAMS, **extra)
    probe.fit(Xtr[fit_m], y[fit_m], sample_weight=w[fit_m] if weighted else None, eval_set=[(Xtr[val_m], y[val_m])], sample_weight_eval_set=[w[val_m]], verbose=False)
    best = int(np.argmax(probe.evals_result()["validation_0"]["aucpr"])) + 1
    final = xgb.XGBClassifier(n_estimators=best, **PARAMS, **extra).fit(Xtr, y, sample_weight=w if weighted else None)
    return final.predict_proba(Xte)[:, 1], best


def contest() -> pd.DataFrame:
    from sklearn.metrics import average_precision_score, roc_auc_score

    feats = pd.read_parquet(DATA / "features_all.parquet")
    day = np.asarray(feats.date, dtype="datetime64[D]")
    td = lambda n: np.timedelta64(n, "D")  # noqa: E731
    published = pd.read_csv(TABLES / "prediction_by_year.csv")
    rows = []
    for y in published.study_year:
        y0 = np.datetime64(f"{y}-10-01", "D")
        test_end = np.datetime64(f"{y + 1}-09-30", "D") - td(predict.HORIZON - 1)
        tr_end, tr_start = y0 - td(predict.GAP_DAYS), np.datetime64(f"{y - predict.TRAIN_YEARS}-10-01", "D")
        val_start = tr_end - td(predict.SEL_DAYS - 1)
        tr, te = feats[(day >= tr_start) & (day <= tr_end)], feats[(day >= y0) & (day <= test_end)]
        yte, wte = te.label.to_numpy(bool), te.weight.to_numpy(float)
        row = {"study_year": int(y), "test_rows": len(te), "test_pos": int(yte.sum())}
        for name, mono, weighted in (("xgboost", False, True), ("xgboost_monotone", True, True), ("xgboost_unweighted", False, False)):
            score, trees = enter(tr, te, str(val_start - td(predict.GAP_DAYS)), str(val_start), mono, weighted)
            row |= {f"{name}_pr_auc": float(average_precision_score(yte, score, sample_weight=wte)), f"{name}_roc_auc": float(roc_auc_score(yte, score, sample_weight=wte)),
                    f"{name}_trees": trees}
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows).merge(published[["study_year", "label", "test_rows", "test_pos", "logistic_pr_auc", "gbm_pr_auc", "rule_pr_auc", "logistic_roc_auc", "gbm_roc_auc", "prevalence"]],
                                   on="study_year", suffixes=("", "_published"))
    assert (out.test_rows == out.test_rows_published).all() and (out.test_pos == out.test_pos_published).all(), "these are not the published contest's rows"
    plain = pd.read_csv(TABLES / "training_weights.csv")[["study_year", "logistic_unweighted_pr_auc", "boosting_unweighted_pr_auc"]]
    return out.drop(columns=["test_rows_published", "test_pos_published"]).merge(plain, on="study_year")


# ---- survival ----
def landmark(day: str) -> pd.DataFrame:
    """Every drive in service on `day`: its SMART state that day, and the days until it failed or left, up to FOLLOW."""
    deltas = ", ".join(f"t.{c} - b.{c} AS d7_{c}" for c in predict.DELTA)
    return duckdb.sql(f"""
        SELECT t.serial_number, m.model, m.manufacturer, m.capacity_tb,
               CASE WHEN m.age_ok THEN (m.entry_age_d + (DATE '{day}' - m.first_date)) / 365.25 END AS age_years,
               {", ".join("t." + c for c in predict.SMART)}, {deltas},
               least(m.last_date - DATE '{day}', {FOLLOW})::INT AS time,
               (m.event AND m.last_date - DATE '{day}' <= {FOLLOW}) AS event
        FROM '{DATA / "drive_days.parquet"}' t JOIN '{DATA / "drives.parquet"}' m USING (serial_number)
        LEFT JOIN (SELECT * FROM '{DATA / "drive_days.parquet"}' WHERE date = DATE '{day}' - 7) b USING (serial_number)
        WHERE t.date = DATE '{day}' AND t.failure = 0 AND m.last_date > DATE '{day}'""").df().assign(landmark=day)


def design(d: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    X = d[predict.SMART + [f"d7_{c}" for c in predict.DELTA] + ["capacity_tb", "age_years"]].astype(float).copy()
    X["manufacturer"] = pd.Index(predict.MFRS).get_indexer(d.manufacturer).astype(float)
    X["drive_model"] = pd.Index(models).get_indexer(d.model).astype(float)            # -1 for a model the fit never saw
    return X


def linear_view(X: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """For the Cox model, which cannot take a missing value: fill with the fit's medians, flag what was filled, squash the counts."""
    out = X.drop(columns=["manufacturer", "drive_model"]).copy()
    out["age_missing"] = out.age_years.isna().astype(float)
    out = out.fillna(medians)
    out = np.sign(out) * np.log1p(np.abs(out))
    for i, m in enumerate(predict.MFRS[1:], start=1):
        out[f"mfr_{m}"] = (X.manufacturer == i).astype(float)
    return out


def judge(test: pd.DataFrame, risk: np.ndarray) -> dict:
    """How well a risk score orders the test drives: concordance with censoring, and AUCs where the outcome is known."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    t, e = test.time.to_numpy(float), test.event.to_numpy(bool)
    out = {"concordance": ranking.concordance(t, e, risk)}
    for h in (90, FOLLOW):
        known, y = ranking.known_by(t, e, h)
        out[f"roc_auc_{h}d"] = float(roc_auc_score(y, risk[known]))
        if h == FOLLOW:
            top = risk[known] >= np.quantile(risk[known], 0.99)
            out |= {"pr_auc_year": float(average_precision_score(y, risk[known])), "top_1pct_share_of_failures": float(y[top].sum() / y.sum()),
                    "top_1pct_precision": float(y[top].mean()), "prevalence_year": float(y.mean())}
    return out


def survival() -> tuple[dict, pd.DataFrame]:
    import xgboost as xgb

    fit = pd.concat([landmark(d) for d in LANDMARKS_FIT], ignore_index=True)
    test = landmark(LANDMARK_TEST)
    models = sorted(fit.model.unique())
    X, Xt = design(fit, models), design(test, models)
    last = fit.landmark == LANDMARKS_FIT[-1]                  # trees are counted on the latest fitted October, then refitted on all three
    t, e = fit.time.to_numpy(float).clip(min=0.5), fit.event.to_numpy(bool)
    base = {"tree_method": "hist", "max_depth": 5, "eta": 0.05, "min_child_weight": 5, "lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 12, "seed": SEED}
    scores, notes = {}, {}

    def boost(params: dict, label_of, name: str, drop: tuple = ()) -> np.ndarray:
        def matrix(Xm, rows):
            m = xgb.DMatrix(Xm[rows].drop(columns=list(drop)))
            label_of(m, rows)
            return m
        every = np.ones(len(X), bool)
        probe = xgb.train({**base, **params}, matrix(X, (~last).to_numpy()), TREES, evals=[(matrix(X, last.to_numpy()), "check")], early_stopping_rounds=40, verbose_eval=False)
        trees = probe.best_iteration + 1
        notes[name] = {"trees": int(trees)}
        return xgb.train({**base, **params}, matrix(X, every), trees).predict(xgb.DMatrix(Xt.drop(columns=list(drop))))

    def aft(m, rows):
        m.set_float_info("label_lower_bound", t[rows])
        m.set_float_info("label_upper_bound", np.where(e[rows], t[rows], np.inf))

    def cox(m, rows):
        m.set_label(np.where(e[rows], t[rows], -t[rows]))      # XGBoost's convention: a negative time is a censored one

    def binary(m, rows):
        m.set_label(e[rows].astype(float))                   # a drive that left early is simply called "did not fail"

    scores["XGBoost, accelerated failure time"] = -boost({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.2}, aft, "aft")
    scores["XGBoost, accelerated failure time, not told the drive model"] = -boost({"objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.2}, aft, "aft_no_model", ("drive_model",))
    scores["XGBoost, Cox"] = boost({"objective": "survival:cox", "eval_metric": "cox-nloglik"}, cox, "cox")
    scores["XGBoost, yes/no within a year"] = boost({"objective": "binary:logistic", "eval_metric": "logloss"}, binary, "binary")

    medians = X.drop(columns=["manufacturer", "drive_model"]).median()
    L, Lt = linear_view(X, medians), linear_view(Xt, medians)
    plain = list(L.columns)
    big = [i for i, n in X.drive_model[e].value_counts().items() if n >= 20]      # a rate of its own for each model with 20 failures or more
    for i in big:
        L[f"model_{int(i)}"], Lt[f"model_{int(i)}"] = (X.drive_model == i).astype(float), (Xt.drive_model == i).astype(float)
    mean, sd = L.mean(), L.std().replace(0, 1)

    def cox_regression(cols: list[str]) -> np.ndarray:
        gamma, _ = lm.fit_cox(t, e, ((L[cols] - mean[cols]) / sd[cols]).to_numpy(float), w=FOLLOW)
        return ((Lt[cols] - mean[cols]) / sd[cols]).to_numpy(float) @ gamma

    scores["Cox regression"] = cox_regression(plain)
    scores["Cox regression, told the drive model"] = cox_regression(list(L.columns))
    scores["Cox regression, age and maker only"] = cox_regression(["age_years", "age_missing", "capacity_tb"] + [c for c in plain if c.startswith("mfr_")])

    table = pd.DataFrame([{"model": name, **judge(test, np.asarray(s, float))} for name, s in scores.items()])
    info = {"fit_landmarks": list(LANDMARKS_FIT), "test_landmark": LANDMARK_TEST, "follow_days": FOLLOW, "fit_rows": len(fit), "fit_failures": int(e.sum()),
            "fit_left_early": int((~e & (fit.time < FOLLOW)).sum()), "test_rows": len(test), "test_failures": int(test.event.sum()),
            "test_left_early": int((~test.event & (test.time < FOLLOW)).sum()), "test_age_missing": int(test.age_years.isna().sum()),
            "test_models_unseen": int((Xt.drive_model < 0).sum()), "trees": notes}
    return info, table


def figure() -> None:
    from bbrel import plots
    plt = plots.plt
    plots.setup()
    c, s = pd.read_csv(TABLES / "xgboost_contest.csv"), pd.read_csv(TABLES / "xgboost_survival.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.38})
    for col, name, color, style in (("logistic_pr_auc", "logistic regression", plots.SERIES[0], "-"), ("gbm_pr_auc", "scikit-learn boosting", plots.NEUTRAL, "-"),
                                    ("xgboost_pr_auc", "XGBoost", plots.SERIES[1], "-"), ("xgboost_monotone_pr_auc", "XGBoost, monotone", plots.SERIES[1], ":"), ("xgboost_unweighted_pr_auc", "XGBoost, trained without weights", plots.SERIES[1], "--"),
                                    ("logistic_unweighted_pr_auc", "logistic, trained without weights", plots.SERIES[0], "--")):
        left.plot(c.label, c[col], marker="o", markersize=4, color=color, linestyle=style, label=name)
    left.set_ylabel("PR-AUC (higher is better)")
    left.set_title("The 7-day contest, by test year")
    left.tick_params(axis="x", labelsize=8.5)
    left.set_ylim(0, 0.12)
    left.legend(fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1), handlelength=3.2, frameon=False)
    order = s.sort_values("concordance")
    colors = [plots.SERIES[1] if n.startswith("XGBoost") else plots.SERIES[0] for n in order.model]
    right.barh(range(len(order)), order.concordance, color=colors, height=0.62)
    for i, v in enumerate(order.concordance):
        right.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
    right.set_yticks(range(len(order)), [n.replace(", ", ",\n") for n in order.model], fontsize=8.5)
    right.set_xlim(0.5, max(0.9, float(order.concordance.max()) + 0.05))
    right.set_xlabel("concordance: how often the riskier-scored drive fails first (0.5 = coin flip)")
    right.set_title("Which drive fails first? October 2025's drives, a year on")
    right.grid(axis="y", visible=False)
    right.set_axisbelow(True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "95_xgboost.png")
    plt.close(fig)


def run(survival_only: bool = False) -> None:
    c = pd.read_csv(TABLES / "xgboost_contest.csv") if survival_only else contest()
    info, s = survival()
    TABLES.mkdir(parents=True, exist_ok=True)
    c.to_csv(TABLES / "xgboost_contest.csv", index=False)
    s.to_csv(TABLES / "xgboost_survival.csv", index=False)
    wins = lambda a, b: int((c[a] > c[b]).sum())  # noqa: E731
    best = s.sort_values("concordance", ascending=False).iloc[0]
    summary = {
        "contest": {"years": len(c), "median_pr_auc": {k: float(c[f"{k}_pr_auc"].median()) for k in ("logistic", "gbm", "xgboost", "xgboost_monotone", "logistic_unweighted", "boosting_unweighted", "xgboost_unweighted")},
                    "years_xgboost_beats_logistic": wins("xgboost_pr_auc", "logistic_pr_auc"), "years_xgboost_beats_sklearn": wins("xgboost_pr_auc", "gbm_pr_auc"),
                    "years_monotone_beats_plain": wins("xgboost_monotone_pr_auc", "xgboost_pr_auc"), "years_monotone_beats_logistic": wins("xgboost_monotone_pr_auc", "logistic_pr_auc"),
                    "years_unweighted_xgboost_beats_logistic": wins("xgboost_unweighted_pr_auc", "logistic_pr_auc"), "years_unweighted_xgboost_beats_unweighted_logistic": wins("xgboost_unweighted_pr_auc", "logistic_unweighted_pr_auc"),
                    "median_trees": {"xgboost": float(c.xgboost_trees.median()), "xgboost_monotone": float(c.xgboost_monotone_trees.median())}},
        "survival": {**info, "best": best.model, "by_model": s.to_dict("records")},
    }
    OUT.write_text(json.dumps(summary, indent=1) + "\n")
    figure()
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--survival", action="store_true")
    a = ap.parse_args()
    figure() if a.figure else run(a.survival)

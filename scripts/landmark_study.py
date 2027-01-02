"""Landmark survival models against the time-varying Cox model (bbrel.landmark)

    conda activate bbrel-surv          # scikit-survival; see environment-surv.yml
    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/landmark_study.py
    PYTHONPATH=src python scripts/landmark_study.py --figure       # redraw figure 48 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/landmark_study.py --figure
    PYTHONPATH=src python scripts/landmark_study.py --year 2024    # needs survival_study.py --year 2024 first

scripts/survival_study.py predicts a drive's risk by holding its SMART state on the landmark day fixed over the
horizon, and over-predicts its riskiest tenth by about 2.5 times. Here the same question is asked directly. Every
drive alive on the first of each month from October 2022 to June 2025 is a training row: its SMART state that day,
and whether it failed in the days that followed, censored at the window. Two models are fitted on these rows:

    landmark Cox     proportional hazards in days since the landmark; one fit for the 30-day horizons (window 37
                     days) and one for the 90-day horizons (97 days)
    survival forest  a random survival forest on the same inputs, fitted once on the 97-day window; its leaf
                     size and features per split are chosen on the last six training landmarks

Both are scored on the survival study's test landmarks (monthly, October 2025 to June 2026) beside its two models,
recomputed here from reports/survival.json, on the same drive-landmarks. Writes reports/landmark.json and
reports/tables/landmark_*.csv; caches rows in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import brier_score, cumulative_dynamic_auc
from sksurv.util import Surv

from bbrel import landmark as lmk
from bbrel import survival as sv
from bbrel.paths import DATA

DAILY, DRIVES = str(DATA / "drive_days.parquet"), str(DATA / "drives.parquet")
CACHE, TABLES = Path("data/survival"), Path("reports/tables")
TRAIN_END = "2025-09-30"
TRAIN_LM = [f"{y}-{m:02d}-01" for y in range(2022, 2026) for m in range(1, 13)
            if "2022-10-01" <= f"{y}-{m:02d}-01" <= "2025-06-01"]
TUNE_FIT_LAST, TUNE_VAL_FIRST = "2024-09-01", "2025-01-01"   # validation follow-up never overlaps the fit's
TEST_LM = [f"{y}-{m:02d}-01" for y, m in [(2025, 10), (2025, 11), (2025, 12)] + [(2026, k) for k in range(1, 7)]]
TEST_END = "2026-09-30"
SETTINGS = [(30, 0), (30, 7), (90, 0), (90, 7)]
PENALIZER = 1e-4
RSF_NEG_PER_EVENT = 1                 # forest: drive-landmarks without a failure kept per failure, reweighted
                                      # (all failures kept); fit time grows faster than the rows
RSF_GRID = [{"min_samples_leaf": l, "max_features": f} for l in (25, 100, 400) for f in (3, 6)]
RSF_TREES = 300
REPS = 200
MODELS = ["Weibull", "Weibull + SMART", "landmark Cox", "survival forest"]
REF = "Weibull + SMART"
YEAR, SUFFIX = 2025, ""


def for_year(year: int) -> None:
    """Move the study to the test year starting October `year`, as survival_study.for_year does: training
    landmarks October year-3 to June year, the forest tuned on the last six of them."""
    global TRAIN_END, TRAIN_LM, TUNE_FIT_LAST, TUNE_VAL_FIRST, TEST_LM, TEST_END, YEAR, SUFFIX
    TRAIN_END, TEST_END = f"{year}-09-30", f"{year + 1}-09-30"
    TRAIN_LM = [f"{y}-{m:02d}-01" for y in range(year - 3, year + 1) for m in range(1, 13)
                if f"{year - 3}-10-01" <= f"{y}-{m:02d}-01" <= f"{year}-06-01"]
    TUNE_FIT_LAST, TUNE_VAL_FIRST = f"{year - 1}-09-01", f"{year}-01-01"
    TEST_LM = [f"{y}-{m:02d}-01" for y, m in [(year, 10), (year, 11), (year, 12)] + [(year + 1, k) for k in range(1, 7)]]
    YEAR, SUFFIX = year, "" if year == 2025 else f"_{year}"


def cached(name: str, build):
    p = CACHE / f"{name}.parquet"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        build().to_parquet(p)
    return pd.read_parquet(p)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def survival_params(r: dict):
    """The survival study's age-only Weibull, its Weibull + SMART curves and the Cox coefficients."""
    def back(d):
        return {k: (v["beta"], v["eta_years"] * 365.25) for k, v in d.items()}
    beta = pd.DataFrame(r["hazard_ratios"]).set_index("covariate").loc[sv.COVARIATES, "coef"].to_numpy()
    return back(r["weibull"]), back(r["weibull_with_smart"]), beta


def age_cumhaz(params: dict, beta: np.ndarray, d: pd.DataFrame):
    """Cumulative hazard since the landmark under an age-scale model, covariates held at the landmark."""
    s, a = d.model.to_numpy(), d.age.to_numpy(float)
    mult = np.exp(d[sv.COVARIATES].to_numpy() @ beta)
    h_a = sv.weibull_cumhaz(params, s, a)
    return lambda off: (sv.weibull_cumhaz(params, s, a + off) - h_a) * mult


def fit_landmark_cox(lm_tr: pd.DataFrame, weib: dict, w: int) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(gamma, H0 on days 0..w, hazard ratio table) of a landmark Cox model on window w, fitted on every training
    drive-landmark; intervals are clustered by drive, since a drive is a row at every landmark it was alive on."""
    from scipy.stats import norm
    X = lmk.features(lm_tr, weib, w)[lmk.FEATURES].to_numpy()
    t, e = lmk.window(lm_tr, w)
    gamma, cov = lmk.fit_cox(t, e, X, cluster=lm_tr.serial_number.to_numpy(), w=w, penalizer=PENALIZER)
    H0 = lmk.breslow_grid(t, e, X @ gamma, w=w)
    se = np.sqrt(np.diag(cov))
    hr = pd.DataFrame({"coef": gamma, "se": se, "hazard_ratio": np.exp(gamma), "hr_lo": np.exp(gamma - 1.96 * se),
                       "hr_hi": np.exp(gamma + 1.96 * se), "p": 2 * norm.sf(np.abs(gamma / se))},
                      index=pd.Index(lmk.FEATURES, name="covariate"))
    return gamma, H0, hr.assign(window_d=w)


def cox_cumhaz(gamma: np.ndarray, H0: np.ndarray, X: pd.DataFrame):
    mult = np.exp(X[lmk.FEATURES].to_numpy() @ gamma)
    w = len(H0) - 1
    return lambda off: H0[np.clip(np.asarray(off).astype(int), 0, w)] * mult


def rsf_frac(event: np.ndarray) -> float:
    return min(1.0, RSF_NEG_PER_EVENT * event.sum() / (~event).sum())


def fit_rsf(X: np.ndarray, t: np.ndarray, e: np.ndarray, wt: np.ndarray, trees: int, seed: int = 0, **kw):
    rsf = RandomSurvivalForest(n_estimators=trees, n_jobs=24, random_state=seed, low_memory=False, **kw)
    return rsf.fit(X, Surv.from_arrays(e, t), sample_weight=wt)


def rsf_chf(rsf, X: np.ndarray, days: list[int], chunk: int = 100_000) -> np.ndarray:
    """Cumulative hazard at each day in `days` (days since the landmark), one column per day."""
    times = rsf.unique_times_
    col = np.searchsorted(times, np.asarray(days), side="right") - 1
    out = np.zeros((len(X), len(days)))
    for i in range(0, len(X), chunk):
        chf = rsf.predict_cumulative_hazard_function(X[i:i + chunk], return_array=True)
        out[i:i + chunk] = np.where(col >= 0, chf[:, np.maximum(col, 0)], 0.0)
    return out


def rsf_cumhaz(table: np.ndarray, days: list[int]):
    """A cumhaz_at from rsf_chf's table: a scalar day picks a column; a per-row day array picks per row."""
    days = np.asarray(days)
    def f(off):
        off = np.asarray(off).astype(int)
        j = np.searchsorted(days, off)
        assert np.all(days[np.minimum(j, len(days) - 1)] == off), "day not in the table"
        return table[:, j] if off.ndim == 0 else table[np.arange(len(table)), j]
    return f


def calibration_fit(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of a logistic regression of the outcome on logit(predicted risk): (0, 1) is perfect."""
    q = np.clip(p, 1e-7, 1 - 1e-7)
    lr = LogisticRegression(penalty=None, max_iter=200).fit(np.log(q / (1 - q))[:, None], y)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def boot_once(rep: int, order, bounds, n, y, scores, seed=0) -> dict:
    rng = np.random.default_rng([seed, rep])
    pick = rng.integers(0, n, n)
    i = np.concatenate([order[bounds[p]:bounds[p + 1]] for p in pick])
    return {k: (roc_auc_score(y[i], s[i]), average_precision_score(y[i], s[i])) for k, s in scores.items()}


def drive_bootstrap(serial, y, scores: dict, reps: int = REPS) -> dict:
    """95% intervals for ROC-AUC and PR-AUC of each model and of its difference from REF, resampling drives."""
    codes, uniq = pd.factorize(serial)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    draws = Parallel(n_jobs=12)(delayed(boot_once)(r, order, bounds, len(uniq), y, scores) for r in range(reps))
    out = {}
    for j, metric in enumerate(["roc_auc", "pr_auc"]):
        for k in scores:
            v = np.array([d[k][j] for d in draws])
            out[f"{metric}|{k}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            if k != REF:
                v = v - np.array([d[REF][j] for d in draws])
                out[f"{metric}|{k}_minus_{REF}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def by_year(lm_tr: pd.DataFrame, lm_te: pd.DataFrame, weib: dict) -> pd.DataFrame:
    """Per landmark year (October to September): drive-landmarks, the share failing within the window, the share
    whose media counters grew in the last 28 days, and the mean age-only Weibull hazard over the window."""
    out = []
    for split, d in [("train", lm_tr), ("test", lm_te[lm_te.model.isin(weib)].reset_index(drop=True))]:
        _, e = lmk.window(d)
        X = lmk.features(d, weib)
        g = pd.DataFrame({"year": (d.landmark - pd.DateOffset(months=9)).dt.year, "e": e, "grew": X.grew_28d,
                          "base": np.exp(X.log_base_hazard)})
        t = g.groupby("year").agg(drive_landmarks=("e", "size"), failed_in_window=("e", "mean"),
                                  grew_28d=("grew", "mean"), age_only_hazard=("base", "mean")).reset_index()
        out.append(t.assign(split=split))
    return pd.concat(out, ignore_index=True)


def tune_rsf(lm_tr: pd.DataFrame, weib: dict) -> tuple[dict, pd.DataFrame]:
    """Pick the forest's leaf size and features per split on held-out training landmarks, by log loss of the
    90-day risk after the first week (the setting the policy uses) among drives whose status is known."""
    fit_m = (lm_tr.landmark <= TUNE_FIT_LAST).to_numpy()
    val_m = (lm_tr.landmark >= TUNE_VAL_FIRST).to_numpy()
    a, b = lm_tr[fit_m].reset_index(drop=True), lm_tr[val_m].reset_index(drop=True)
    Xa, Xb = lmk.features(a, weib).to_numpy(), lmk.features(b, weib).to_numpy()
    ta, ea = lmk.window(a)
    ia, wa = lmk.sample(ea, rsf_frac(ea), seed=1)
    fail, exit_ = lmk.offsets(b)
    in_set = exit_ > 7
    y = ~np.isnan(fail) & (fail > 7) & (fail <= 97)
    known = in_set & (y | (exit_ >= 97))
    ib, wb = lmk.sample(y & known, 0.2, seed=2)          # validation: all failures, a fifth of the rest
    ib = ib[known[ib]]
    wb = np.where(y[ib], 1.0, 5.0)
    rows = []
    for g in RSF_GRID:
        t0 = time.time()
        rsf = fit_rsf(Xa[ia], ta[ia], ea[ia], wa, trees=100, **g)
        tab = rsf_chf(rsf, Xb[ib], [7, 97])
        p = np.clip(1 - np.exp(-(tab[:, 1] - tab[:, 0])), 1e-7, 1 - 1e-7)
        yy = y[ib]
        ll = -np.average(yy * np.log(p) + (1 - yy) * np.log(1 - p), weights=wb)
        rows.append(g | {"log_loss": float(ll), "pr_auc": float(average_precision_score(yy, p, sample_weight=wb)),
                         "observed_over_expected": float(np.sum(wb * yy) / np.sum(wb * p)),
                         "seconds": round(time.time() - t0)})
        log(f"tune {rows[-1]}")
    res = pd.DataFrame(rows)
    best = res.sort_values("log_loss").iloc[0]
    return {"min_samples_leaf": int(best.min_samples_leaf), "max_features": int(best.max_features)}, res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--figure", action="store_true", help="only redraw figure 48")
    p.add_argument("--year", type=int, default=2025, help="test year, October to September (default 2025)")
    a = p.parse_args()
    if a.figure:
        return figure()
    for_year(a.year)
    warnings.filterwarnings("ignore", category=FutureWarning)
    r = json.loads(Path(f"reports/survival{SUFFIX}.json").read_text())
    assert r.get("year", 2025) == YEAR, "survival json is for another year"
    weib, weib_smart, beta = survival_params(r)

    lm_tr = cached(f"landmarks_{TRAIN_LM[0]}_{TRAIN_LM[-1]}",
                   lambda: sv.landmarks(DAILY, DRIVES, TRAIN_LM, TRAIN_END))
    lm_te = cached(f"landmarks_{TEST_LM[0]}_{TEST_LM[-1]}", lambda: sv.landmarks(DAILY, DRIVES, TEST_LM, TEST_END))
    lm_tr = lm_tr[lm_tr.model.isin(weib)].reset_index(drop=True)
    _, e97 = lmk.window(lm_tr)
    log(f"training drive-landmarks {len(lm_tr):,} ({lm_tr.serial_number.nunique():,} drives, "
        f"{lm_tr.landmark.nunique()} landmarks), {int(e97.sum()):,} failures within {lmk.WINDOW} days")

    cox, hrs = {}, []
    for w in sorted({skip + H for H, skip in SETTINGS}):
        t0 = time.time()
        gamma, H0, hr = fit_landmark_cox(lm_tr, weib, w)
        cox[w] = (gamma, H0)
        hrs.append(hr)
        log(f"landmark Cox, window {w} days: {time.time() - t0:.0f}s\n{hr.round(3).to_string()}")

    best, tuning = tune_rsf(lm_tr, weib)
    log(f"forest settings {best}")
    X_tr = lmk.features(lm_tr, weib).to_numpy()
    t_tr, e_tr = lmk.window(lm_tr)
    idx, wt = lmk.sample(e_tr, rsf_frac(e_tr), seed=3)
    t0 = time.time()
    rsf = fit_rsf(X_tr[idx], t_tr[idx], e_tr[idx], wt, trees=RSF_TREES, **best)
    log(f"forest fitted on {len(idx):,} rows in {time.time() - t0:.0f}s")

    known = lm_te.model.isin(weib) & lm_te.model.isin(weib_smart)
    results, calib, boots = [], [], {}
    test_scores = lm_te.loc[known, ["serial_number", "model", "landmark", "age"]].reset_index(drop=True)
    for H, skip in SETTINGS:
        in_set, failed = sv.outcome(lm_te, H, skip)
        m = in_set & known.to_numpy()
        d = lm_te[m].reset_index(drop=True)
        y = failed[m]
        fail, exit_off = lmk.offsets(d)
        stop = np.clip(exit_off, skip, skip + H).astype(int)
        status_known = y | (exit_off >= skip + H)
        Xw = lmk.features(d, weib, skip + H)
        t0 = time.time()
        days = sorted({skip, skip + H} | set(np.unique(stop).tolist()))
        tab = rsf_chf(rsf, lmk.features(d, weib).to_numpy(), days)
        fns = {"Weibull": age_cumhaz(weib, np.zeros_like(beta), d), "Weibull + SMART": age_cumhaz(weib_smart, beta, d),
               "landmark Cox": cox_cumhaz(*cox[skip + H], Xw), "survival forest": rsf_cumhaz(tab, days)}
        # time since `skip` for the IPCW metrics: failures at their day, the rest censored at exit
        tt = np.minimum(np.where(y, fail, exit_off), skip + H + 1) - skip
        surv_y = Surv.from_arrays(y, tt)
        scores = {}
        for k, f in fns.items():
            p, e = lmk.interval(f, skip, H, stop)
            scores[k] = p
            sk = status_known
            q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
            for dec in range(10):
                j = q == dec
                calib.append({"horizon_d": H, "skip_d": skip, "model": k, "decile": dec + 1,
                              "mean_risk": float(p[j].mean()), "expected": float(e[j].sum()),
                              "observed": int(y[j].sum()), "drive_landmarks": int(j.sum())})
            top = p >= np.quantile(p, 0.99)
            c0, c1 = calibration_fit(y[sk], p[sk])
            results.append({
                "horizon_d": H, "skip_d": skip, "model": k, "drive_landmarks": int(m.sum()), "failures": int(y.sum()),
                "roc_auc": float(roc_auc_score(y[sk], p[sk])),
                "pr_auc": float(average_precision_score(y[sk], p[sk])),
                "cd_auc_ipcw": float(cumulative_dynamic_auc(surv_y, surv_y, p, [H])[0][0]),
                "brier_ipcw": float(brier_score(surv_y, surv_y, (1 - p)[:, None], [H])[1][0]),
                "observed_over_expected": float(y.sum() / e.sum()),
                "top_decile_observed_over_expected": float(y[q == 9].sum() / e[q == 9].sum()),
                "calibration_intercept": c0, "calibration_slope": c1,
                "top1pct_share_of_failures": float(y[top].sum() / y.sum()),
                "top1pct_precision": float(y[top].mean())})
            log(f"H={H} skip={skip} {k}: " + ", ".join(f"{a}={b:.4f}" for a, b in results[-1].items()
                                                     if isinstance(b, float)))
            col = np.full(len(test_scores), np.nan)
            col[np.flatnonzero(m[known.to_numpy()])] = p
            test_scores[f"{k}|{H}d_skip{skip}"] = col
        boots[f"{H}d_skip{skip}"] = drive_bootstrap(d.serial_number.to_numpy()[status_known], y[status_known],
                                                    {k: v[status_known] for k, v in scores.items()})
        log(f"H={H} skip={skip}: {int(y.sum()):,} failures in {int(m.sum()):,} drive-landmarks "
            f"({time.time() - t0:.0f}s)")

    # the recomputed survival-study scores must match what it published; the two studies run in different environments,
    # so rounding can swap a few near-tied pairs of drives (1e-9 is about 8 pairs of 7.8 billion)
    worst = 0.0
    for row in results:
        if row["model"] in ("Weibull", "Weibull + SMART"):
            pub = next(x for x in r["results"] if x["model"] == row["model"] and x["horizon_d"] == row["horizon_d"]
                       and x["skip_d"] == row["skip_d"])
            worst = max(worst, abs(pub["roc_auc"] - row["roc_auc"]))
            assert abs(pub["roc_auc"] - row["roc_auc"]) < 1e-7, (row, pub)
    log(f"scores match the survival study within {worst:.1e}")

    TABLES.mkdir(exist_ok=True)
    res = pd.DataFrame(results)
    res.to_csv(TABLES / f"landmark{SUFFIX}_scores.csv", index=False)
    pd.DataFrame(calib).to_csv(TABLES / f"landmark{SUFFIX}_calibration.csv", index=False)
    hr = pd.concat(hrs)
    hr.to_csv(TABLES / f"landmark{SUFFIX}_hazard_ratios.csv")
    tuning.to_csv(TABLES / f"landmark{SUFFIX}_forest_tuning.csv", index=False)
    years = by_year(lm_tr, lm_te, weib)
    years.to_csv(TABLES / f"landmark{SUFFIX}_by_year.csv", index=False)
    test_scores.to_parquet(CACHE / f"landmark_test_scores{SUFFIX}.parquet")
    imp_cols = lmk.FEATURES
    out = {"year": YEAR, "train_landmarks": TRAIN_LM, "train_end": TRAIN_END, "test_landmarks": TEST_LM, "test_end": TEST_END,
           "window_d": lmk.WINDOW, "penalizer": PENALIZER,
           "forest_negatives_per_failure": RSF_NEG_PER_EVENT, "forest_trees": RSF_TREES, "forest_settings": best,
           "forest_features": imp_cols,
           "train_drive_landmarks": int(len(lm_tr)), "train_drives": int(lm_tr.serial_number.nunique()),
           "train_failures_in_window": int(e97.sum()), "test_drive_landmarks": int(known.sum()),
           "hazard_ratios": hr.reset_index().to_dict("records"), "forest_tuning": tuning.to_dict("records"),
           "by_year": years.to_dict("records"), "results": results, "bootstrap": boots}
    Path(f"reports/landmark{SUFFIX}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    with pd.option_context("display.width", 250):
        print(res.drop(columns=["drive_landmarks"]).round(4).to_string(index=False))
    print(json.dumps(boots, indent=1))


LABEL = {"log_reallocated_sectors": "reallocated sectors", "log_pending_sectors": "pending sectors",
         "log_reported_uncorrectable": "reported uncorrectable", "log_offline_uncorrectable": "offline uncorrectable",
         "log_command_timeout": "command timeouts", "grew_28d": "media counters grew, last 28 days"}


def figure() -> None:
    """48: asking the landmark question directly."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    r = json.loads(Path("reports/landmark.json").read_text())
    s = json.loads(Path("reports/survival.json").read_text())
    res = pd.DataFrame(r["results"])
    cal = pd.read_csv(TABLES / "landmark_calibration.csv")
    colors = {"Weibull": NEUTRAL, "Weibull + SMART": SERIES[0], "landmark Cox": SERIES[1],
              "survival forest": SERIES[2]}
    names = {"Weibull": "model and age only", "Weibull + SMART": "Cox on age, state held fixed",
             "landmark Cox": "landmark Cox", "survival forest": "random survival forest"}
    shown = ["Weibull + SMART", "landmark Cox", "survival forest"]
    settings = [(30, 0), (30, 7), (90, 0), (90, 7)]
    ticks = [f"next {H} days" + ("" if k == 0 else "\nfirst week skipped") for H, k in settings]
    fig, ((a1, a2), (a3, a4)) = plt.subplots(2, 2, figsize=(12, 8.6))

    # a: observed over expected by risk decile, 90 days after the first week
    c = cal[(cal.horizon_d == 90) & (cal.skip_d == 7)]
    dec = np.arange(1, 11)
    for m in shown:
        g = c[c.model == m].sort_values("decile")
        a1.plot(dec, g.observed / g.expected, "-o", color=colors[m], ms=4, label=names[m])
    a1.axhline(1, color=TEXT_2, lw=1, ls=":")
    a1.set_yscale("log")
    plain_log_ticks(a1, [0.25, 0.5, 1, 2], axis="y")
    a1.set_ylim(0.25, 2.2)
    a1.set_xticks(dec)
    a1.set_xlabel("Risk decile (10 = riskiest tenth of drive-landmarks)")
    a1.set_ylabel("Observed ÷ expected failures")
    a1.set_title("Calibration by risk decile, next 90 days after the first week", fontsize=10)
    a1.legend(fontsize=8, loc="lower left")

    # b: the test year is quieter than the fleet's age and SMART state suggest
    yr = pd.DataFrame(r["by_year"]).sort_values("year")
    base = yr.iloc[0]
    xs = np.arange(len(yr))
    for col, lab, cl in [("failed_in_window", "failed within 97 days", SERIES[1]),
                         ("grew_28d", "media counters grew, last 28 days", SERIES[0]),
                         ("age_only_hazard", "age-only hazard (model and age)", NEUTRAL)]:
        v = yr[col] / base[col]
        a2.plot(xs, v, "-o", color=cl, ms=5, lw=2, label=lab)
        a2.text(xs[-1] + 0.08, v.iloc[-1], f"{v.iloc[-1]:.2f}×", fontsize=8, color=TEXT_2, va="center")
    a2.axvspan(xs[-1] - 0.5, xs[-1] + 0.5, color=NEUTRAL, alpha=0.12, lw=0)
    a2.text(xs[-1], 0.72, "test year", ha="center", fontsize=8, color=TEXT_2)
    a2.axhline(1, color=TEXT_2, lw=1, ls=":")
    a2.set_xticks(xs, [f"{y}–{str(y + 1)[2:]}" for y in yr.year], fontsize=8.5)
    a2.set_xlim(-0.4, xs[-1] + 0.7)
    a2.set_ylim(0.7, 1.9)
    a2.set_ylabel("Share of drive-landmarks, relative to 2022–23")
    a2.set_xlabel("Landmark year (October to September)")
    a2.set_title("More warning signs, fewer failures", fontsize=10)
    a2.legend(fontsize=8, loc="upper left")
    a2.grid(False, axis="x")

    # c: ranking against the time-varying Cox model, drive-bootstrap intervals
    x = np.arange(len(settings))
    for k, (m, metric, mk, off) in enumerate([("landmark Cox", "roc_auc", "o", -0.24), ("survival forest", "roc_auc", "o", -0.08),
                                              ("landmark Cox", "pr_auc", "s", 0.08), ("survival forest", "pr_auc", "s", 0.24)]):
        v, lohi = [], []
        for H, sk in settings:
            row = res[(res.horizon_d == H) & (res.skip_d == sk)].set_index("model")
            v.append(100 * (row.loc[m, metric] - row.loc[REF, metric]))
            lohi.append(100 * np.array(r["bootstrap"][f"{H}d_skip{sk}"][f"{metric}|{m}_minus_{REF}"]))
        v, lohi = np.array(v), np.array(lohi)
        a3.errorbar(x + off, v, yerr=np.abs(lohi.T - v), fmt=mk, color=colors[m], ms=5, capsize=3,
                    mfc=colors[m] if metric == "roc_auc" else "none",
                    label=f"{names[m]}, {'ROC-AUC' if metric == 'roc_auc' else 'PR-AUC'}")
    a3.axhline(0, color=TEXT_2, lw=1, ls=":")
    a3.set_xticks(x, ticks, fontsize=8.5)
    a3.set_ylabel("Change from Cox on age, points (95% interval)")
    a3.set_title("Better overall ranking, weaker at the very top", fontsize=10)
    a3.set_ylim(-5.5, 4.6)
    a3.legend(fontsize=7.5, loc="upper center", ncol=2)
    a3.grid(False, axis="x")

    # d: hazard ratios, state held over the drive's age vs read once at the landmark
    tv = pd.DataFrame(s["hazard_ratios"]).set_index("covariate").loc[sv.COVARIATES[::-1]]
    lh = pd.DataFrame(r["hazard_ratios"])
    lh = lh[lh.window_d == lmk.WINDOW].set_index("covariate").loc[sv.COVARIATES[::-1]]
    yy = np.arange(len(tv))
    for d, m, off in [(tv, "Weibull + SMART", 0.15), (lh, "landmark Cox", -0.15)]:
        a4.errorbar(d.hazard_ratio, yy + off, xerr=[d.hazard_ratio - d.hr_lo, d.hr_hi - d.hazard_ratio], fmt="o",
                    color=colors[m], ms=5, capsize=3,
                    label={"Weibull + SMART": "Cox on age (time-varying state)",
                           "landmark Cox": f"landmark Cox, {lmk.WINDOW}-day window"}[m])
    a4.axvline(1, color=TEXT_2, lw=1, ls=":")
    a4.set_xscale("log")
    plain_log_ticks(a4, [0.5, 1, 2, 5, 10, 20, 50])
    a4.set_yticks(yy, [LABEL[c] for c in tv.index], fontsize=8.5)
    a4.set_xlabel("Hazard ratio, 95% interval (counts: per 2.7-fold rise)")
    a4.set_title("What the SMART state is worth, two ways", fontsize=10)
    a4.set_xlim(0.7, 80)
    a4.legend(fontsize=8, loc="upper right")
    a4.grid(False, axis="y")
    fig.tight_layout()
    save(fig, "48_survival_landmark")


if __name__ == "__main__":
    main()

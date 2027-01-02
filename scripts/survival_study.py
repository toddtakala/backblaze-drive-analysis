"""Does a drive's SMART state sharpen its life model? (bbrel.survival)

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/survival_study.py
    PYTHONPATH=src python scripts/survival_study.py --figure       # redraw figure 46 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/survival_study.py --figure
    PYTHONPATH=src python scripts/survival_study.py --year 2024    # an earlier test year: *_2024 files, no figure

Fits a Cox model on drive age, stratified by drive model, with time-varying SMART covariates, on October 2022 to
September 2025 (the sequence study's training years). On the test year it predicts, at monthly landmarks, each
live drive's chance of failing in the next 30 or 90 days, and compares two life models on the same drives:

    Weibull            the study's 2-parameter Weibull by drive model, fitted on the same window (age only)
    Weibull + SMART    the Cox model's SMART coefficients on the same Weibull curves, each drive model's scale
                       refitted with them as offsets: h(a) = h0_model(a) * exp(beta · SMART state at the landmark)

The Cox model's own baseline (Breslow, nonparametric) is not used for prediction: it can't extrapolate, and every
drive model is a year older in the test year than anything the training window saw.

Each horizon is scored with and without the first 7 days after the landmark, the days a technician would act on
a warning. Writes reports/tables/survival_*.csv and reports/survival.json; caches rows in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from sklearn.metrics import average_precision_score, roc_auc_score

from bbrel import survival as sv
from bbrel.paths import DATA

DAILY, DRIVES = str(DATA / "drive_days.parquet"), str(DATA / "drives.parquet")
CACHE, TABLES = Path("data/survival"), Path("reports/tables")
TRAIN = ("2022-10-01", "2025-09-30")
TEST_END = "2026-09-30"
LANDMARKS = [f"{y}-{m:02d}-01" for y, m in [(2025, 10), (2025, 11), (2025, 12)] + [(2026, k) for k in range(1, 7)]]
YEAR, SUFFIX = 2025, ""                                # the published test year; others get their own files
SETTINGS = [(30, 0), (30, 7), (90, 0), (90, 7)]        # (horizon days, days skipped after the landmark)
PENALIZER = 1e-4                                       # Seagate reports pending = offline uncorrectable: near-collinear
REPS = 200
MIN_SHAPE = 0.2               # age-only Weibull shapes below this are degenerate fits; fleet models run 0.38-3.2


def for_year(year: int) -> None:
    """Move the study to the test year starting October `year`: three training years before it, landmarks on
    the first of October to June, follow-up to the end of the next September."""
    global TRAIN, TEST_END, LANDMARKS, YEAR, SUFFIX
    TRAIN, TEST_END = (f"{year - 3}-10-01", f"{year}-09-30"), f"{year + 1}-09-30"
    LANDMARKS = [f"{y}-{m:02d}-01" for y, m in [(year, 10), (year, 11), (year, 12)] + [(year + 1, k) for k in range(1, 7)]]
    YEAR, SUFFIX = year, "" if year == 2025 else f"_{year}"


def cached(name: str, build):
    p = CACHE / f"{name}.parquet"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        build().to_parquet(p)
    return pd.read_parquet(p)


def cumhaz_fn(params: dict, beta: np.ndarray):
    """Cumulative hazard of each landmark row at its age + offset days, covariates held at the landmark."""
    def f(lm: pd.DataFrame, offset) -> np.ndarray:
        s, a = lm.model.to_numpy(), lm.age.to_numpy(float) + offset
        return sv.weibull_cumhaz(params, s, a) * np.exp(lm[sv.COVARIATES].to_numpy() @ beta)
    return f


def drive_bootstrap(serial, y, scores: dict, ref: str, reps: int = REPS, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(serial)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    draws = {k: [] for k in scores} | {f"{k}_minus_{ref}": [] for k in scores if k != ref}
    for _ in range(reps):
        pick = rng.integers(0, len(uniq), len(uniq))
        i = np.concatenate([order[bounds[p]:bounds[p + 1]] for p in pick])
        a = {k: roc_auc_score(y[i], s[i]) for k, s in scores.items()}
        for k in scores:
            draws[k].append(a[k])
            if k != ref:
                draws[f"{k}_minus_{ref}"].append(a[k] - a[ref])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


STATES = {   # SMART states for the example curves (raw counts; grew = media counters grew in the last 28 days)
    "no media errors": {},
    "100 reallocated sectors, stable": {"reallocated_sectors": 100},
    "8 pending sectors, growing": {"reallocated_sectors": 8, "pending_sectors": 8, "offline_uncorrectable": 8,
                                   "grew": True},
}


def example_curves(rows: pd.DataFrame, beta: np.ndarray, lm: pd.DataFrame, weib: dict, weib_smart: dict) -> pd.DataFrame:
    """Predicted survival over the next year for drives of the commonest test model at its median age on the first
    landmark, in each of STATES, and for the same model and age with no SMART input (Weibull by model)."""
    first = lm[lm.landmark == lm.landmark.min()]
    model = first.model.value_counts().index[0]
    age = float(first[first.model == model].age.median())
    t = np.arange(0, 366)
    s = np.full(len(t), model)
    a0 = np.full(len(t), age)
    dH0 = sv.weibull_cumhaz(weib, s, age + t) - sv.weibull_cumhaz(weib, s, a0)
    out = [pd.DataFrame({"state": "model and age only", "day": t, "survival": np.exp(-dH0)})]
    for name, st in STATES.items():
        x = np.array([np.log1p(st.get(c, 0)) for c in sv.COUNTS] + [float(st.get("grew", False))])
        dH = (sv.weibull_cumhaz(weib_smart, s, age + t) - sv.weibull_cumhaz(weib_smart, s, a0)) * np.exp(x @ beta)
        out.append(pd.DataFrame({"state": name, "day": t, "survival": np.exp(-dH)}))
    df = pd.concat(out, ignore_index=True)
    df["model"], df["age_years"] = model, age / 365.25
    return df


LABEL = {"log_reallocated_sectors": "reallocated sectors", "log_pending_sectors": "pending sectors",
         "log_reported_uncorrectable": "reported uncorrectable", "log_offline_uncorrectable": "offline uncorrectable",
         "log_command_timeout": "command timeouts", "grew_28d": "media counters grew\nin the last 28 days"}


def figure() -> None:
    """46: does a drive's SMART state sharpen its life model?"""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    r = json.loads(Path("reports/survival.json").read_text())
    res = pd.DataFrame(r["results"])
    cal = pd.read_csv(TABLES / "survival_calibration.csv")
    curves_p = TABLES / "survival_example_curves.csv"
    if not curves_p.exists():
        raise SystemExit(f"{curves_p} is written by the full run")
    cur = pd.read_csv(curves_p)
    colors = {"Weibull": NEUTRAL, "Weibull + SMART": SERIES[0]}
    names = {"Weibull": "model and age only (Weibull)", "Weibull + SMART": "plus SMART state"}
    fig, ((a1, a2), (a3, a4)) = plt.subplots(2, 2, figsize=(12, 8.6))

    # a: hazard ratios
    hr = pd.DataFrame(r["hazard_ratios"]).set_index("covariate").loc[sv.COVARIATES[::-1]]
    yy = np.arange(len(hr))
    a1.errorbar(hr.hazard_ratio, yy, xerr=[hr.hazard_ratio - hr.hr_lo, hr.hr_hi - hr.hazard_ratio], fmt="o",
                color=SERIES[0], ms=6, capsize=3)
    a1.axvline(1, color=TEXT_2, lw=1, ls=":")
    for i, (v, c) in enumerate(zip(hr.hazard_ratio, hr.index)):
        a1.text(v * (0.78 if v > 10 else 1.12), i, f"{v:.2f}×" if v < 10 else f"{v:.0f}×", fontsize=8.5,
                color=TEXT_2, va="center", ha="right" if v > 10 else "left")
    a1.set_xscale("log")
    plain_log_ticks(a1, [0.5, 1, 2, 5, 10, 20, 50])
    a1.set_yticks(yy, [LABEL[c] for c in hr.index], fontsize=8.5)
    a1.set_xlabel("Hazard ratio at the same drive model and age, 95% interval\n(counts: per 2.7-fold rise)")
    a1.set_title("What raises a drive's hazard", fontsize=10)
    a1.grid(False, axis="y")

    # b: ROC-AUC by horizon, with and without the first week
    settings = [(30, 0), (30, 7), (90, 0), (90, 7)]
    x = np.arange(len(settings))
    for k, (m, off) in enumerate(zip(["Weibull", "Weibull + SMART"], [-0.13, 0.13])):
        v = np.array([res[(res.horizon_d == H) & (res.skip_d == s) & (res.model == m)].roc_auc.iloc[0]
                      for H, s in settings])
        ci = np.array([r["bootstrap_roc_auc"][f"{H}d_skip{s}"][m] for H, s in settings])
        a2.errorbar(x + off, v, yerr=np.abs(ci.T - v), fmt="o", color=colors[m], ms=6, capsize=3, label=names[m])
    a2.set_xticks(x, [f"next {H} days" + ("" if s == 0 else "\nfirst week skipped") for H, s in settings], fontsize=8.5)
    a2.axhline(0.5, color=TEXT_2, lw=1, ls=":")
    a2.set_ylim(0.45, 1)
    a2.set_ylabel("ROC-AUC, failure within the horizon")
    a2.set_title("Ranking live drives at monthly landmarks, 2025–26", fontsize=10)
    a2.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 0.12))
    a2.grid(False, axis="x")

    # c: calibration, 90 days with the first week skipped
    c = cal[(cal.horizon_d == 90) & (cal.skip_d == 7)]
    lo = max(0.5, min(c.expected.min(), c.observed[c.observed > 0].min()) * 0.7)
    hi = max(c.expected.max(), c.observed.max()) * 1.4
    a3.plot([lo, hi], [lo, hi], color=TEXT_2, lw=1, ls=":")
    for m in ["Weibull", "Weibull + SMART"]:
        g = c[c.model == m]
        a3.plot(g.expected, g.observed.clip(lower=lo), "-o", color=colors[m], ms=4, label=names[m])
    a3.set_xscale("log")
    a3.set_yscale("log")
    a3.set_xlim(lo, hi)
    a3.set_ylim(lo, hi)
    a3.set_xlabel("Expected failures in the decile")
    a3.set_ylabel("Observed failures")
    a3.set_title("Calibration by risk decile, next 90 days after the first week", fontsize=10)
    a3.legend(fontsize=8, loc="upper left")

    # d: one drive model at one age, different SMART states
    style = {"model and age only": (NEUTRAL, "--"), "no media errors": (SERIES[0], "-"),
             "100 reallocated sectors, stable": (SERIES[2], "-"), "8 pending sectors, growing": (SERIES[1], "-")}
    for st, (col, ls) in style.items():
        g = cur[cur.state == st]
        a4.plot(g.day, 100 * (1 - g.survival), ls, color=col, lw=2, label=st)
    a4.set_xlabel("Days from now")
    a4.set_ylabel("% failed (predicted)")
    a4.set_yscale("log")
    a4.set_ylim(0.01, 100)
    plain_log_ticks(a4, [0.01, 0.1, 1, 10, 100], axis="y")
    a4.set_xlim(0, 365)
    a4.set_title(f"One model and age ({cur.model.iloc[0]}, {cur.age_years.iloc[0]:.1f} years), "
                 "four SMART states", fontsize=10)
    a4.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "46_survival_cox")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--figure", action="store_true", help="only redraw figure 46")
    p.add_argument("--year", type=int, default=2025, help="test year, October to September (default 2025)")
    a = p.parse_args()
    if a.figure:
        return figure()
    for_year(a.year)
    warnings.filterwarnings("ignore", category=FutureWarning)
    t0 = time.time()
    rows = cached(f"train_{TRAIN[0]}_{TRAIN[1]}", lambda: sv.counting_process(DAILY, DRIVES, *TRAIN))
    lm = cached(f"landmarks_{LANDMARKS[0]}_{LANDMARKS[-1]}", lambda: sv.landmarks(DAILY, DRIVES, LANDMARKS, TEST_END))
    print(f"rows {len(rows):,} for {rows.serial_number.nunique():,} drives, {rows.event.sum():,} failures; "
          f"landmark rows {len(lm):,} ({time.time() - t0:.0f}s)", flush=True)

    fit_rows = rows[rows.groupby("model").event.transform("sum") > 0]
    t0 = time.time()
    cph = CoxTimeVaryingFitter(penalizer=PENALIZER).fit(
        fit_rows[["serial_number", "model", "start", "stop", "event"] + sv.COVARIATES], event_col="event",
        id_col="serial_number", strata=["model"])
    beta = cph.params_.loc[sv.COVARIATES].to_numpy()
    print(f"Cox fitted in {time.time() - t0:.0f}s", flush=True)
    hr = cph.summary[["coef", "se(coef)", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    hr.columns = ["coef", "se", "hazard_ratio", "hr_lo", "hr_hi", "p"]
    print(hr.round(3).to_string())

    fit_rows = fit_rows.reset_index(drop=True)
    zero = np.zeros_like(beta)
    weib = sv.fit_weibull_baseline(fit_rows, zero, min_shape=MIN_SHAPE)
    # shape from the age-only fit: with SMART state in, 3 years of exposure can't pin the age curve down
    weib_smart = sv.fit_weibull_baseline(fit_rows, beta, shapes={k: v[0] for k, v in weib.items()})
    preds = {"Weibull": cumhaz_fn(weib, zero), "Weibull + SMART": cumhaz_fn(weib_smart, beta)}

    known = lm.model.isin(weib) & lm.model.isin(weib_smart)
    results, calib, boots = [], [], {}
    for H, skip in SETTINGS:
        in_set, failed = sv.outcome(lm, H, skip)
        m = in_set & known.to_numpy()
        d = lm[m].reset_index(drop=True)
        y = failed[m]
        exit_off = (d.exit_date - d.landmark).dt.days.to_numpy() + 1
        stop = np.clip(exit_off, skip, skip + H)
        # status at the horizon is known if the drive failed within it or was seen to its end
        status_known = y | (exit_off >= skip + H)
        scores = {}
        for k, f in preds.items():
            h0 = f(d, skip)
            p = 1 - np.exp(-(f(d, skip + H) - h0))
            e = f(d, stop) - h0
            scores[k] = p
            q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
            for dec in range(10):
                j = (q == dec).to_numpy()
                calib.append({"horizon_d": H, "skip_d": skip, "model": k, "decile": dec + 1,
                              "mean_risk": float(p[j].mean()), "expected": float(e[j].sum()),
                              "observed": int(y[j].sum()), "drive_landmarks": int(j.sum())})
            top = p >= np.quantile(p, 0.99)
            results.append({"horizon_d": H, "skip_d": skip, "model": k, "drive_landmarks": int(m.sum()),
                            "failures": int(y.sum()),
                            "roc_auc": float(roc_auc_score(y[status_known], p[status_known])),
                            "pr_auc": float(average_precision_score(y[status_known], p[status_known])),
                            "observed_over_expected": float(y.sum() / e.sum()),
                            "top1pct_share_of_failures": float(y[top].sum() / y.sum()),
                            "top1pct_precision": float(y[top].mean())})
        sk = status_known
        boots[f"{H}d_skip{skip}"] = drive_bootstrap(d.serial_number.to_numpy()[sk], y[sk],
                                                    {k: v[sk] for k, v in scores.items()}, "Weibull")
        print(f"H={H} skip={skip}: {int(y.sum()):,} failures in {int(m.sum()):,} drive-landmarks", flush=True)

    res = pd.DataFrame(results)
    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / f"survival{SUFFIX}_scores.csv", index=False)
    pd.DataFrame(calib).to_csv(TABLES / f"survival{SUFFIX}_calibration.csv", index=False)
    hr.to_csv(TABLES / f"survival{SUFFIX}_hazard_ratios.csv")
    out = {"year": YEAR, "train": TRAIN, "landmarks": LANDMARKS, "test_end": TEST_END, "penalizer": PENALIZER,
           "min_weibull_shape": MIN_SHAPE, "train_rows": int(len(rows)), "train_drives": int(rows.serial_number.nunique()),
           "train_failures": int(rows.event.sum()), "strata_with_failures": int(fit_rows.model.nunique()),
           "landmark_rows": int(len(lm)), "landmark_rows_unknown_model": int((~known).sum()),
           "hazard_ratios": hr.reset_index().to_dict("records"), "log_likelihood": float(cph.log_likelihood_),
           "weibull": {k: {"beta": b, "eta_years": e / 365.25} for k, (b, e) in weib.items()},
           "weibull_with_smart": {k: {"beta": b, "eta_years": e / 365.25} for k, (b, e) in weib_smart.items()},
           "results": results, "bootstrap_roc_auc": boots}
    Path(f"reports/survival{SUFFIX}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(res.round(4).to_string(index=False))
    print(json.dumps(boots, indent=1))
    if SUFFIX:                     # figure 46 and its example curves stay on the published year
        return
    example_curves(fit_rows, beta, lm, weib, weib_smart).to_csv(TABLES / "survival_example_curves.csv", index=False)
    figure()


if __name__ == "__main__":
    main()

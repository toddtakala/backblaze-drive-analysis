"""Run the full reliability analysis: tables -> reports/tables, figures -> reports/figures,
headline numbers -> reports/metrics.json.

    python -m bbrel.ingest && python -m bbrel.prep && python scripts/run_all.py
    python scripts/run_all.py --fault-tree     # only the fault tree, on the stored metrics (after repair_window.py)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from bbrel import (DUCKDB_MEMORY, DUCKDB_THREADS, afr, alarms, apc, burnin, causes, cm_efficacy, cohorts, comprisk, demo, fmea, forecast, fta, glfp, importance, lse, maintenance,
                   oos, policy_sim, predict, redundancy, retire, shrinkage, spares, spc, specs, timeline, warranty)
from bbrel.plots import MFR_COLOR, NEUTRAL, SERIES, SURFACE, TEXT, TEXT_2, plain_log_ticks, save, setup
from bbrel.weibull import fit_weibull_ltrc, retruncate, ltrc_product_limit, probability_plot_points

warnings.filterwarnings("ignore", category=FutureWarning)
from bbrel.paths import DATA as PROC, METRICS, TABLES  # noqa: E402  (BBREL_DATA, BBREL_REPORTS)
MIN_MODEL_DRIVE_DAYS = 50_000
MIN_WEIBULL_FAILURES = 20
COST_RATIOS = [3, 5, 10, 20]
BASE_COST_RATIO = 10  # unplanned failure ~10x a planned swap (rebuild I/O, dispatch, redundancy risk)
AFR_TARGETS = [2.0, 5.0]
# Special-cause windows. The one-year study located two by hand from its weekly Laney u'-chart: the year-end
# holiday shutdown and the April 2026 failure cluster. Over the full history the holiday window is tested in
# every study year (HOLIDAY_MD) and clusters are detected from each year's weekly chart (CLUSTERS, set in
# main()). The study's own windows are still evaluated in 2025-26 as a regression check against main.
HOLIDAY = ("2025-12-19", "2026-01-04")
CAMPAIGN = ("2026-04-07", "2026-05-03")
HOLIDAY_MD = ("12-19", "01-04")
YEARS: list = []           # study years tested (start years of ORIGINS)
CLUSTERS = pd.DataFrame()  # detected failure clusters: study_year, start, end, ...
CLUSTER_MIN_FAILURES = 50  # SMART fingerprint only for clusters with at least this many failures
PERIOD = ""  # e.g. "Oct 2025 – Sep 2026", set from the data in main()
LAST_YEAR = ("", "")  # the last 365 days of the data: "this year" in a whole-history run, the whole study in a one-year run
ORIGINS: list = []    # study-year origins (Oct 1) with a complete year of data after them; see bbrel.timeline
# Failure forecast: backtest = fit on the first half, predict the second; forward = the next 12 months.
# Both are reset from the data in main(): the backtest is the last 6-month origin, the forward forecast
# starts at the last day of data. The rolling backtest uses every Apr 1 and Oct 1 from ROLL_FIRST.
BACKTEST = ("2025-10-01", "2026-03-31", "2026-09-30")   # last year's start, freeze date, horizon end
FORWARD = ("2026-09-30", "2027-09-30")
ROLL_FIRST = 2018
ROLL_HORIZONS = (6, 12)  # months
# Shrunk model rates and the early-warning screen: half-split check and screen settings
SHRINK_SPLIT_MONTH = "2026-03"       # estimate on Oct-Mar, predict Apr-Sep (the last study year; reset in main())
SCREEN_WINDOW, SCREEN_BURN_IN = 3, 3  # 3-month windows, screened from the 4th month on
SCREEN_FROM = "2017-10"               # first month screened in a full-history run (the first origin)


DC_START = ""


def daily_dc_start():
    """First day the datacenter column is reported."""
    return duckdb.connect().execute(
        f"SELECT min(date) FROM '{PROC / 'drive_days.parquet'}' WHERE datacenter IS NOT NULL").fetchone()[0]


def in_clusters(dates) -> np.ndarray:
    """True where a date (or integer day number) falls in any detected failure cluster."""
    a = np.asarray(dates)
    d = (a.astype("int64").astype("datetime64[D]") if np.issubdtype(a.dtype, np.integer)
         else np.asarray([np.datetime64(v, "D") for v in a]))
    out = np.zeros(len(d), bool)
    for r in CLUSTERS.itertuples(index=False):
        out |= (d >= np.datetime64(r.start)) & (d <= np.datetime64(r.end))
    return out


def last_year_clusters() -> pd.DataFrame:
    return CLUSTERS[CLUSTERS.study_year == YEARS[-1]]


def afr_by_datacenter(drives: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """AFR by datacenter on exposure from `start` (when the column begins) to `end`, with exact intervals."""
    d = drives[drives.datacenter.notna()].copy()
    d["datacenter"] = d.datacenter.astype(str)
    cells = afr.lexis_split(d, [start, str(pd.Timestamp(end) + pd.Timedelta(1, "D"))[:10]], age_edges_y=(0, 100),
                            by=["datacenter"])
    g = cells.groupby("datacenter").agg(drive_years=("drive_years", "sum"), failures=("failures", "sum")).reset_index()
    g["drives"] = g.datacenter.map(d[pd.to_datetime(d.last_date) >= pd.Timestamp(start)].groupby("datacenter").size())
    g["drive_days"] = g.drive_years * 365.25
    g["afr_pct"] = 100 * g.failures / (g.drive_days / 365.0)
    lo, hi = afr.poisson_ci(g.failures, g.drive_days / 365.0)
    g["afr_lo"], g["afr_hi"] = 100 * lo, 100 * hi
    g["from"], g["to"] = start, end
    return g.sort_values("afr_pct").reset_index(drop=True)


def study_year_afr(daily: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """AFR per study year (Oct–Sep) from the daily counts, fleet-wide or by `by`; partial years are marked."""
    by = by or []
    d = daily.assign(study_year=timeline.study_year(daily.date).to_numpy())
    g = d.groupby(["study_year"] + by).agg(days=("date", "nunique"), drive_days=("drives", "sum"),
                                         failures=("failures", "sum")).reset_index()
    days_all = d.groupby("study_year").date.nunique()
    g["drives_mean"] = g.drive_days / g.study_year.map(days_all)
    if not by:
        g["models"] = g.study_year.map(d[d.drives > 0].groupby("study_year").model.nunique())
    first, last = timeline.year_start(d.date.min()), pd.Timestamp(d.date.max()).date()
    g["complete"] = [timeline.year_span(y)[0] >= first and timeline.year_span(y)[1] <= last for y in g.study_year]
    g["label"] = g.study_year.map(timeline.label)
    g["afr_pct"] = 100 * g.failures / (g.drive_days / 365.0)
    lo, hi = afr.poisson_ci(g.failures, g.drive_days / 365.0)
    g["afr_lo"], g["afr_hi"] = 100 * lo, 100 * hi
    return g


def main() -> None:
    setup()
    TABLES.mkdir(parents=True, exist_ok=True)
    drives = pd.read_parquet(PROC / "drives.parquet")
    drives["event"] = drives.event.astype(bool)
    daily = pd.read_parquet(PROC / "daily_counts.parquet")
    global PERIOD, LAST_YEAR, ORIGINS, YEARS, CLUSTERS, BACKTEST, FORWARD
    d0, d1 = (np.datetime64(x, "D").astype(object) for x in (daily.date.min(), daily.date.max()))
    PERIOD = f"{d0:%b %Y} – {d1:%b %Y}"
    LAST_YEAR = tuple(str(x) for x in timeline.last_year(d1))
    o6 = pd.Timestamp(d1) + pd.Timedelta(1, "D") - pd.DateOffset(months=6)
    BACKTEST = (LAST_YEAR[0], str((o6 - pd.Timedelta(1, "D")).date()), str(d1))
    FORWARD = (str(d1), str((pd.Timestamp(d1) + pd.DateOffset(years=1)).date()))
    ORIGINS = timeline.origins(d1)
    # a one-year run has no complete origin year from 2017: its single study year is the one tested
    YEARS = [o.year for o in ORIGINS] or [timeline.study_year(d0)]
    # weekly charts within each study year; failure clusters are the runs of weeks above the year's limit
    wk_years = spc.yearly_charts(daily, YEARS, weekly=True)
    CLUSTERS = spc.detect_clusters(wk_years)
    M: dict = {}

    # ---------------------------------------------------------------- fleet + AFR
    fleet = afr.afr_table(drives.assign(all="fleet"), "all").iloc[0]
    M["fleet"] = {"drives": int(fleet.drives), "drive_days": int(fleet.drive_days),
                  "failures": int(fleet.failures), "afr_pct": fleet.afr_pct,
                  "afr_lo": fleet.afr_lo, "afr_hi": fleet.afr_hi,
                  "models": int(drives.model.nunique()),
                  "age_ok_drives": int(drives.age_ok.sum()),
                  "age_ok_failures": int((drives.age_ok & drives.event).sum()),
                  "dates": [str(daily.date.min()), str(daily.date.max())]}
    ly = daily[pd.to_datetime(daily.date).between(*LAST_YEAR)]
    M["last_year"] = {"dates": list(LAST_YEAR), "drive_days": int(ly.drives.sum()), "failures": int(ly.failures.sum()),
                      "afr_pct": float(100 * ly.failures.sum() / (ly.drives.sum() / 365.0))}
    sy = study_year_afr(daily)
    sy.to_csv(TABLES / "afr_by_study_year.csv", index=False)
    sy_model = study_year_afr(daily, by=["model", "manufacturer"])
    sy_model.to_csv(TABLES / "afr_by_study_year_model.csv", index=False)
    M["afr_by_study_year"] = sy[["study_year", "label", "drives_mean", "drive_days", "failures", "afr_pct", "afr_lo",
                                 "afr_hi", "models"]].round(3).to_dict("records")

    by_model = afr.afr_table(drives, ["model", "manufacturer", "capacity_tb"], MIN_MODEL_DRIVE_DAYS)
    by_mfr = afr.afr_table(drives, "manufacturer")
    by_cap = afr.afr_table(drives, "capacity_tb", MIN_MODEL_DRIVE_DAYS).sort_values("capacity_tb")
    # datacenter is reported only from DC_START (2023-07 in the full history): exposure before it is cut away,
    # so the table covers the same period for every datacenter instead of whichever drives survived into it
    global DC_START
    DC_START = str(daily_dc_start())
    by_dc = afr_by_datacenter(drives, DC_START, str(d1))
    for name, t in [("afr_by_model", by_model), ("afr_by_manufacturer", by_mfr),
                    ("afr_by_capacity", by_cap), ("afr_by_datacenter", by_dc)]:
        t.to_csv(TABLES / f"{name}.csv", index=False)
    M["models_ranked"] = len(by_model)
    M["best_model"] = by_model.iloc[0][["model", "afr_pct", "afr_lo", "afr_hi", "drives"]].to_dict()
    M["worst_model"] = by_model.iloc[-1][["model", "afr_pct", "afr_lo", "afr_hi", "drives"]].to_dict()
    M["afr_by_manufacturer"] = by_mfr.set_index("manufacturer")[["afr_pct", "afr_lo", "afr_hi", "median_age_y"]].to_dict("index")

    # pairwise exact rate-ratio tests between manufacturers (Bonferroni)
    rows = []
    mf = by_mfr.set_index("manufacturer")
    names = list(mf.index)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            p = afr.rate_ratio_test(mf.at[a, "failures"], mf.at[a, "drive_days"],
                                    mf.at[b, "failures"], mf.at[b, "drive_days"])
            rows.append({"a": a, "b": b, "rate_ratio": (mf.at[a, "afr_pct"] / mf.at[b, "afr_pct"]),
                         "p_value": p, "p_bonferroni": min(1.0, p * len(names) * (len(names) - 1) / 2)})
    pd.DataFrame(rows).to_csv(TABLES / "manufacturer_rate_ratio_tests.csv", index=False)

    fig_afr_by_model(by_model, fleet.afr_pct)

    # ------------------------------------------------------- age-adjusted Poisson GLM
    cuts = [timeline.year_start(d0)] + [timeline.year_span(y)[1] + pd.Timedelta(1, "D") for y in
                                        range(timeline.study_year(d0), timeline.study_year(d1) + 1)]
    irr, glm_info = afr.poisson_glm_split(drives, cuts, year_term=len(cuts) > 2)
    irr.to_csv(TABLES / "glm_incidence_rate_ratios.csv", index=False)
    M["glm"] = glm_info
    irr_dc, glm_dc = afr.poisson_glm_split(drives, [DC_START, str(pd.Timestamp(d1) + pd.Timedelta(1, "D"))[:10]],
                                           year_term=False, datacenter=True)
    irr_dc.to_csv(TABLES / "glm_incidence_rate_ratios_datacenter.csv", index=False)
    M["glm_datacenter"] = {**glm_dc, "from": DC_START,
                           "manufacturer_irr": irr_dc[irr_dc.term.str.contains("manufacturer")].assign(
                               term=lambda d: d.term.str.extract(r"\[T\.(.+)\]")[0]).set_index("term")[
                               ["irr", "irr_lo", "irr_hi", "p_value"]].to_dict("index")}
    M["glm_manufacturer_irr"] = irr[irr.term.str.contains("manufacturer")].assign(
        term=lambda d: d.term.str.extract(r"\[T\.(.+)\]")[0]).set_index("term")[
        ["irr", "irr_lo", "irr_hi", "p_value"]].to_dict("index")
    fig_irr(irr)
    # brand at the level of drive models; and the fleet's year-to-year swings split into age/model mix and year
    M["model_level"] = model_level_section(drives, cuts)

    # ------------------------------------------------------------- bathtub / hazard
    age_ok = drives[drives.age_ok].copy()
    edges = np.arange(0, 10.5, 0.5)
    bands = afr.exposure_by_age_band(age_ok, edges, by=["manufacturer"])
    bands_all = afr.exposure_by_age_band(age_ok, edges)
    bands.to_csv(TABLES / "afr_by_age_band_manufacturer.csv", index=False)
    bands_all.to_csv(TABLES / "afr_by_age_band_fleet.csv", index=False)
    fig_bathtub(bands, bands_all)
    M["afr_by_age_band_fleet"] = bands_all[["band_lo", "afr_pct", "afr_lo", "afr_hi", "drive_years", "failures"]].round(3).to_dict("records")

    # ------------------------------------------- IDEMA R2-98 reporting periods (0-3, 3-6, 6-12 mo, 1-5 y)
    idema = idema_periods(age_ok)
    idema.to_csv(TABLES / "afr_idema_periods.csv", index=False)
    M["idema_r2_98"] = idema_summary(idema, age_ok)

    # ---------------------------------------------------------------- Kaplan-Meier
    fig_km(age_ok)

    # ------------------------------------------------------------- Weibull per model
    wb_rows, fits = [], {}
    for model, g in age_ok.groupby("model"):
        if g.event.sum() < MIN_WEIBULL_FAILURES:
            continue
        e, x, ev, a0, dropped = retruncate(g.entry_age_d / 365.25, g.exit_age_d / 365.25, g.event)
        if ev.sum() < MIN_WEIBULL_FAILURES:
            continue
        fit = fit_weibull_ltrc(e, x, ev)
        fits[model] = (fit, g)
        # sensitivity: if the detected failure clusters were proactive removals rather than failures,
        # those drives are censored at removal, not failed. Does the bathtub regime survive?
        in_camp = in_clusters(g.last_date)
        e2, x2, ev2, *_ = retruncate(g.entry_age_d / 365.25, g.exit_age_d / 365.25, g.event & ~in_camp)
        sens = fit_weibull_ltrc(e2, x2, ev2) if ev2.sum() >= 2 else None
        s = fit.summary()
        s.update(beta_ex_clusters=sens.beta if sens else np.nan,
                 beta_ex_clusters_lo=sens.beta_lo if sens else np.nan,
                 beta_ex_clusters_hi=sens.beta_hi if sens else np.nan,
                 regime_ex_clusters=sens.summary()["regime"] if sens else "",
                 cluster_failures=int((g.event & in_camp).sum()))
        s.update(model=model, manufacturer=g.manufacturer.iloc[0], capacity_tb=g.capacity_tb.iloc[0],
                 a0_y=a0, dropped_below_a0=dropped,
                 age_min_y=g.entry_age_d.min() / 365.25, age_max_y=g.exit_age_d.max() / 365.25,
                 afr_pct=100 * g.event.sum() / (g.drive_days.sum() / 365))
        wb_rows.append(s)
    wb = pd.DataFrame(wb_rows).sort_values("beta").reset_index(drop=True)
    # an unidentified fit's eta / B-lives are artifacts of the optimizer bound -- don't report them
    blank = ["eta", "eta_lo", "eta_hi", "b1", "b1_lo", "b1_hi", "b10", "b10_lo", "b10_hi", "mttf"]
    wb.loc[~wb.identified, blank] = np.nan
    cols =["model", "manufacturer", "capacity_tb", "n", "failures", "afr_pct", "beta", "beta_lo", "beta_hi",
            "eta", "eta_lo", "eta_hi", "lr_p_exponential", "identified", "regime", "b1", "b1_lo", "b1_hi",
            "b10", "b10_lo", "b10_hi", "mttf", "a0_y", "dropped_below_a0", "age_min_y", "age_max_y",
            "cluster_failures", "beta_ex_clusters", "beta_ex_clusters_lo", "beta_ex_clusters_hi",
            "regime_ex_clusters"]
    wb[cols].to_csv(TABLES / "weibull_by_model.csv", index=False)
    M["weibull_regimes"] = wb.regime.value_counts().to_dict()
    M["weibull_models"] = len(wb)
    M["weibull_regimes_ex_clusters"] = wb[wb.identified].regime_ex_clusters.value_counts().to_dict()
    M["weibull_regime_changes_ex_clusters"] = (
        wb[wb.identified & (wb.regime != wb.regime_ex_clusters)]
        [["model", "regime", "regime_ex_clusters", "beta", "beta_ex_clusters"]].round(2).to_dict("records"))
    fig_weibull_beta(wb)
    fig_b10(wb)
    fig_probability_plots(fits, wb)

    # ------------------------------- two failure modes: GLFP (Meeker sec. 23.1), where early life is observed
    gl, gl_fits = glfp_by_model(age_ok, wb)
    gl.to_csv(TABLES / "glfp_by_model.csv", index=False)
    M["glfp"] = {"min_young_drive_years": GLFP_MIN_YOUNG_DY, "min_failures": GLFP_MIN_FAILURES,
                 "models": gl.round(4).to_dict("records")}
    fig_glfp(gl, gl_fits, age_ok)

    # --------------------------------------------------- replacement policy
    # Preventive replacement can only beat run-to-failure under wear-out (beta > 1, LR-significant);
    # every other model gets "run to failure" and is left to AFR / SPC monitoring.
    pol = []
    for _, r in wb.iterrows():
        fit, _g = fits[r.model]
        p90 = float(np.percentile(_g.exit_age_d / 365.25, 90))
        row = {"model": r.model, "manufacturer": r.manufacturer, "regime": r.regime,
               "beta": r.beta, "beta_lo": r.beta_lo, "b10_y": r.b10, "b10_lo_y": r.b10_lo,
               "fleet_age_p90_y": p90, "age_max_observed_y": r.age_max_y}
        if r.regime.startswith("wear-out"):
            for cr in COST_RATIOS:
                o = maintenance.optimal_age_replacement(fit, cr)
                row[f"t_star_cr{cr}_y"], row[f"savings_cr{cr}_pct"] = o["t_star_y"], o["savings_pct"]
            for tgt in AFR_TARGETS:
                row[f"age_hazard_{tgt:g}pct_y"] = maintenance.hazard_threshold_age(fit, tgt)
            row["r_next_year_at_p90_age"] = fit.conditional_reliability(p90, 1.0)
            t_rec = row[f"t_star_cr{BASE_COST_RATIO}_y"]
            row["recommended_interval_y"] = t_rec
            row["years_until_p90_cohort_due"] = t_rec - p90
            row["recommendation"] = (f"replace at ~{t_rec:.1f} y (Cf/Cp={BASE_COST_RATIO}); "
                                     + ("oldest 10% already past it" if t_rec <= p90
                                        else f"oldest 10% due in {12 * (t_rec - p90):.0f} months"))
        else:
            row["recommendation"] = "run to failure; monitor AFR (no wear-out signal)"
        pol.append(row)
    pol = pd.DataFrame(pol)
    pol.to_csv(TABLES / "replacement_policy.csv", index=False)
    wear = pol[pol.regime.str.startswith("wear-out")].sort_values("beta", ascending=False)
    M["replacement_wearout_models"] = wear[["model", "beta", "b10_y", "t_star_cr10_y", "savings_cr10_pct",
                                             "age_hazard_5pct_y", "fleet_age_p90_y", "age_max_observed_y",
                                             "recommendation"]].round(2).to_dict("records")
    if len(wear):
        fig_replacement(fits[wear.iloc[0].model][0], wear.iloc[0].model)

    # ------------------------------------------------------------------- SPC
    # Daily u'-chart within each study year (Phase I, the one-year study's chart for its year), plus each
    # year against the previous year's centre and sigma_z (Phase II). Trend and weekday tests per year.
    u = spc.yearly_charts(daily, YEARS)
    u.to_csv(TABLES / "u_chart_daily.csv", index=False)
    wk = wk_years
    wk.to_csv(TABLES / "u_chart_weekly.csv", index=False)
    yt = spc.yearly_tests(daily, YEARS)
    per_year = (u.groupby("study_year").agg(days=("date", "size"), center_per_10k=("center", "first"),
                                             sigma_z=("sigma_z", "first"), rule1_days=("rule1", "sum"),
                                             rule1_laney_days=("rule1_laney", "sum"), rule4_days=("rule4", "sum"),
                                             p2_high_days=("high_p2", "sum"), p2_low_days=("low_p2", "sum"))
                .reset_index()
                .merge(wk.groupby("study_year").agg(weeks=("date", "size"), weekly_sigma_z=("sigma_z", "first"),
                                                    laney_weeks=("rule1_laney", "sum"),
                                                    p2_high_weeks=("high_p2", "sum"),
                                                    p2_low_weeks=("low_p2", "sum")).reset_index(), on="study_year")
                .merge(yt, on="study_year"))
    per_year.insert(1, "label", per_year.study_year.map(timeline.label))
    per_year.to_csv(TABLES / "spc_by_year.csv", index=False)
    last = u[u.study_year == YEARS[-1]]
    M["spc"] = {"study_year": timeline.label(YEARS[-1]),  # the latest year, in the one-year study's terms
                "center_per_10k": float(last.center.iloc[0]), "rule1_days": int(last.rule1.sum()),
                "rule4_days": int(last.rule4.sum()), "sigma_z": float(last.sigma_z.iloc[0]),
                "rule1_laney_days": int(last.rule1_laney.sum()),
                "rule1_laney_dates": [str(x) for x in last.date[last.rule1_laney]],
                "rule1_dates": [str(x) for x in last.date[last.rule1]],
                "trend": spc.trend_test(spc.year_frames(daily, [YEARS[-1]])[YEARS[-1]]),
                "years": [timeline.label(y) for y in YEARS],
                "by_year": per_year.round(4).to_dict("records"),
                "phase2": {"days_high": int(u.high_p2.sum()), "days_low": int(u.low_p2.sum()),
                           "weeks_high": int(wk.high_p2.sum()), "weeks_low": int(wk.low_p2.sum()),
                           "years_with_4plus_shifted_weeks": int(((per_year.p2_high_weeks + per_year.p2_low_weeks) >= 4).sum())},
                "years_with_trend": int((per_year.trend_p < 0.05).sum())}
    fig_u_chart(u)

    # ---------------------------------------------------------- special causes
    # holiday: the same Dec 19 - Jan 4 window in every year, each against its own year, then pooled
    test_daily = daily[np.isin(timeline.study_year(daily.date).to_numpy(), YEARS)]
    wd = spc.weekday_effect(test_daily)
    pd.DataFrame({"weekday": list(wd["rate_index"]), "rate_index": list(wd["rate_index"].values()),
                  "failures": list(wd["failures"].values())}).to_csv(TABLES / "failures_by_weekday.csv", index=False)
    hol, hol_pooled = spc.recurring_window(daily, YEARS, *HOLIDAY_MD)
    # clusters: detected from the weekly charts (main() start), each against the rest of its own year
    cl = spc.windows_in_year(daily, CLUSTERS) if len(CLUSTERS) else pd.DataFrame(columns=["study_year", "start", "end"])
    cl_pooled = spc.pooled_windows(daily, YEARS, CLUSTERS) if len(CLUSTERS) else {}
    win_rows = [hol.assign(window="holiday"), cl.assign(window="cluster")]
    # the one-year study's hand-located windows, in their own year: compared with main by check_against_study
    if timeline.study_year(HOLIDAY[0]) == YEARS[-1]:
        study_w = pd.DataFrame({"study_year": YEARS[-1], "start": [HOLIDAY[0], CAMPAIGN[0]],
                                "end": [HOLIDAY[1], CAMPAIGN[1]]})
        win_rows.append(spc.windows_in_year(daily, study_w).assign(window=["study_holiday", "study_campaign"]))
    windows = pd.concat(win_rows, ignore_index=True)
    windows.insert(0, "window", windows.pop("window"))
    windows.insert(2, "label", windows.study_year.map(timeline.label))
    windows.to_csv(TABLES / "special_cause_windows.csv", index=False)
    # the same clusters, looked for in real time: a CUSUM on weekly counts against a trailing baseline
    M["prospective"] = prospective_section(daily)
    frames = spc.year_frames(daily, YEARS)
    camp = pd.concat([spc.window_by_model(frames[r.study_year], r.start, r.end).assign(cluster=r.start)
                      for r in CLUSTERS.itertuples(index=False)], ignore_index=True) if len(CLUSTERS) else \
        pd.DataFrame(columns=["cluster", "model", "manufacturer", "excess", "p_value", "rr_lo"])
    camp.insert(0, "cluster", camp.pop("cluster"))
    camp.to_csv(TABLES / "cluster_by_model.csv", index=False)
    lyc = camp[camp.cluster.isin(last_year_clusters().start)]
    weeks_per_year = float(CLUSTERS.weeks.sum() / len(YEARS)) if len(CLUSTERS) else 0.0
    M["special_causes"] = {
        "years": [timeline.label(y) for y in YEARS],
        "weekly": {"weeks": int(len(wk)), "rule1_laney_weeks": int(wk.rule1_laney.sum()),
                   "rule1_laney_week_starts": [str(x) for x in wk.date[wk.rule1_laney]]},
        "weekday": wd, "weekday_years_significant": int((yt.weekday_p < 0.05).sum()),
        "holiday": {"window": list(HOLIDAY_MD), "pooled": hol_pooled,
                    "by_year": hol[["study_year", "start", "end", "failures", "rate_ratio", "rr_lo", "rr_hi",
                                    "p_value"]].round(4).to_dict("records")},
        "clusters": {"detected": int(len(CLUSTERS)), "weeks_per_year": weeks_per_year,
                     "years_with_cluster": int(CLUSTERS.study_year.nunique()) if len(CLUSTERS) else 0,
                     "pooled": cl_pooled,
                     "list": cl.drop(columns=[c for c in ("peak_u",) if c in cl]).round(4).to_dict("records"),
                     "excess_failures": float(camp.excess.clip(lower=0).sum()) if len(camp) else 0.0,
                     "models_elevated": int(((camp.p_value < 0.05) & (camp.rr_lo > 1)).sum()) if len(camp) else 0,
                     "models_tested": int(len(camp))},
        "study_windows": windows[windows.window.str.startswith("study_")].round(4).to_dict("records"),
        # used by the one-origin backtests until stage 3 replaces them
        "last_year_cluster_excess": float(lyc.excess.clip(lower=0).sum()) if len(lyc) else 0.0,
    }
    fig_special_causes(wk, wd, hol, cl, hol_pooled)

    # ------------------------------------------------------------- temperature
    t = drives[drives.mean_temp_c.notna()].copy()
    t["temp_band"] = pd.cut(t.mean_temp_c, [0, 25, 30, 35, 40, 45, 80], right=False).astype(str)
    temp = afr.afr_table(t, "temp_band").sort_values("temp_band", key=lambda c: c.str.extract(r"(\d+)")[0].astype(int))
    temp.to_csv(TABLES / "afr_by_temperature.csv", index=False)
    M["afr_by_temperature"] = temp.set_index("temp_band")[["afr_pct", "afr_lo", "afr_hi", "drives"]].to_dict("index")

    # ---------------------------------------------------------------- prediction
    feats_path = PROC / "features.parquet"
    daily_path = PROC / "drive_days.parquet"
    fresh = feats_path.exists() and feats_path.stat().st_mtime > daily_path.stat().st_mtime
    feats = pd.read_parquet(feats_path) if fresh else predict.build_features(daily_path, feats_path)
    pr = predict.train_eval(feats)
    pr["importance"].to_csv(TABLES / "prediction_feature_importance.csv", index=False)
    M["prediction"] = {k: v for k, v in pr.items() if k not in ("curves", "importance")}
    fig_pr(pr)
    fig_importance(pr["importance"])
    # yearly test sets: train on the 3 years before each study year, test on that year
    if len(YEARS) > 1:
        fa_path = PROC / "features_all.parquet"
        fresh = fa_path.exists() and fa_path.stat().st_mtime > daily_path.stat().st_mtime
        feats_all = pd.read_parquet(fa_path) if fresh else predict.build_features_all(daily_path, fa_path)
        pby = predict.yearly_eval(feats_all, [y for y in YEARS if y >= PREDICT_FIRST_YEAR])
        pby.insert(1, "label", pby.study_year.map(timeline.label))
        pby.to_csv(TABLES / "prediction_by_year.csv", index=False)
        M["prediction"]["by_year"] = pby.round(5).to_dict("records")
        M["prediction"]["by_year_summary"] = {
            "years": int(len(pby)), "train_years": predict.TRAIN_YEARS, "negative_rate": predict.NEG_RATE_YEARLY,
            **{f"median_{k}": float(pby[k].median()) for k in ("gbm_pr_auc", "logistic_pr_auc", "rule_pr_auc",
                                                               "gbm_recall_at_rule_budget", "rule_recall",
                                                               "drive_share_caught_at_0.5pct", "prevalence")},
            "gbm_beats_logistic": int((pby.gbm_pr_auc > pby.logistic_pr_auc).sum()),
            "gbm_beats_rule": int((pby.gbm_pr_auc > pby.rule_pr_auc).sum())}
        fig_prediction_years(pby)
        # drift: all-history training, 30/90-day horizons, models new to the fleet (logistic and rule only)
        drift = predict.drift_eval(feats_all, [y for y in YEARS if y >= PREDICT_FIRST_YEAR])
        drift.insert(1, "label", drift.study_year.map(timeline.label))
        drift.to_csv(TABLES / "prediction_drift.csv", index=False)
        M["prediction"]["drift"] = drift_summary(drift)
        del feats_all

    # ----------------------------------------------------- failure forecast (Meeker ch. 15)
    fd = forecast.load_drives(PROC / "drives.parquet")
    start, tc, h_end = BACKTEST
    phi_bt = forecast.dispersion(PROC / "daily_counts.parquet", start, tc)
    life_bt = forecast.fit_life_models(forecast.as_of(fd, forecast.day(tc)))
    # ex-ante is scored on the drives in service at the freeze; exposure-conditional on every drive after it
    actual_all = forecast.actual_failures(fd, tc, h_end)
    actual = oos.frozen_fleet_failures(fd, forecast.day(tc), forecast.day(h_end))
    bt, bt_tot = {}, {}
    for name, cond in (("ex_ante", False), ("conditional", True)):
        tab, tot = forecast.forecast(fd, tc, h_end, cond, models=life_bt, phi=phi_bt)
        tab["actual"] = tab.model.map(actual_all if cond else actual).fillna(0).astype(int)
        tab["inside_pi"] = tab.actual.between(tab.pi_lo, tab.pi_hi)
        tab["inside_pi_disp"] = tab.actual.between(tab.pi_disp_lo, tab.pi_disp_hi)
        tab.to_csv(TABLES / f"forecast_backtest_{name}.csv", index=False)
        bt[name], bt_tot[name] = tab, tot
    phi_fw = forecast.dispersion(PROC / "daily_counts.parquet", start, FORWARD[0])
    life_fw = forecast.fit_life_models(forecast.as_of(fd, forecast.day(FORWARD[0])))  # reused below
    fw, fw_tot = forecast.forecast(fd, *FORWARD, False, phi=phi_fw, models=life_fw)
    fd_ex = fd.copy()
    in_camp = fd_ex.event.to_numpy() & in_clusters(fd_ex.last_day.to_numpy())
    fd_ex.loc[in_camp, "event"] = False
    fw_ex, fw_ex_tot = forecast.forecast(fd_ex, *FORWARD, False, phi=phi_fw)
    fw = fw.merge(fw_ex[["model", "expected", "pi_disp_lo", "pi_disp_hi"]].rename(columns=lambda c: c if c == "model" else c + "_ex_clusters"),
                  on="model", how="left")
    fw["failures_last_year"] = fw.model.map(ly.groupby("model").failures.sum()).fillna(0).astype(int)
    fw.to_csv(TABLES / "forecast_next_year.csv", index=False)
    april_excess = M["special_causes"]["last_year_cluster_excess"]
    M["forecast"] = {
        "backtest": {"fit": [start, tc], "horizon": [tc, h_end], "actual": int(actual.sum()),
                     "actual_incl_drives_added": int(actual_all.sum()),
                     "actual_ex_cluster_excess": float(actual.sum() - april_excess), "dispersion": phi_bt,
                     "weibull_models": int((bt["ex_ante"].life_model == "weibull").sum()),
                     **{name: {**bt_tot[name], "models": int(len(bt[name])),
                               "coverage_pi": float(bt[name].inside_pi.mean()),
                               "coverage_pi_disp": float(bt[name].inside_pi_disp.mean())} for name in bt}},
        "next_year": {"horizon": list(FORWARD), **fw_tot, "dispersion": phi_fw,
                      "ex_clusters": fw_ex_tot, "last_year_failures": M["last_year"]["failures"],
                      "weibull_models": int((fw.life_model == "weibull").sum()),
                      "top": fw.head(6)[["model", "life_model", "beta", "drives", "expected", "pi_disp_lo",
                                         "pi_disp_hi", "failures_last_year"]].round(2).to_dict("records")},
    }
    fig_forecast(bt["ex_ante"], bt_tot, M["forecast"]["backtest"], fw)

    # rolling origins: a forecast frozen the day before every Apr 1 and Oct 1, scored 6 and 12 months on
    roll = [f"{y}-{md}" for y in range(ROLL_FIRST, d1.year + 1) for md in ("04-01", "10-01")
            if pd.Timestamp(f"{y}-{md}") <= pd.Timestamp(d1)]
    rbt, rtabs = forecast.rolling_backtest(fd, PROC / "daily_counts.parquet", roll, ROLL_HORIZONS, str(d1))
    rbt.to_csv(TABLES / "forecast_rolling_backtest.csv", index=False)
    pd.concat([t.assign(origin=o, horizon_months=h) for (o, h), t in rtabs.items()], ignore_index=True).to_csv(
        TABLES / "forecast_rolling_by_model.csv", index=False)
    M["forecast"]["rolling"] = {"origins": roll, "horizons": list(ROLL_HORIZONS),
                                "summary": forecast.summarize_backtest(rbt),
                                "rows": rbt[["origin", "horizon_months", "expected", "pi_disp_lo", "pi_disp_hi",
                                             "actual", "inside_pi_disp"]].round(2).to_dict("records")}
    # intervals widened by the errors of the forecasts scored before each freeze, and the forward forecast's
    M["forecast"]["calibrated"] = calibration_section(rbt, fw_tot, d1)

    # ------------------------------ SMART alarm limits (empirical, per model) and the P-F interval
    con = alarms.connect()
    alarms.build(con, PROC / "drive_days.parquet", PROC / "drives.parquet")
    lim = alarms.limits_table(con)
    lim.to_csv(TABLES / "smart_alarm_limits.csv", index=False)
    sc = pd.concat([alarms.score(con, lvl, src) for lvl in ("yellow", "red") for src in ("model", "fleet")])
    sc.to_csv(TABLES / "smart_alarm_scores.csv", index=False)
    pf_curve, pf = alarms.onset_survival(con)
    pf_curve.to_csv(TABLES / "pf_interval_curve.csv", index=False)
    silent = alarms.silent_failures(con)
    silent.to_csv(TABLES / "silent_failures.csv", index=False)
    # out of sample: each year's limits from the years before it, scored on that year
    sby = alarms.score_by_year(con, YEARS)
    sby.insert(1, "label", sby.study_year.map(timeline.label))
    sby.to_csv(TABLES / "smart_alarm_scores_by_year.csv", index=False)
    M["alarms"] = {"horizon_days": alarms.HORIZON, "percentiles": list(alarms.PCTS),
                   "models_with_limits": int(len(lim)), "p90_zero_models": int((lim.p90 == 0).sum()),
                   "fleet_limits": [float(x) for x in con.execute("SELECT p90, p98 FROM fleet_limits").fetchone()],
                   "scores": sc.drop(columns="grp").round(5).to_dict("records"), "pf": pf,
                   "silent": silent.set_index("manufacturer")[["failures", "silent", "silent_share"]].to_dict("index"),
                   "lead_cap_days": alarms.LEAD_CAP,
                   "by_year": sby.round(5).to_dict("records"),
                   "by_year_summary": {lvl: {k: float(g[k].median()) for k in ("flag_rate", "precision_30d", "lift",
                                                                              "recall_30d", "median_lead_days")}
                                       for lvl, g in sby.groupby("level")}}

    # --------------------------------------------- what caused each failure cluster? temperature?
    # Each detected cluster with enough failures, against the other failures of its own study year;
    # by datacenter only for clusters in years when the column is reported (from DC_START).
    fps, dcs = [], []
    for r in CLUSTERS.itertuples(index=False):
        y0, y1 = (str(x) for x in timeline.year_span(r.study_year))
        n_in = int(cl.loc[cl.start == r.start, "failures"].iloc[0])
        if n_in >= CLUSTER_MIN_FAILURES:
            fp1 = causes.fingerprint(con, r.start, r.end, compare_from=y0, compare_to=y1)
            if len(fp1):
                fps.append(fp1.assign(cluster=r.start, study_year=r.study_year))
        if y0 >= DC_START:
            dc1 = causes.window_by_datacenter(PROC / "drive_days.parquet", r.start, r.end, since=y0, until=y1)
            dcs.append(dc1.assign(cluster=r.start, study_year=r.study_year))
    fp = pd.concat(fps, ignore_index=True) if fps else pd.DataFrame(
        columns=["cluster", "study_year", "measure", "odds_ratio", "or_lo", "or_hi", "p_value"])
    fp.to_csv(TABLES / "cluster_fingerprint.csv", index=False)
    es, es_info = causes.migration_event_study(PROC / "drive_days.parquet", PROC / "drives.parquet", end=str(d1))
    es.to_csv(TABLES / "migration_event_study.csv", index=False)
    by_dc = pd.concat(dcs, ignore_index=True) if dcs else pd.DataFrame(
        columns=["cluster", "datacenter", "f_in", "rate_ratio", "rr_lo", "rr_hi"])
    by_dc.to_csv(TABLES / "cluster_by_datacenter.csv", index=False)
    M["cluster_tests"] = {"min_failures": CLUSTER_MIN_FAILURES, "fingerprint": fp.round(4).to_dict("records"),
                          "migration": es.round(4).to_dict("records"), "migration_from": DC_START, **es_info,
                          "by_datacenter": by_dc[["cluster", "datacenter", "f_in", "rate_ratio", "rr_lo",
                                                  "rr_hi"]].round(3).to_dict("records")}
    tb, ea = causes.arrhenius(PROC / "drives.parquet")
    tb.to_csv(TABLES / "temperature_adjusted.csv", index=False)
    M["temperature_arrhenius"] = {**ea, "datacenter_from": DC_START}
    fig_pf_alarms(pf_curve, pf, sc, silent)
    fig_april_tests(fp, by_dc, es)
    fig_temperature(tb, ea)
    con.close()

    # ------------------- the HDD reference's rule-based monitoring policy, on the same 20 models as the limits
    pcon = alarms.connect()
    alarms.build_policy(pcon, PROC / "drive_days.parquet", PROC / "drives.parquet")
    # how well the policy works, for which drives, and when acting on it pays (whole fleet, before the cut below)
    M["cm_efficacy"] = cm_section(pcon, drives)
    # are drives retired because they look sick? (needs every drive's policy rows, before the cut below)
    M["retirement"] = retirement_section(pcon)
    pcon.execute("CREATE OR REPLACE TEMP TABLE pol AS SELECT * FROM pol WHERE model IN ("
                 + ",".join(f"'{m}'" for m in lim.model) + ")")
    pcon.execute("CREATE OR REPLACE TEMP TABLE pspan AS SELECT min(day) AS d0, max(day) AS d1 FROM pol")
    pol = alarms.score_policy(pcon)
    pcon.close()
    pol.to_csv(TABLES / "smart_policy_scores.csv", index=False)
    M["alarm_policy"] = {"growth_days": alarms.GROWTH_DAYS, "models": int(len(lim)),
                         "scores": pol.drop(columns="description").round(5).to_dict("records")}
    fig_policy(pol, sc)

    # ------------------------------------------- do batches fail together? (install cohort, serial prefix)
    coh_rows, timing = [], {}
    proxies = {"install cohort": cohorts.install_cohorts(age_ok), "serial prefix": cohorts.serial_cohorts(age_ok)}
    ex_april = age_ok.assign(event=age_ok.event.to_numpy() & ~in_clusters(age_ok.last_date))
    coh_summary = {}
    for name, coh in proxies.items():
        h = cohorts.heterogeneity(age_ok, coh).assign(proxy=name)
        h2 = cohorts.heterogeneity(ex_april, coh)
        coh_rows.append(h)
        timing[name] = cohorts.timing(age_ok, coh, n_perm=5000)
        pooled = lambda d: float((d.tau2 * d.failures).sum() / d.failures.sum())  # noqa: E731
        coh_summary[name] = {"models": int(len(h)), "significant": int((h.p_value < 0.05).sum()),
                             "tau2_pooled": pooled(h), "tau2_pooled_ex_clusters": pooled(h2),
                             "significant_ex_clusters": int((h2.p_value < 0.05).sum()), "timing": timing[name]}
    coh_tab = pd.concat(coh_rows, ignore_index=True)
    coh_tab.to_csv(TABLES / "batch_heterogeneity.csv", index=False)
    pd.DataFrame([{"proxy": k, **v} for k, v in timing.items()]).to_csv(TABLES / "batch_timing.csv", index=False)
    M["batches"] = {"min_cohort_drives": cohorts.MIN_COHORT, **coh_summary}
    fig_batches(coh_tab, timing)

    # ------------------------------------------- redundancy: annual data-loss probability per group
    tau2 = coh_summary["install cohort"]["tau2_pooled"]
    big = by_model[by_model.drives >= 5000].sort_values("afr_pct", ascending=False).iloc[0]
    rates = {"fleet": M["fleet"]["afr_pct"] / 100, "worst large model": float(big.afr_pct) / 100}
    # cluster stress: the pooled rate ratio of the detected clusters for as many weeks a year as they lasted
    # on average. Clusters are selected for being high, so the ratio is an upper-side stress value.
    cls = M["special_causes"]["clusters"]
    camp_rr = float(cls["pooled"].get("rate_ratio", 1.0))
    cl_weeks = float(cls["weeks_per_year"])
    red = redundancy.sweep(rates, tau2, rebuild_days=REBUILD_DAYS, cluster_rr=camp_rr, cluster_weeks=cl_weeks)
    red.to_csv(TABLES / "redundancy_loss_probability.csv", index=False)
    ure = []
    for lay, (k, m_par) in redundancy.LAYOUTS.items():
        for W in (1, 7, 14):
            reach = redundancy.reach_rate(k + m_par, m_par, m_par, rates["fleet"], W)
            pu = redundancy.ure_probability(k * URE_DRIVE_TB)
            ure.append({"layout": lay, "rebuild_days": W, "reach_all_parity_per_group_year": reach,
                        "p_ure_during_critical_rebuild": pu, "stripe_loss_events_per_group_year": reach * pu,
                        "group_loss_per_group_year": redundancy.p_loss(k + m_par, m_par, rates["fleet"], W)})
    ure = pd.DataFrame(ure)
    ure.to_csv(TABLES / "redundancy_ure.csv", index=False)
    M["redundancy"] = {"tau2": tau2, "rates": rates, "worst_large_model": big.model, "cluster_rr": camp_rr,
                       "cluster_weeks": cl_weeks, "ure_per_bit": 1e-15, "drive_tb": URE_DRIVE_TB,
                       "groups_in_fleet_17_3": int(M["fleet"]["drives"] // 20),
                       "table": red[red.rebuild_days.isin([1, 3, 7, 14])].to_dict("records"),
                       "ure": ure.to_dict("records")}
    fig_redundancy(red, cl_weeks)

    # ------------------------------------------- datasheet AFR vs field AFR
    ds = by_model[by_model.drive_days >= DATASHEET_MIN_DRIVE_DAYS].copy()
    ds["family"] = ds.model.map(lambda m: specs.DATASHEET.get(m, (None,))[0])
    ds["datasheet_mtbf_h"] = ds.model.map(lambda m: specs.DATASHEET[m][1] if m in specs.DATASHEET else np.nan)
    ds["datasheet_afr_pct"] = ds.model.map(specs.datasheet_afr)
    ds["afr_stated_by_vendor"] = ds.model.map(lambda m: specs.DATASHEET[m][2] is not None if m in specs.DATASHEET else False)
    ds["source"] = ds.model.map(lambda m: specs.SOURCES[specs.DATASHEET[m][3]] if m in specs.DATASHEET else "")
    ds = ds.dropna(subset=["datasheet_afr_pct"])
    ds["field_to_datasheet"] = ds.afr_pct / ds.datasheet_afr_pct
    ds["ratio_lo"], ds["ratio_hi"] = ds.afr_lo / ds.datasheet_afr_pct, ds.afr_hi / ds.datasheet_afr_pct
    ds = ds.sort_values("field_to_datasheet").reset_index(drop=True)
    ds[["model", "manufacturer", "family", "drives", "drive_days", "failures", "median_age_y", "afr_pct",
        "afr_lo", "afr_hi", "datasheet_mtbf_h", "datasheet_afr_pct", "afr_stated_by_vendor",
        "field_to_datasheet", "ratio_lo", "ratio_hi", "source"]].to_csv(TABLES / "datasheet_vs_field.csv", index=False)
    pooled_f, pooled_dy = ds.failures.sum(), ds.drive_days.sum() / 365.25
    pooled_spec = float((ds.datasheet_afr_pct * ds.drive_days).sum() / ds.drive_days.sum())
    M["datasheet_vs_field"] = {
        "models": int(len(ds)), "min_drive_days": DATASHEET_MIN_DRIVE_DAYS,
        "excluded_no_datasheet": [m for m in by_model[by_model.drive_days >= DATASHEET_MIN_DRIVE_DAYS].model
                                  if m not in specs.DATASHEET],
        "above_spec": int((ds.afr_lo > ds.datasheet_afr_pct).sum()),
        "within_spec": int(((ds.afr_lo <= ds.datasheet_afr_pct) & (ds.afr_hi >= ds.datasheet_afr_pct)).sum()),
        "below_spec": int((ds.afr_hi < ds.datasheet_afr_pct).sum()),
        "pooled_field_afr_pct": float(100 * pooled_f / pooled_dy), "pooled_datasheet_afr_pct": pooled_spec,
        "pooled_ratio": float(100 * pooled_f / pooled_dy / pooled_spec),
        "median_ratio": float(ds.field_to_datasheet.median()),
        "models_table": ds[["model", "afr_pct", "datasheet_afr_pct", "field_to_datasheet", "median_age_y"]].round(3).to_dict("records")}
    fig_datasheet(ds)

    # ------------------------------------------- warranty: coverage, next year, claims, retirement, workload
    cov_rows, cov_fleet = [], {}
    for lag in warranty.LAGS_Y:
        c = warranty.coverage(fd, lag)
        cov_rows.append(c)
        cov_fleet[f"{lag:g}"] = warranty.coverage_fleet(c)
    pd.concat(cov_rows).to_csv(TABLES / "warranty_coverage.csv", index=False)
    cap = fd.groupby("model").capacity_tb.median()
    ny_rows, ny = [], {}
    for lag in warranty.LAGS_Y:
        t, sm_ = warranty.next_year(fd, *FORWARD, lag_y=lag, phi=phi_fw["phi_fleet"], models=life_fw)
        t["capacity_tb"] = t.model.map(cap)
        sm_["tb_out_or_unknown"] = float(((t.expected_out + t.expected_unknown) * t.capacity_tb).sum())
        sm_["usd_out_or_unknown"] = sm_["tb_out_or_unknown"] * specs.PRICE_PER_TB_USD
        ny_rows.append(t.assign(lag_y=lag))
        ny[f"{lag:g}"] = sm_
    # Drive Stats is a snapshot of drives in service: drives also leave without failing (retirements,
    # migrations). Thin next year's exposure by each model's retirement rate this year.
    ly_day = forecast.day(LAST_YEAR[0])
    ret_rate = warranty.retirement_rates(fd, int(fd.last_day.max()), since_day=ly_day)
    t, sm_ = warranty.next_year(fd, *FORWARD, lag_y=0.0, phi=phi_fw["phi_fleet"], retire_rate=ret_rate, models=life_fw)
    t["capacity_tb"] = t.model.map(cap)
    ny_rows.append(t.assign(lag_y=0.0, scenario="retirements at this year's rate"))
    ny["0_retire"] = sm_
    ny_tab = pd.concat(ny_rows)
    ny_tab["scenario"] = ny_tab.scenario.fillna("fleet frozen at the freeze date")
    ny_tab.to_csv(TABLES / "warranty_next_year.csv", index=False)
    base_ny = ny_tab[(ny_tab.lag_y == 0) & ny_tab.scenario.str.startswith("fleet")]
    ret_ex = fd[fd.last_day >= ly_day].assign(retired=lambda x: (~x.event) & (x.last_day < fd.last_day.max() - 7))

    # claims per drive over the warranty: observed age-year hazard (primary), renewal function (cross-check)
    life_all = life_fw  # the history to the last day: the same fit
    cl_rows = []
    for m in by_model[by_model.drive_days >= DATASHEET_MIN_DRIVE_DAYS].model:
        w = specs.warranty_terms(m)[0]
        g = age_ok[age_ok.model == m]
        if len(g) == 0:
            continue
        r = {"model": m, "manufacturer": g.manufacturer.iloc[0], "warranty_y": w,
             "age_min_y": g.entry_age_d.min() / 365.25, "age_max_y": g.exit_age_d.max() / 365.25,
             **warranty.claims_observed(g, w), "datasheet_claims": warranty.datasheet_claims(m, w)}
        lm_ = life_all.get(m)
        if lm_ is not None:
            cdf = gl_fits[m].cdf if m in gl_fits and gl.set_index("model").loc[m, "verdict"].startswith("two") else None
            pm = warranty.claims_per_drive(lm_, w, cdf=cdf)
            r.update(renewal_m_w=pm["m_w"], renewal_lo=pm["m_w_lo"], renewal_hi=pm["m_w_hi"], renewal_source=pm["source"],
                     renewal_extrapolates=bool(r["age_min_y"] > 0.25 or r["age_max_y"] < w))
        cl_rows.append(r)
    cl = pd.DataFrame(cl_rows)
    cl["field_to_datasheet"] = cl.h_w / cl.datasheet_claims
    cl = cl.sort_values("h_w").reset_index(drop=True)
    cl.to_csv(TABLES / "warranty_claims_per_drive.csv", index=False)
    fleet_cl = warranty.claims_observed(age_ok[age_ok.model.map(lambda m: specs.warranty_terms(m)[0]) == 5.0], 5.0)
    spec_claims = float(-np.log1p(-specs.afr_from_mtbf(2.5e6) / 100) * 5)
    res_lo, res_hi = warranty.reserve_interval(fleet_cl["h_w_lo"], fleet_cl["h_w"], fleet_cl["h_w_hi"],
                                               WARRANTY_RESERVE_UNITS, phi=phi_fw["phi_model"])
    hz = warranty.hazard_by_age_year(age_ok)
    hz.to_csv(TABLES / "warranty_afr_by_age_year.csv", index=False)

    # does the warranty credit move the cost-optimal retirement age? (wear-out models)
    cr_rows = []
    for _, r in wear.iterrows():
        fit = fits[r.model][0]
        w = specs.warranty_terms(r.model)[0]
        for cr in (3, BASE_COST_RATIO):
            o = warranty.optimal_with_credit(fit.beta, fit.eta, cr, WARRANTY_CREDIT, w)
            a, b = o["no_credit"], o["credit"]
            cr_rows.append({"model": r.model, "beta": fit.beta, "cost_ratio": cr, "credit": WARRANTY_CREDIT,
                            "t_star_no_credit_y": a["t_star_y"], "t_star_credit_y": b["t_star_y"],
                            "cost_rate_no_credit": a["cost_rate"], "cost_rate_credit": b["cost_rate"],
                            "cost_saving_pct": 100 * (1 - b["cost_rate"] / a["cost_rate"])})
    crt = pd.DataFrame(cr_rows)
    crt.to_csv(TABLES / "warranty_retirement_credit.csv", index=False)

    # two-dimensional warranty: workload vs the TB/yr rating, and whether workload predicts failure
    wcon = duckdb.connect()
    wcon.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS};")
    wl = warranty.workload_per_drive(wcon, PROC / "drive_days.parquet", PROC / "drives.parquet")
    lmk = warranty.workload_landmark(wcon, PROC / "drive_days.parquet", PROC / "drives.parquet",
                                     origins=ORIGINS or None)
    wcon.close()
    wm = warranty.workload_models(wl)
    wm.to_csv(TABLES / "workload_by_model.csv", index=False)
    usable = wm[wm.usable & (wm.drives >= WORKLOAD_MIN_DRIVES)].model.tolist()
    wf = warranty.workload_failure(lmk, usable)
    wf.to_csv(TABLES / "workload_failure.csv", index=False)
    wtr = warranty.workload_trend(lmk, usable)
    dm = warranty.over_rating_crude(lmk, "ST8000DM002")
    big = wm[wm.drives >= WORKLOAD_MIN_DRIVES]
    M["warranty"] = {
        "terms": {"enterprise_years": specs.ENTERPRISE_WARRANTY[0], "enterprise_workload_tb_yr": specs.ENTERPRISE_WARRANTY[1],
                  "overrides": {k: v[:2] for k, v in specs.WARRANTY_OVERRIDES.items()},
                  "clock": "ship date; power-on age + lag", "lags_y": list(warranty.LAGS_Y),
                  "no_trouble_found_fee_usd": specs.NO_TROUBLE_FOUND_FEE_USD, "price_per_tb_usd": specs.PRICE_PER_TB_USD},
        "coverage": cov_fleet,
        "next_year": ny,
        "retirements": {"since": LAST_YEAR[0], "drives_retired": int(ret_ex.retired.sum()), "failures": int(ret_ex.event.sum()),
                        "share_of_exits": float(ret_ex.retired.sum() / (ret_ex.retired.sum() + ret_ex.event.sum())),
                        "top_models": ret_ex.groupby("model").retired.agg(["sum", "size"]).assign(
                            share=lambda x: x["sum"] / x["size"]).sort_values("sum", ascending=False).head(4)
                            .round(3).reset_index().rename(columns={"sum": "retired", "size": "drives"}).to_dict("records")},
        "next_year_out_by_model": base_ny.assign(out_or_unknown=base_ny.expected_out + base_ny.expected_unknown)
            .sort_values("out_or_unknown", ascending=False).head(8)[["model", "out_or_unknown", "already_expired", "drives"]]
            .round(1).to_dict("records"),
        "claims": {"fleet_h5": fleet_cl, "datasheet_h5": spec_claims, "fleet_to_datasheet": fleet_cl["h_w"] / spec_claims,
                   "models": int(len(cl)), "complete_models": int(cl.complete.sum()),
                   "above_datasheet": int((cl.h_w_lo > cl.datasheet_claims).sum()),
                   "median_ratio": float(cl.field_to_datasheet.median()),
                   "reserve_units": WARRANTY_RESERVE_UNITS, "reserve_pi": [res_lo, res_hi],
                   "reserve_datasheet": WARRANTY_RESERVE_UNITS * spec_claims},
        "retirement_credit": {"credit": WARRANTY_CREDIT,
                              "max_shift_y_cr10": float((crt[crt.cost_ratio == BASE_COST_RATIO].t_star_credit_y
                                                         - crt[crt.cost_ratio == BASE_COST_RATIO].t_star_no_credit_y).abs().max()),
                              "saving_pct_range_cr10": [float(crt[crt.cost_ratio == BASE_COST_RATIO].cost_saving_pct.min()),
                                                        float(crt[crt.cost_ratio == BASE_COST_RATIO].cost_saving_pct.max())],
                              "recovered_share_of_failure_cost": WARRANTY_CREDIT / BASE_COST_RATIO},
        "workload": {"models_with_counters": int((big.coverage >= warranty.MIN_COUNTER_COVERAGE).sum()),
                     "usable_models": usable,
                     "unvalidated_units": big[(big.coverage >= warranty.MIN_COUNTER_COVERAGE) & ~big.units_plausible].model.tolist(),
                     "enterprise_share_over_rating": float(
                         (wl[wl.model.isin([m for m in usable if m not in specs.WARRANTY_OVERRIDES])].tb_yr > 550).mean()),
                     "enterprise_max_p99": float(big[big.model.isin(usable) & ~big.model.isin(list(specs.WARRANTY_OVERRIDES))].p99_tb_yr.max()),
                     "trend": wtr, "desktop": dm,
                     "origins": [str(o) for o in sorted(lmk.origin.unique())],
                     # the last origin alone is the one-year study's design: comparable with its trend
                     "trend_last_origin": warranty.workload_trend(lmk[lmk.origin == lmk.origin.max()], usable)},
    }
    fig_warranty(hz[hz.age_y < WARRANTY_FIG_MAX_AGE], ny, cl, spec_claims)
    fig_workload(wm[wm.model.isin(usable)], wf, wtr)

    # ------------------------------- combined policy: age replacement + condition monitoring, simulated together
    # over many years an alarm and a failure are linked only within a fixed follow-up (see monitoring_params)
    mon = policy_sim.monitoring_params(PROC / "drive_days.parquet", PROC / "drives.parquet",
                                       follow_up_d=CM_FOLLOW_UP_D if len(YEARS) > 1 else None,
                                       growth=False)   # the rule in use: the designed experiment dropped the growth signal
    slots = policy_sim.build_slots(fd, FORWARD[0])
    curves = policy_sim.curves_from_life_models(life_fw)
    new_curve = policy_sim.cumhaz_piecewise(hz[hz.age_y < WARRANTY_FIG_MAX_AGE].afr.to_numpy() / 100)
    ps_rows, ts_rows = [], []
    # measured: the share of "false" alarms that would still have failed within the horizon (cm_efficacy)
    fa_scales = (1.0, M["cm_efficacy"]["false_alarm_scale"]["scale"])
    for fa_scale in fa_scales:
        mon_s = policy_sim.MonitoringParams(**{**mon.__dict__, "false_alarm_rate": mon.false_alarm_rate * fa_scale})
        for cr in POLICY_COST_RATIOS:
            ts_plain, ts_mon = policy_sim.t_star_table(life_fw, cr), policy_sim.t_star_table(life_fw, cr, mon.catch)
            if fa_scale == 1.0:
                for m_ in sorted(set(ts_plain) | set(ts_mon)):
                    ts_rows.append({"cost_ratio": cr, "model": m_, "t_star_y": ts_plain.get(m_, np.inf),
                                    "t_star_with_monitoring_y": ts_mon.get(m_, np.inf)})
            for pol_name in policy_sim.POLICIES:
                ts = ts_mon if pol_name.startswith("later") else ts_plain
                for seed in range(POLICY_SEEDS):
                    ev = policy_sim.simulate(slots, curves, new_curve, ts, mon_s, pol_name, POLICY_HORIZON_Y, seed=seed)
                    t_ = policy_sim.summarize(ev, len(slots), pol_name, POLICY_HORIZON_Y)
                    ps_rows.append(t_.assign(cost_ratio=cr, false_alarm_scale=fa_scale, seed=seed,
                                             cost=policy_sim.cost(t_, cr)))
    psim = pd.concat(ps_rows, ignore_index=True)
    psim.to_csv(TABLES / "policy_sim_by_year.csv", index=False)
    pd.DataFrame(ts_rows).to_csv(TABLES / "policy_sim_replacement_ages.csv", index=False)
    cnt = ["unplanned_failures", "alarm_swaps_true", "alarm_swaps_false", "age_swaps", "planned_swaps",
           "removals_backblaze", "cost"]
    tot = psim.groupby(["false_alarm_scale", "cost_ratio", "policy", "seed"])[cnt].sum().reset_index()
    psum = tot.groupby(["false_alarm_scale", "cost_ratio", "policy"])[cnt].mean()
    psum["cost_sd"] = tot.groupby(["false_alarm_scale", "cost_ratio", "policy"]).cost.std()
    psum = psum.reset_index()
    rtf = psum[psum.policy == "run to failure"].set_index(["false_alarm_scale", "cost_ratio"])
    psum["cost_vs_rtf"] = psum.cost / psum.set_index(["false_alarm_scale", "cost_ratio"]).index.map(rtf.cost).to_numpy()
    psum["unplanned_vs_rtf"] = psum.unplanned_failures / psum.set_index(
        ["false_alarm_scale", "cost_ratio"]).index.map(rtf.unplanned_failures).to_numpy()
    psum.to_csv(TABLES / "policy_sim_summary.csv", index=False)
    best = (psum.sort_values("cost").groupby(["false_alarm_scale", "cost_ratio"]).first().reset_index())
    base = psum[(psum.false_alarm_scale == 1.0) & (psum.cost_ratio == BASE_COST_RATIO)].set_index("policy")
    yr = psim[(psim.false_alarm_scale == 1.0) & (psim.cost_ratio == BASE_COST_RATIO)].groupby(["policy", "year"])[cnt].mean()
    M["policy_sim"] = {
        "horizon_y": POLICY_HORIZON_Y, "slots": int(len(slots)), "seeds": POLICY_SEEDS,
        "monitoring": {"catch": mon.catch, "lead_median_d": float(np.median(mon.lead_days)),
                       "lead_p10_p90_d": [float(np.percentile(mon.lead_days, 10)), float(np.percentile(mon.lead_days, 90))],
                       "false_alarm_rate_per_drive_year": mon.false_alarm_rate, "prevalent_alarms": mon.prevalent_alarms},
        "base_cost_ratio": BASE_COST_RATIO,
        "base": base[cnt + ["cost_sd", "cost_vs_rtf", "unplanned_vs_rtf"]].round(4).to_dict("index"),
        "year1_run_to_failure": float(yr.loc[("run to failure", 0), "unplanned_failures"]),
        "best_by_cost_ratio": best[["false_alarm_scale", "cost_ratio", "policy", "cost_vs_rtf"]].round(4).to_dict("records"),
        "replacement_ages_base": {r["model"]: [r["t_star_y"], r["t_star_with_monitoring_y"]]
                                  for r in ts_rows if r["cost_ratio"] == BASE_COST_RATIO},
    }
    fig_policy_sim(psim, psum)

    # ------------------- shrunk, age-standardized model rates and the monthly early-warning screen
    M["shrinkage"], M["early_warning"] = shrinkage_section(drives, M["fleet"]["afr_pct"])

    # ------------------- importance measures: which lever and which drive matter most for data loss
    M["importance"] = importance_section(M)
    M["fmea"] = fmea_section(M)

    # ------------------- latent sector errors from SMART 197, in place of the datasheet's unreadable-sector limit
    M["lse"] = lse_section(M, drives)

    # ------------------- spares provisioning: stock for a resupply lead time, from the forecast and its dispersion
    M["spares"] = spares_section(M, drives, rtabs)
    fig_rolling(pd.read_csv(TABLES / "forecast_rolling_backtest.csv"), pd.read_csv(TABLES / "spares_rolling_backtest.csv"),
                pd.read_csv(TABLES / "shrinkage_year_ahead.csv"))

    # ------------------- reliability demonstration: a sequential test replayed on each model
    M["demonstration"] = demo_section(M)

    # ------------------- fault tree for data loss, quantified from the measured rates
    M["fault_tree"] = fta_section(M)
    M["fmea"]["measured"] = fmea_measured(M)

    # ------------------- burn-in economics from the early-life hazard; failure against retirement
    M["burn_in"] = burnin_section(M, drives)
    M["competing_risks"] = comprisk_section(M)

    # one-row / small summaries for the published dashboard (every figure there traces to a table)
    tr = M["spc"]["trend"]
    pd.DataFrame([{
        "drives": M["fleet"]["drives"], "drive_days": M["fleet"]["drive_days"], "failures": M["fleet"]["failures"],
        "models": M["fleet"]["models"], "afr_pct": M["fleet"]["afr_pct"], "afr_lo": M["fleet"]["afr_lo"],
        "afr_hi": M["fleet"]["afr_hi"], "wearout_models": len(wear),
        "trend_pct_per_30d": tr["pct_change_per_30d"], "trend_lo": tr["ci_lo"], "trend_hi": tr["ci_hi"],
        "trend_p": tr["p_value"], "daily_dispersion": tr["dispersion"], "sigma_z": M["spc"]["sigma_z"],
        "classic_signals": M["spc"]["rule1_days"], "laney_signals": M["spc"]["rule1_laney_days"],
    }]).to_csv(TABLES / "fleet_summary.csv", index=False)
    P = M["prediction"]
    pd.DataFrame([
        {"model": "Gradient boosting", "pr_auc": P["gbm"]["pr_auc"], "pr_auc_lo": P["bootstrap"]["gbm"]["pr_auc_lo"],
         "pr_auc_hi": P["bootstrap"]["gbm"]["pr_auc_hi"], "roc_auc": P["gbm"]["roc_auc"],
         "lift_vs_random": P["gbm"]["pr_auc"] / P["prevalence"]},
        {"model": "Logistic regression", "pr_auc": P["logistic"]["pr_auc"],
         "pr_auc_lo": P["bootstrap"]["logistic"]["pr_auc_lo"], "pr_auc_hi": P["bootstrap"]["logistic"]["pr_auc_hi"],
         "roc_auc": P["logistic"]["roc_auc"], "lift_vs_random": P["logistic"]["pr_auc"] / P["prevalence"]},
        {"model": "SMART rule of thumb", "pr_auc": P["rule"]["pr_auc"], "pr_auc_lo": None, "pr_auc_hi": None,
         "roc_auc": P["rule"]["roc_auc"], "lift_vs_random": P["rule"]["pr_auc"] / P["prevalence"]},
    ]).assign(prevalence=P["prevalence"], share_failures_caught=P["drive_level"]["share_caught"],
              healthy_flag_rate=P["drive_level"]["healthy_flag_rate"]
              ).to_csv(TABLES / "prediction_metrics.csv", index=False)

    METRICS.write_text(json.dumps(M, indent=2, default=_json))
    print(json.dumps({k: M[k] for k in ("fleet", "weibull_regimes", "spc")}, indent=2, default=_json))


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# =============================================================== figures
def _short(model: str) -> str:
    return model


def fig_afr_by_model(t: pd.DataFrame, fleet_afr: float) -> None:
    t = t.sort_values("afr_pct")
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(t) + 1.4))
    y = np.arange(len(t))
    for m, c in MFR_COLOR.items():
        s = t.manufacturer.to_numpy() == m
        ax.errorbar(t.afr_pct[s], y[s], xerr=[t.afr_pct[s] - t.afr_lo[s], t.afr_hi[s] - t.afr_pct[s]],
                    fmt="o", ms=5, color=c, ecolor=c, elinewidth=1.5, capsize=0, label=m)
    ax.axvline(fleet_afr, color=NEUTRAL, ls="--", lw=1)
    ax.text(fleet_afr, len(t) - 0.3, f" fleet {fleet_afr:.2f}%", color=TEXT_2, va="bottom", fontsize=9)
    ax.set_yticks(y, [f"{_short(m)}  ({c:.0f} TB)" for m, c in zip(t.model, t.capacity_tb)], fontsize=8)
    ax.set_xlabel("Annualized failure rate (%), 95% exact Poisson CI")
    ax.set_title(f"AFR by drive model, {PERIOD} (models with ≥{MIN_MODEL_DRIVE_DAYS:,} drive-days)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=4, fontsize=8)
    save(fig, "01_afr_by_model")


def fig_bathtub(bands: pd.DataFrame, bands_all: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    ok = bands_all[bands_all.drive_years >= 500]
    mid = (ok.band_lo + ok.band_hi) / 2
    ax = axes[0]
    ax.fill_between(mid, ok.afr_lo, ok.afr_hi, color=SERIES[0], alpha=0.15, lw=0)
    ax.plot(mid, ok.afr_pct, color=SERIES[0], marker="o", ms=4)
    ax.set_title("Fleet hazard by age (age-specific AFR)")
    ax.set_xlabel("Drive age (years of power-on time)")
    ax.set_ylabel("AFR (%)")
    ax = axes[1]
    for m, c in MFR_COLOR.items():
        s = bands[(bands.manufacturer == m) & (bands.drive_years >= 500)]
        if s.empty:
            continue
        x = (s.band_lo + s.band_hi) / 2
        ax.plot(x, s.afr_pct, color=c, marker="o", ms=3, label=m)
    ax.set_title("By manufacturer (bands with ≥500 drive-years)")
    ax.set_xlabel("Drive age (years of power-on time)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "02_bathtub_hazard_by_age")


def fig_km(d: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, c in MFR_COLOR.items():
        g = d[d.manufacturer == m]
        if g.event.sum() < 5:
            continue
        t, sf, _, t0 = ltrc_product_limit(g.entry_age_d / 365.25, g.exit_age_d / 365.25, g.event, 500)
        ax.step(np.r_[t0, t], np.r_[1.0, sf], where="post", color=c, label=m if t0 < 0.05 else f"{m} (from {t0:.1f} y)")
    ax.set_xlabel("Drive age (years)")
    ax.set_ylabel("Conditional survival S(t) / S(t₀)")
    ax.set_title("Kaplan–Meier survival, left-truncated & right-censored (risk set ≥ 500)")
    ax.legend(fontsize=8)
    save(fig, "03_kaplan_meier_by_manufacturer")


def fig_weibull_beta(wb: pd.DataFrame) -> None:
    t = wb[wb.identified].sort_values("beta")
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(t) + 1.4))
    y = np.arange(len(t))
    for m, c in MFR_COLOR.items():
        s = t.manufacturer.to_numpy() == m
        ax.errorbar(t.beta[s], y[s], xerr=[t.beta[s] - t.beta_lo[s], t.beta_hi[s] - t.beta[s]],
                    fmt="o", ms=5, color=c, elinewidth=1.5, label=m)
    ax.axvline(1, color=NEUTRAL, ls="--", lw=1)
    ax.text(1.03, len(t) - 0.6, "β = 1 (constant hazard)", color=TEXT_2, fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks(y, [f"{_short(m)} (n={f})" for m, f in zip(t.model, t.failures)], fontsize=8)
    plain_log_ticks(ax, [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xlabel("Weibull shape β (log scale), 95% profile-likelihood CI")
    ax.set_title("Where each model sits on the bathtub curve")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.09 * 12 / len(t) - 0.06))
    save(fig, "04_weibull_shape_by_model")


def fig_b10(wb: pd.DataFrame) -> None:
    t = wb[np.isfinite(wb.b10_hi) & (wb.b10_hi < 200)].sort_values("b10")
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(t) + 1.4))
    y = np.arange(len(t))
    x0, x1 = min(0.3, t.b10.min() / 1.5), 200
    lo = np.minimum(t.b10_lo.clip(lower=x0), t.b10).to_numpy()
    for m, c in MFR_COLOR.items():
        s = t.manufacturer.to_numpy() == m
        ax.errorbar(t.b10[s], y[s], xerr=[t.b10[s] - lo[s], t.b10_hi[s] - t.b10[s]],
                    fmt="o", ms=5, color=c, elinewidth=1.5, label=m)
        ax.scatter(t.age_max_y[s], y[s], marker="|", s=80, color=TEXT_2)
    cut = t.b10_lo.to_numpy() < x0
    if cut.any():  # interval runs off the left edge
        ax.scatter(np.full(cut.sum(), x0 * 1.02), y[cut], marker="<", s=30, color=TEXT_2, zorder=3,
                   label="interval continues off the axis")
    ax.set_xscale("log")
    ax.set_xlim(x0, x1)
    ax.set_yticks(y, [_short(m) for m in t.model], fontsize=8)
    plain_log_ticks(ax, [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xlabel("B10 life (years; 10% of drives failed), 95% CI.  | = oldest observed drive")
    ax.set_title("B10 life by model — extrapolation beyond the | mark is model-based")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09 * 12 / len(t) - 0.06))
    save(fig, "05_b10_life_by_model")


def _wy(F):
    """Weibull-paper ordinate: a Weibull distribution plots as a straight line."""
    return np.log(-np.log1p(-np.asarray(F, float)))


def _weibull_paper(ax, t: np.ndarray, yp: np.ndarray) -> None:
    """Log-age axis in days to years and a Weibull-scale axis labelled in % failed, fitted to the points."""
    ax.set_xscale("log")
    ax.set_xlim(t.min() / 1.4, t.max() * 1.4)
    lo_y, hi_y = yp.min(), yp.max()
    ax.set_ylim(lo_y - 0.15 * (hi_y - lo_y), hi_y + 0.08 * (hi_y - lo_y))
    x0, x1 = ax.get_xlim()
    xt = [(v, l) for v, l in ((1 / 365.25, "1 d"), (7 / 365.25, "1 wk"), (1 / 12, "1 mo"), (0.25, "3 mo"),
                              (1, "1 y"), (3, "3 y"), (10, "10 y")) if x0 <= v <= x1]
    ax.set_xticks([v for v, _ in xt], [l for _, l in xt])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    y0, y1 = ax.get_ylim()
    pt = [p for p in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 0.6) if y0 <= _wy(p) <= y1]
    ax.set_yticks([_wy(p) for p in pt], [f"{100 * p:g} %" for p in pt])


def fig_probability_plots(fits: dict, wb: pd.DataFrame) -> None:
    top = wb[wb.identified].sort_values("failures", ascending=False).head(6).model.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, model in zip(axes.flat, top):
        fit, g = fits[model]
        t, F, t0 = probability_plot_points(g.entry_age_d / 365.25, g.exit_age_d / 365.25, g.event,
                                           max(500, int(0.10 * len(g))))
        c = MFR_COLOR.get(g.manufacturer.iloc[0], NEUTRAL)
        yp = _wy(F)
        ax.scatter(t, yp, s=9, color=c, lw=0, label="Kaplan–Meier (left-truncated)", zorder=3)
        # geometric age grid: the curve is smooth on the log-age axis; it falls away at t0,
        # where the conditional probability is zero
        tt = np.geomspace(max(t0, t.min()) * (1 + 1e-4), t.max(), 400)
        Fc = 1 - fit.reliability(tt) / fit.reliability(t0)
        ok = Fc > 0
        ax.plot(tt[ok], _wy(Fc[ok]), color=TEXT, lw=1.5, label="Weibull fit (MLE)", zorder=2)
        _weibull_paper(ax, t, yp)
        ax.set_title(f"{_short(model)}   β = {fit.beta:.2f}   η = {fit.eta:.0f} y", fontsize=10)
        ax.set_xlabel("drive age (log)")
        if ax in axes[:, 0]:
            ax.set_ylabel("failed (Weibull scale)")
    for ax in axes.flat[len(top):]:
        ax.set_visible(False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Weibull probability plots: each model's fit against its own data",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2, fontsize=9, frameon=False)
    fig.text(0.99, 0.012, "Conditional on survival to t₀, the first age with ≥ 10 % of the model's drives at risk.\n"
             "Points above the line at young ages are early-life failures a single Weibull does not capture.",
             ha="right", va="bottom", fontsize=8, color=TEXT_2)
    save(fig, "06_weibull_probability_plots")


def fig_replacement(fit, model: str) -> None:
    T = np.linspace(0.3, 25, 300)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, cr in enumerate(COST_RATIOS):
        c = np.array([maintenance.cost_rate(fit, x, 1.0, cr) for x in T])
        rtf = cr / fit.mttf()
        ax.plot(T, c / rtf, color=SERIES[i], label=f"Cf/Cp = {cr}")
        o = maintenance.optimal_age_replacement(fit, cr)
        if np.isfinite(o["t_star_y"]):
            ax.scatter([o["t_star_y"]], [1 - o["savings_pct"] / 100], color=SERIES[i], s=40, zorder=3,
                       edgecolor=SURFACE, linewidth=1.5)
    ax.axhline(1, color=NEUTRAL, ls="--", lw=1)
    ax.text(24.8, 1.01, "run-to-failure", ha="right", va="bottom", color=TEXT_2, fontsize=8)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("Planned replacement age T (years)")
    ax.set_ylabel("Cost rate relative to run-to-failure")
    ax.set_title(f"Optimal age replacement — {_short(model)} (β = {fit.beta:.2f})")
    ax.legend(fontsize=8)
    save(fig, "07_age_replacement_cost_curve")


def fig_irr(irr: pd.DataFrame) -> None:
    t = irr[~irr.term.str.contains("datacenter") & ~irr.term.str.contains("period")].copy()
    adjusted = "study year" if irr.term.str.contains("period").any() else "datacenter"
    t["label"] = (t.term.str.replace(r"C\((\w+).*\)\[T\.(.+)\]", r"\1: \2", regex=True)
                   .str.replace("manufacturer", "mfr vs Toshiba").str.replace("cap_band", "capacity vs 14-16TB")
                   .str.replace("age_band", "age (y) vs [3,4)").str.replace("[6, 20)", "6+", regex=False))
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.4))
    y = np.arange(len(t))
    ax.errorbar(t.irr, y, xerr=[t.irr - t.irr_lo, t.irr_hi - t.irr], fmt="o", ms=5, color=SERIES[0], elinewidth=1.5)
    ax.axvline(1, color=NEUTRAL, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y, t.label, fontsize=8)
    plain_log_ticks(ax, [0.25, 0.5, 1, 2, 4])
    ax.set_xlabel(f"Incidence rate ratio (95% CI), adjusted for all other terms + {adjusted}")
    ax.set_title("Age-adjusted failure-rate drivers (quasi-Poisson GLM)")
    ax.grid(axis="y", visible=False)
    save(fig, "08_glm_rate_ratios")


def _year_steps(ax, d: pd.DataFrame, lo: str, hi: str, **kw) -> None:
    """Shade a band that steps by study year (one fill per year, so years do not join)."""
    for i, (_, g) in enumerate(d.groupby("study_year")):
        x = np.asarray([np.datetime64(v, "D") for v in g.date])
        ax.fill_between(x, g[lo], g[hi], step="mid", lw=0, **(kw | ({} if i == 0 else {"label": None})))


def _year_lines(ax, d: pd.DataFrame, col: str, **kw) -> None:
    for i, (_, g) in enumerate(d.groupby("study_year")):
        x = np.asarray([np.datetime64(v, "D") for v in g.date])
        ax.plot(x, g[col], **(kw | ({} if i == 0 else {"label": None})))


def fig_u_chart(u: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.asarray([np.datetime64(v, "D") for v in u.date])  # avoid pd.to_datetime (segfaults on py3.15)
    _year_steps(ax, u, "lcl_laney", "ucl_laney", color=SERIES[0], alpha=0.12,
                label="Laney u′ limits within each study year")
    _year_lines(ax, u, "ucl_p2", color=SERIES[1], lw=0.9, ls="--", label="upper limit from the previous year (Phase II)")
    _year_lines(ax, u, "center", color=NEUTRAL, lw=1, ls="--")
    ax.plot(x, u.u, color=SERIES[0], lw=0.5, alpha=0.8, label="failures / 10k drive-days")
    laney = u.rule1_laney.to_numpy()
    if laney.any():
        ax.scatter(x[laney], u.u[laney], s=14, color=SERIES[7], zorder=3, label="beyond the year's Laney limit")
    for y in sorted(set(u.study_year))[1:]:
        ax.axvline(np.datetime64(timeline.year_span(y)[0]), color=NEUTRAL, lw=0.5, alpha=0.5)
    ax.set_title("Daily fleet failures per 10,000 drive-days — Laney u′-chart by study year (Oct–Sep)")
    ax.set_ylabel("failures / 10k drive-days")
    ax.set_ylim(-0.04 * float(u.u.max()), None)  # room below 0 so zero-failure markers are not clipped
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    save(fig, "09_u_chart_daily_failures")


def fig_special_causes(wk: pd.DataFrame, wd: dict, hol: pd.DataFrame, cl: pd.DataFrame, hol_pooled: dict) -> None:
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1, 1, 1.1], hspace=0.5, wspace=0.55)
    ax = fig.add_subplot(gs[0, :])
    x = np.asarray([np.datetime64(v, "D") for v in wk.date])
    _year_steps(ax, wk, "lcl_laney", "ucl_laney", color=SERIES[0], alpha=0.12, label="Laney u′ limits within each year")
    _year_lines(ax, wk, "center", color=NEUTRAL, lw=1, ls="--")
    ax.plot(x, wk.u, color=SERIES[0], lw=1.0, label="failures / 10k drive-days")
    for i, r in enumerate(cl.itertuples(index=False)):
        ax.axvspan(np.datetime64(r.start), np.datetime64(r.end) + np.timedelta64(1, "D"), color=SERIES[7],
                   alpha=0.18, lw=0, label="detected failure cluster" if i == 0 else None)
    for i, r in enumerate(hol.itertuples(index=False)):
        ax.axvspan(np.datetime64(r.start), np.datetime64(r.end) + np.timedelta64(1, "D"), color=SERIES[2],
                   alpha=0.25, lw=0, label="Dec 19 – Jan 4" if i == 0 else None)
    ax.set_title("Weekly fleet failures — Laney u′-chart within each study year (weeks remove the weekday cycle)")
    ax.set_ylabel("u")
    ax.set_ylim(0, float(wk.u.max()) * 1.4)  # headroom: the legend sits above the highest week
    ax.legend(fontsize=8, ncol=4, loc="upper left")

    ax = fig.add_subplot(gs[1, 0])
    days = list(wd["rate_index"])
    v = np.array(list(wd["rate_index"].values()))
    ax.set_axisbelow(True)   # gridlines behind the bars
    ax.bar(days, v, color=SERIES[0], width=0.8)
    ax.axhline(1, color=NEUTRAL, ls="--", lw=1)
    for i, val in enumerate(v):
        ax.text(i, val / 2, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="white")   # clear of the 1.0 line
    ax.set_ylim(0, max(v) * 1.1)
    ax.set_title("Failure rate by day of week (1 = average)", fontsize=10)
    ax.grid(axis="x", visible=False)

    ax = fig.add_subplot(gs[1, 1])
    labels = [timeline.label(y) for y in hol.study_year] + ["pooled"]
    est = list(hol.rate_ratio) + [hol_pooled["rate_ratio"]]
    lo = list(hol.rr_lo) + [hol_pooled["rr_lo"]]
    hi = list(hol.rr_hi) + [hol_pooled["rr_hi"]]
    _forest(ax, labels, est, lo, hi, SERIES[2], xlabel="rate ratio vs rest of the year (95% CI)",
            ticks=[t for t in (0.1, 0.25, 0.5, 1, 2) if min(lo) / 1.05 <= t <= max(max(hi), 1) * 1.05])
    ax.set_title("Dec 19 – Jan 4, every year", fontsize=10)

    ax = fig.add_subplot(gs[1, 2])
    if len(cl):
        lab = [f"{pd.Timestamp(r.start):%b %Y}, {int(r.weeks)} wk" for r in cl.itertuples(index=False)]
        _forest(ax, lab, cl.rate_ratio, cl.rr_lo, cl.rr_hi, SERIES[7], xlabel="rate ratio vs rest of the year (95% CI)",
                ticks=[1, 1.5, 2, 3, 4])
    ax.set_title("Detected failure clusters", fontsize=10)
    save(fig, "12_special_causes")


def fig_prediction_years(pby: pd.DataFrame) -> None:
    """40: 7-day failure prediction scored on each study year (trained on the three years before it)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(pby))
    for k, (col, lab) in enumerate((("gbm", "gradient boosting"), ("logistic", "logistic regression"),
                                    ("rule", "SMART rule of thumb"))):
        a1.plot(x, pby[f"{col}_pr_auc"], "-o", color=[SERIES[0], SERIES[1], NEUTRAL][k], ms=5, label=lab)
    a1.plot(x, pby.prevalence, ":", color=NEUTRAL, lw=1, label="random (prevalence)")
    a1.set_yscale("log")
    a1.set_xticks(x, pby.label, rotation=45)
    a1.set_ylabel("PR-AUC (log scale)")
    a1.set_title("Test year by test year", fontsize=10)
    a1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    a2.plot(x, 100 * pby.gbm_recall_at_rule_budget, "-o", color=SERIES[0], ms=5, label="gradient boosting, same flag rate as the rule")
    a2.plot(x, 100 * pby.rule_recall, "-o", color=NEUTRAL, ms=5, label="SMART rule of thumb")
    a2.plot(x, 100 * pby["drive_share_caught_at_0.5pct"], "-o", color=SERIES[2], ms=5,
            label="failed drives flagged, 0.5% of healthy days flagged")
    a2.set_xticks(x, pby.label, rotation=45)
    a2.set_ylabel("% of failures")
    a2.set_ylim(0, 100)
    a2.set_title("Failures flagged within 7 days", fontsize=10)
    a2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "40_prediction_by_year")


def fig_pr(pr: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for i, (name, (r, p)) in enumerate(pr["curves"].items()):
        ap = pr["gbm" if "Gradient" in name else "logistic"]["pr_auc"]
        ax.plot(r, p, color=SERIES[i], label=f"{name} (PR-AUC {ap:.3f})")
    rule = pr["rule"]
    ax.scatter([rule["recall"]], [rule["precision"]], color=SERIES[7], s=50, zorder=3,
               label=f"Backblaze SMART rule (P={rule['precision']:.4f})")
    ax.axhline(pr["prevalence"], color=NEUTRAL, ls="--", lw=1)
    ax.text(0.01, pr["prevalence"] * 1.25, f"random guessing = prevalence, {pr['prevalence']:.5f}", ha="left",
            va="bottom", color=TEXT_2, fontsize=8)
    ax.set_yscale("log")
    plain_log_ticks(ax, [0.0001, 0.001, 0.01, 0.1, 1], axis="y")
    ax.set_xlabel("Recall (share of failure-week drive-days flagged)")
    ax.set_ylabel("Precision (log scale)")
    ax.set_title("7-day failure prediction, Jul–Sep 2026 test set (true prevalence)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "10_precision_recall")


def fig_importance(imp: pd.DataFrame) -> None:
    t = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(t.feature, t.drop_in_pr_auc, xerr=t["std"], color=SERIES[0], height=0.6,
            error_kw={"ecolor": TEXT_2, "elinewidth": 1})
    ax.set_xlabel("Drop in PR-AUC when feature is permuted")
    ax.set_title("What the model relies on (permutation importance, test set)")
    ax.grid(axis="y", visible=False)
    save(fig, "11_feature_importance")




def _ptext(p: float) -> str:
    """A p-value as text: never 'p = 0.00'."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def _forest(ax, labels, est, lo, hi, color, ref=1.0, xlabel="", ticks=None):
    """Horizontal dot-and-interval rows on a log axis with a reference line."""
    if ticks is None:  # readable ticks spanning the data range, always including the reference
        a, b = min(np.min(lo), ref) / 1.08, max(np.max(hi), ref) * 1.08
        sets = ([0.8, 0.9, 1, 1.1, 1.25], [0.5, 0.75, 1, 1.5, 2], [0.25, 0.5, 1, 2, 4],
                [0.1, 0.2, 0.5, 1, 2, 5, 10], [0.01, 0.1, 1, 10, 100])
        # the finest set that spans the range; widely spaced labels never collide
        cand = next((c for c in sets if c[0] <= a and b <= c[-1]), sets[-1])
        ticks = [t for t in cand if a <= t <= b]
        ax.set_xlim(a, b)
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(est, y, "o", color=color, ms=7)
    ax.axvline(ref, color=NEUTRAL, ls="--", lw=1)
    ax.set_yticks(y, labels)
    ax.set_xscale("log")
    plain_log_ticks(ax, list(ticks))
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig_forecast(bt: pd.DataFrame, tot: dict, info: dict, fw: pd.DataFrame) -> None:
    # 13: backtest -- per model and fleet total
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [2.2, 1]})
    t = bt.head(16)
    y = np.arange(len(t))[::-1]
    a1.hlines(y, t.pi_disp_lo, t.pi_disp_hi, color=SERIES[0], lw=2, alpha=0.45, label="90% PI, dispersion-calibrated")
    a1.hlines(y, t.pi_lo, t.pi_hi, color=SERIES[0], lw=5, label="90% PI, independent units (Meeker)")
    a1.plot(t.expected, y, "|", color=TEXT_2, ms=14, mew=2, label="forecast")
    a1.plot(t.actual, y, "D", color=SERIES[1], ms=7, label="actual", zorder=3)
    a1.set_yticks(y, [f"{_short(m)}{' (W)' if k == 'weibull' else ''}" for m, k in zip(t.model, t.life_model)])
    h0 = pd.Timestamp(BACKTEST[1]) + pd.Timedelta(1, "D")
    a1.set_xlabel(f"failures, {h0:%b %-d} – {pd.Timestamp(BACKTEST[2]):%b %-d %Y} (drives in service at the freeze)")
    a1.set_title(f"Forecast made on {pd.Timestamp(BACKTEST[1]):%b %-d} vs what happened, by model")
    a1.grid(axis="y", visible=False)
    a1.legend(fontsize=8, loc="lower right")
    rows = [("Ex-ante forecast", tot["ex_ante"]), ("Exposure-conditional", tot["conditional"])]
    yy = np.array([3, 2])
    for (lab, r), yv in zip(rows, yy):
        a2.hlines(yv, r["pi_disp_lo"], r["pi_disp_hi"], color=SERIES[0], lw=2, alpha=0.45)
        a2.hlines(yv, r["pi_lo"], r["pi_hi"], color=SERIES[0], lw=5)
        a2.plot(r["expected"], yv, "|", color=TEXT_2, ms=14, mew=2)
    a2.plot(info["actual"], 1, "D", color=SERIES[1], ms=8)
    a2.plot(info["actual_ex_cluster_excess"], 0, "D", color=SERIES[1], ms=8, mfc="none", mew=1.5)
    a2.set_yticks([3, 2, 1, 0], [r[0] for r in rows] + ["Actual", "Actual minus cluster excess"])
    a2.set_ylim(-0.6, 3.6)
    xs_ = [v for _, r in rows for v in (r["pi_disp_lo"], r["pi_disp_hi"])] + [info["actual"], info["actual_ex_cluster_excess"]]
    pad = 0.08 * (max(xs_) - min(xs_))
    a2.set_xlim(min(xs_) - pad, max(xs_) + pad)   # markers clear of the spine
    a2.set_xlabel(f"fleet failures, {timeline.period_text(h0, BACKTEST[2])}")
    a2.set_title("Fleet total")
    a2.grid(axis="y", visible=False)
    fig.text(0.01, -0.02, "(W) = Weibull life model (shape significantly ≠ 1 in the data to the freeze); others constant-rate.",
             fontsize=8, color=TEXT_2)
    fig.tight_layout()
    save(fig, "13_forecast_backtest")

    # 14: next 12 months -- forecast vs last year's failures, top models
    fig, ax = plt.subplots(figsize=(10, 5.6))
    t = fw.head(14)
    y = np.arange(len(t))[::-1]
    ax.hlines(y, t.pi_disp_lo, t.pi_disp_hi, color=SERIES[0], lw=2, alpha=0.45, label="90% PI (dispersion-calibrated)")
    ax.plot(t.expected, y, "o", color=SERIES[0], ms=7, label=f"forecast, {timeline.period_text(pd.Timestamp(FORWARD[0]) + pd.Timedelta(1, 'D'), FORWARD[1])}")
    ax.plot(t.failures_last_year, y, "D", color=SERIES[1], ms=6, label=f"failures, {timeline.period_text(*LAST_YEAR)}", zorder=3)
    ax.set_yticks(y, [f"{_short(m)}{' (W)' if k == 'weibull' else ''}" for m, k in zip(t.model, t.life_model)])
    ax.set_xlabel(f"failures per year (fleet frozen at {pd.Timestamp(FORWARD[0]):%b %-d %Y}: no replacements, no additions)")
    ax.set_title("Next year's failures if nothing is replaced")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "14_forecast_next_year")


def fig_pf_alarms(curve: pd.DataFrame, pf: dict, sc: pd.DataFrame, silent: pd.DataFrame) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    c = curve[curve.days <= 300]
    a1.step(np.r_[0, c.days], 100 * np.r_[0, c.F], where="post", color=SERIES[0])
    for d, key in ((30, "F_30d"), (90, "F_90d"), (180, "F_180d")):
        a1.plot(d, 100 * pf[key], "o", color=SERIES[0], ms=6)
        a1.annotate(f"{100 * pf[key]:.1f}% by day {d}", (d, 100 * pf[key]), xytext=(8, -12),
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    a1.set_xlabel("days since the first media error (SMART 5/197/198)")
    a1.set_ylabel("% of drives failed")
    a1.set_title(f"P-F curve: {pf['onsets']:,} clean warning onsets")
    a1.set_ylim(0, None)
    for (lvl, src), r in sc.set_index(["level", "limits"]).iterrows():
        col = SERIES[0] if src == "model" else SERIES[1]
        mk = "o" if lvl == "yellow" else "s"
        a2.plot(100 * r.precision_30d, 100 * r.recall_30d, mk, color=col, ms=9,
                label=f"{lvl.upper()}, {'per-model' if src == 'model' else 'fleet-wide'} limit")
        # per-model labels to the right of their point, fleet-wide to the left: the pairs sit close together
        a2.annotate(f"flags {100 * r.flag_rate:.1f}% of days", (100 * r.precision_30d, 100 * r.recall_30d),
                    xytext=(9 if src == "model" else -9, 0), textcoords="offset points", fontsize=8, color=TEXT_2,
                    ha="left" if src == "model" else "right", va="center")
    a2.set_xlabel("precision: % of alarm days followed by failure within 30 days")
    a2.set_ylabel("recall: % of failures alarmed 1–30 days ahead")
    allf = silent[silent.manufacturer == "All"].iloc[0]
    a2.set_title(f"Per-model alarm limits ({100 * allf.silent_share:.0f}% of failures never warn)")
    x = 100 * sc.precision_30d
    a2.set_xlim(0, x.max() * 1.6)
    yv = 100 * sc.recall_30d
    a2.set_ylim(min(50, 5 * np.floor(yv.min() / 5 - 1)), max(80, 5 * np.ceil(yv.max() / 5 + 1)))
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "15_pf_interval_alarm_limits")


def fig_april_tests(fp: pd.DataFrame, by_dc: pd.DataFrame, es: pd.DataFrame) -> None:
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.4))
    lab = {"silent": "silent", "red": "above RED", "old_warning": "warning ≥ 90 d"}
    if len(fp):
        f = fp
        _forest(a1, [f"{pd.Timestamp(c):%b %Y}: {lab[m]}" for c, m in zip(f.cluster, f.measure)],
                f.odds_ratio, f.or_lo, f.or_hi, SERIES[0], xlabel="odds ratio, cluster vs other failures of its year")
    a1.set_title("SMART fingerprint of each cluster", fontsize=10)
    if len(by_dc):
        last = by_dc[by_dc.cluster == by_dc.cluster.max()].sort_values("rate_ratio", ascending=False)
        _forest(a2, list(last.datacenter), last.rate_ratio, last.rr_lo, last.rr_hi, SERIES[0],
                xlabel="failure rate ratio vs rest of the year")
        a2.set_title(f"By datacenter, cluster of {pd.Timestamp(last.cluster.iloc[0]):%b %Y}", fontsize=10)
    order = es.sort_values("lag_weeks", ascending=False)
    _forest(a3, list(order.timing), order.rr_per_pct_retired, order.rr_lo, order.rr_hi, SERIES[0],
            xlabel="failure rate ratio per 1% of datacenter retired")
    a3.set_title("Retirement batches (event study, from 2023-07)", fontsize=10)
    fig.tight_layout()
    save(fig, "16_april_cluster_tests")


def fig_temperature(tb: pd.DataFrame, ea: dict) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    mids = {"[0, 25)": 23.0, "[25, 30)": 27.5, "[30, 35)": 32.5, "[35, 40)": 37.5, "[40, 45)": 42.5, "[45, 80)": 46.5}
    x = tb.band.map(mids)
    ax.vlines(x, tb.rr_lo, tb.rr_hi, color=SERIES[0], lw=2)
    ax.plot(x, tb.adj_rate_ratio, "o", color=SERIES[0], ms=7, label="adjusted rate ratio by band (95% CI)")
    t = np.linspace(22, 47, 100)
    af = lambda e: np.exp(e / causes.K_B * (1 / (32.5 + 273.15) - 1 / (t + 273.15)))
    ax.fill_between(t, af(ea["ea_lo"]), af(ea["ea_hi"]), color=SERIES[0], alpha=0.12, lw=0)
    ax.plot(t, af(ea["ea_ev"]), color=SERIES[0], lw=1.5,
            label=f"Arrhenius fit: Ea = {ea['ea_ev']:.2f} eV ({ea['ea_lo']:.2f} to {ea['ea_hi']:.2f})")
    ax.plot(t, af(ea["assumed_ea"]), color=SERIES[1], lw=1.5, ls="--", label=f"assumed Ea = {ea['assumed_ea']} eV")
    ax.axhline(1, color=NEUTRAL, lw=1, ls=":")
    ax.set_yscale("log")
    plain_log_ticks(ax, [0.5, 1, 2, 4], axis="y")
    ax.set_xlabel("drive's mean temperature (°C)")
    ax.set_ylabel("failure rate vs 30–35 °C")
    ax.set_title("Temperature, within drive model, datacenter and age")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "17_temperature_arrhenius")

IDEMA_EDGES = np.array([0, 0.25, 0.5, 1, 5, np.inf])
IDEMA_LABELS = ["0-3 mo", "3-6 mo", "6-12 mo", "1-5 y", "5 y+ (beyond R2-98)"]
IDEMA_MIN_YOUNG_DY = 1000  # a model needs this many drive-years under 1 year of age to be reported


def idema_periods(age_ok: pd.DataFrame) -> pd.DataFrame:
    """AFR in the four IDEMA R2-98 periods (plus drives past the standard's 5-year horizon),
    for the fleet, each manufacturer, and each model with enough early-life exposure."""
    parts = [afr.exposure_by_age_band(age_ok, IDEMA_EDGES).assign(group="fleet", name="All")]
    m = afr.exposure_by_age_band(age_ok, IDEMA_EDGES, by=["manufacturer"])
    parts.append(m.rename(columns={"manufacturer": "name"}).assign(group="manufacturer"))
    mo = afr.exposure_by_age_band(age_ok, IDEMA_EDGES, by=["model"])
    young = mo[mo.band_hi <= 1].groupby("model").drive_years.sum()
    keep = young[young >= IDEMA_MIN_YOUNG_DY].index
    parts.append(mo[mo.model.isin(keep)].rename(columns={"model": "name"}).assign(group="model"))
    out = pd.concat(parts, ignore_index=True)
    out["period"] = pd.cut(out.band_lo, IDEMA_EDGES, right=False, labels=IDEMA_LABELS).astype(str)
    return out[["group", "name", "period", "band_lo", "band_hi", "drive_years", "failures",
                "afr_pct", "afr_lo", "afr_hi"]]


def idema_summary(t: pd.DataFrame, age_ok: pd.DataFrame) -> dict:
    """Infant-mortality test: rate in 0-3 months vs 3-12 months, exact conditional Poisson test."""
    out = {"periods": IDEMA_LABELS, "min_young_drive_years": IDEMA_MIN_YOUNG_DY}
    def ratio(g):
        a = g[g.band_lo == 0]
        b = g[(g.band_lo >= 0.25) & (g.band_hi <= 1)]
        if a.empty or b.empty or b.failures.sum() == 0:
            return None
        f1, t1, f2, t2 = int(a.failures.sum()), float(a.drive_years.sum()), int(b.failures.sum()), float(b.drive_years.sum())
        return {"afr_0_3": 100 * f1 / t1, "afr_3_12": 100 * f2 / t2, "rate_ratio": (f1 / t1) / (f2 / t2),
                "p_value": afr.rate_ratio_test(f1, t1, f2, t2), "failures_0_3": f1, "drive_years_0_3": t1}
    out["infant"] = {f"{grp}:{name}": ratio(g) for (grp, name), g in t.groupby(["group", "name"])}
    out["fleet"] = t[t.group == "fleet"].set_index("period")[["afr_pct", "afr_lo", "afr_hi", "drive_years",
                                                             "failures"]].round(3).to_dict("index")
    return out

GLFP_MIN_YOUNG_DY = 500   # drive-years observed under 1 year of age: the infant mode needs young drives
GLFP_MIN_FAILURES = 50


def glfp_by_model(age_ok: pd.DataFrame, wb: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = age_ok[age_ok.exit_age_d > age_ok.entry_age_d]
    e, x = d.entry_age_d / 365.25, d.exit_age_d / 365.25
    young = np.clip(np.minimum(x, 1) - np.minimum(e, 1), 0, None)
    g = d.assign(young=young).groupby("model").agg(young_dy=("young", "sum"), failures=("event", "sum"))
    elig = g[(g.young_dy >= GLFP_MIN_YOUNG_DY) & (g.failures >= GLFP_MIN_FAILURES)].index
    rows, fits = [], {}
    for m in elig:
        s = d[d.model == m]
        f = glfp.fit_glfp(s.entry_age_d / 365.25, s.exit_age_d / 365.25, s.event)
        r = f.summary()
        w = wb.set_index("model").loc[m] if m in set(wb.model) else None
        r.update(model=m, manufacturer=s.manufacturer.iloc[0], young_drive_years=float(g.loc[m, "young_dy"]),
                 age_max_y=float(s.exit_age_d.max() / 365.25),
                 weibull_regime=w.regime if w is not None else "",
                 weibull_b10_y=float(w.b10) if w is not None else np.nan)
        # the wear-out mode is an extrapolation if its B20 lies past the oldest drive observed
        r["wearout_extrapolated"] = bool(r["wearout_b20_y"] > r["age_max_y"])
        r["verdict"] = ("two modes: defective subpopulation + wear-out" if r["identified"] and r["delta_aic"] > 2
                        else "single Weibull suffices" if r["delta_aic"] <= 2
                        else "infant mode not identifiable")
        rows.append(r)
        fits[m] = f
    cols = ["model", "manufacturer", "n", "failures", "young_drive_years", "age_max_y", "verdict",
            "p_defective", "p_lo", "p_hi", "infant_median_d", "infant_median_lo_d", "infant_median_hi_d",
            "beta1", "beta1_lo", "beta1_hi", "wearout_b20_y", "wearout_b20_lo_y", "wearout_b20_hi_y",
            "beta2", "beta2_lo", "beta2_hi", "wearout_extrapolated", "weibull_beta", "weibull_regime",
            "weibull_b10_y", "loglik", "weibull_loglik", "lr_stat", "delta_aic", "identified", "at_bound"]
    out = pd.DataFrame(rows)[cols].sort_values("delta_aic", ascending=False).reset_index(drop=True)
    return out, fits


def fig_glfp(gl: pd.DataFrame, fits: dict, age_ok: pd.DataFrame) -> None:
    show = gl.model.tolist()[:4]
    fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 4.2), squeeze=False)
    for ax, m in zip(axes.flat, show):
        g = age_ok[(age_ok.model == m) & (age_ok.exit_age_d > age_ok.entry_age_d)]
        e, x = g.entry_age_d / 365.25, g.exit_age_d / 365.25
        t, F, t0 = probability_plot_points(e, x, g.event, 200)
        c = MFR_COLOR.get(g.manufacturer.iloc[0], NEUTRAL)
        ax.scatter(t, _wy(F), s=8, color=c, lw=0, label="Kaplan–Meier (left-truncated)", zorder=3)
        tt = np.geomspace(t.min(), t.max(), 400)
        wbf = fit_weibull_ltrc(e, x, g.event)
        Fw = 1 - wbf.reliability(tt) / wbf.reliability(t0)
        Fg = fits[m].cdf_conditional(tt, t0)
        for Fc, col, ls, lab in ((Fw, NEUTRAL, "--", "one Weibull"),   # dark lines: clear of every brand colour
                                 (Fg, TEXT, "-", "two modes (GLFP)")):
            ok = Fc > 1e-12
            ax.plot(tt[ok], _wy(Fc[ok]), color=col, ls=ls, lw=1.8, label=lab)
        r = gl.set_index("model").loc[m]
        sub = (f"{100 * r.p_defective:.1f}% defective, wear-out β={r.beta2:.1f}" if r.verdict.startswith("two")
               else r.verdict)
        ax.set_title(f"{_short(m)}\n{sub}\none Weibull: β = {wbf.beta:.2f}", fontsize=9)
        _weibull_paper(ax, t, _wy(F))
        ax.set_xlabel("drive age (log)")
    axes.flat[0].set_ylabel("failed (Weibull scale)")
    fig.suptitle("Infant mortality and wear-out in one model (Meeker §23.1): where a single Weibull misleads",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    h, l = axes.flat[0].get_legend_handles_labels()
    h[0] = plt.Line2D([], [], marker="o", ls="", ms=4, color=NEUTRAL)   # points take each model's colour
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
    save(fig, "18_glfp_two_failure_modes")

POLICY_LABELS = {
    "pending_or_offline": "pending / offline-uncorrectable > 0",
    "reported_uncorrectable": "reported uncorrectable > 0 (Seagate)",
    "realloc_growth_7d": "reallocated grew in last 7 days",
    "realloc_level": "reallocated > 0 (level)",
    "crc_growth_7d": "CRC errors grew (cable check)",
    "temp_over_50": "temperature > 50 °C",
    "temp_over_peers_5": "> 5 °C above same-model peers",
    "load_cycles_80pct": "load cycles > 80 % of rating",
    "policy_high": "policy: any high-tier rule",
    "policy_high_medium_media": "policy: high tier + reallocation growth",
}


def fig_policy(pol: pd.DataFrame, sc: pd.DataFrame) -> None:
    pm = sc[sc.limits == "model"].assign(
        label=lambda d: "percentile limit: " + d.level.str.upper() + " (per model)", kind="percentile")
    rows = pd.concat([pol.assign(label=pol.rule.map(POLICY_LABELS),
                                 kind=np.where(pol.rule.str.startswith("policy"), "policy", "rule")),
                      pm[["label", "kind", "flag_rate", "precision_30d", "lift", "recall_30d", "failures", "caught"]]],
                     ignore_index=True)
    rows = rows[rows.caught.fillna(0) >= 10].sort_values("recall_30d").reset_index(drop=True)
    col = {"rule": SERIES[0], "policy": SERIES[3], "percentile": NEUTRAL}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 0.42 * len(rows) + 1.6), sharey=True)
    y = np.arange(len(rows))
    for ax, field, scale, xl in ((a1, "recall_30d", 100, "failures flagged 1–30 days ahead (%)"),
                                 (a2, "lift", 1, "lift over base rate (×, log scale)"),
                                 (a3, "flag_rate", 100, "drive-days flagged (%, log scale)")):
        v = rows[field].astype(float) * scale
        ax.hlines(y, v.min() * (0.5 if field != "recall_30d" else 0), v, color=[col[k] for k in rows.kind], lw=2)
        ax.scatter(v, y, color=[col[k] for k in rows.kind], s=40, zorder=3, edgecolor=SURFACE, linewidth=1.2)
        ax.set_xlabel(xl)
        if field != "recall_30d":
            ax.set_xscale("log")
            cand = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
            lo, hi = v.min() * 0.5, v.max() * 1.6
            ax.set_xlim(lo, hi)
            plain_log_ticks(ax, [c for c in cand if lo <= c <= hi], "x")
    a1.set_yticks(y, rows.label)
    a1.set_xlim(0, 100)
    handles = [plt.Line2D([], [], color=col[k], marker="o", lw=2, label=l) for k, l in
               (("rule", "single rule"), ("policy", "rule-based policy"), ("percentile", "percentile limit (for comparison)"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("A recommended drive-monitoring policy, scored against 30-day failures",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "19_monitoring_policy_scores")

REBUILD_DAYS = (1, 2, 3, 5, 7, 10, 14)
URE_DRIVE_TB = 20   # a representative new drive; the fleet's newest models are 16-26 TB


def fig_batches(tab: pd.DataFrame, timing: dict) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    models = (tab.groupby("model").failures.max().sort_values().index.tolist())
    y = {m: i for i, m in enumerate(models)}
    for j, (name, g) in enumerate(tab.groupby("proxy", sort=False)):
        off = -0.17 if j == 0 else 0.17
        sig = g.p_value < 0.05
        yy = g.model.map(y) + off
        sd = 100 * np.sqrt(g.tau2)
        a1.scatter(sd[sig], yy[sig], color=SERIES[j], s=36, label=f"{name} (p < 0.05)", zorder=3)
        a1.scatter(sd[~sig], yy[~sig], facecolor=SURFACE, edgecolor=SERIES[j], s=36, label=f"{name} (n.s.)", zorder=3)
    a1.set_yticks(range(len(models)), [_short(m) for m in models], fontsize=8)
    a1.set_xlabel("batch-to-batch spread of failure rate after age (SD of relative risk, %)")
    a1.set_title("Failure rates differ between batches")
    a1.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    names = list(timing)
    for i, n in enumerate(names):
        t = timing[n]
        lo, hi = t["pairs_null_p05"] / t["pairs_null_mean"], t["pairs_null_p95"] / t["pairs_null_mean"]
        a2.plot([i, i], [lo, hi], color=NEUTRAL, lw=7, solid_capstyle="round", alpha=0.6,
                label="age-matched shuffles, 5th–95th pct." if i == 0 else None)
        a2.scatter([i], [t["excess_ratio"]], color=SERIES[i], s=60, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        a2.text(i + 0.12, t["excess_ratio"], f"{t['excess_ratio']:.3f}×\n{_ptext(t['p_value'])}",
                va="center", fontsize=9, color=TEXT_2)
    a2.axhline(1, color=NEUTRAL, lw=1, ls="--")
    a2.set_xticks(range(len(names)), names)
    a2.set_xlim(-0.5, len(names) - 0.2)
    vals = [timing[n][k] / (timing[n]["pairs_null_mean"] if k != "excess_ratio" else 1)
            for n in names for k in ("excess_ratio", "pairs_null_p05", "pairs_null_p95")]
    a2.set_ylim(min(0.9, min(vals) - 0.02), max(1.1, max(vals) + 0.06))
    a2.set_ylabel(f"same-batch failure pairs within {cohorts.WINDOW_DAYS} days\n(observed ÷ shuffled mean)")
    sig = [timing[n]["excess_ratio"] for n in names if timing[n]["p_value"] < 0.05]
    a2.set_title("…but they don't fail together in time" if not sig else
                 f"…and fail together only slightly more ({100 * (max(sig) - 1):.1f}% at most)" if max(sig) < 1.1
                 else "…and they fail together in time")
    a2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save(fig, "20_batch_effects")


def fig_redundancy(red: pd.DataFrame, cluster_weeks: float) -> None:
    lays = list(redundancy.LAYOUTS)
    fig, axes = plt.subplots(1, len(lays), figsize=(13, 4.4), sharey=True)
    d = red[red.rate == "fleet"]
    styles = (("independent", "independent failures", NEUTRAL, "--"),
              ("same_batch", "one batch per group", SERIES[0], "-"),
              ("same_batch_cluster", f"one batch + {cluster_weeks:.1f} cluster weeks a year", SERIES[3], "-"))
    for ax, lay in zip(axes, lays):
        g = d[d.layout == lay]
        for col, lab, c, ls in styles:
            ax.plot(g.rebuild_days, g[col], color=c, ls=ls, lw=2, marker="o", ms=4, label=lab)
        ax.set_yscale("log")
        ax.set_title(f"{lay}  ({redundancy.LAYOUTS[lay][1]} parity)")
        ax.set_xlabel("rebuild time (days)")
        ax.set_xticks([1, 3, 7, 14])
    axes[0].set_ylabel("annual probability of data loss per group")
    ticks = [10.0 ** k for k in range(-16, 0, 2)]
    lo, hi = d[["independent", "same_batch_cluster"]].min().min() / 3, d.same_batch_cluster.max() * 3
    axes[0].set_ylim(lo, hi)
    plain = [t for t in ticks if lo <= t <= hi]
    axes[0].set_yticks(plain, [f"1e{int(np.log10(t))}" for t in plain])
    fig.suptitle("Data-loss risk at the fleet's failure rate, with correlation measured from the data",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
    save(fig, "21_redundancy_loss_probability")

DATASHEET_MIN_DRIVE_DAYS = 1_000_000
WARRANTY_CREDIT = 0.8          # a warranty replacement, net of handling and shipping, in units of Cp
WARRANTY_RESERVE_UNITS = 10_000
WORKLOAD_MIN_DRIVES = 400
POLICY_HORIZON_Y = 5.0
POLICY_COST_RATIOS = (2, 3, 5, 10, 20)
POLICY_SEEDS = 3
# The policy simulation is also run with fewer false alarms: the share of alarmed drives that did not fail during the
# study but would fail within the horizon, from the measured post-alarm hazard (cm_efficacy.false_alarm_scale).
WARRANTY_FIG_MAX_AGE = 8   # past 8 y retirements outpace exposure: the survivors are a selected remnant


def fig_datasheet(ds: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(ds) + 1.6))
    y = np.arange(len(ds))
    for i, r in ds.iterrows():
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        ax.plot([r.ratio_lo, r.ratio_hi], [i, i], color=c, lw=2)
        ax.scatter([r.field_to_datasheet], [i], color=c, s=36, zorder=3, edgecolor=SURFACE, linewidth=1.2)
    ax.axvline(1, color=TEXT_2, lw=1.2, ls="--")
    ax.text(1.03, len(ds) - 0.4, "datasheet AFR", color=TEXT_2, fontsize=8, va="top")
    ax.set_xscale("log")
    cand = [0.5, 1, 2, 3, 5, 10, 20]
    lo, hi = ds.ratio_lo.min() * 0.8, ds.ratio_hi.max() * 1.25
    ax.set_xlim(lo, hi)
    plain_log_ticks(ax, [c for c in cand if lo <= c <= hi], "x")
    ax.set_yticks(y, [f"{_short(m)}  ({a:.1f} y)" for m, a in zip(ds.model, ds.median_age_y)], fontsize=8)
    ax.set_xlabel("field AFR ÷ datasheet AFR (95% CI, log scale)")
    handles = [plt.Line2D([], [], color=MFR_COLOR[m], marker="o", lw=2, label=m)
               for m in ("HGST", "Seagate", "Toshiba", "WDC") if m in set(ds.manufacturer)]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    ax.set_title("Field failure rate vs. the datasheet rating (label: median age)", loc="left")
    fig.tight_layout()
    save(fig, "22_datasheet_vs_field")


def fig_warranty(hz: pd.DataFrame, ny: dict, cl: pd.DataFrame, spec_claims: float) -> None:
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[1, 1.1])
    # (a) fleet AFR by age-year, warranty expiry marked
    ax = fig.add_subplot(gs[0, 0])
    inw = hz.age_y < 5
    for m_, c, lab in ((inw, SERIES[0], "in warranty (age < 5 y)"), (~inw, SERIES[1], "past warranty")):
        h = hz[m_]
        ax.errorbar(h.age_y + 0.5, h.afr, yerr=[h.afr - h.afr_lo, h.afr_hi - h.afr], fmt="o", color=c, ms=6,
                    lw=1.6, capsize=0, label=lab)
    ax.plot(hz.age_y + 0.5, hz.afr, color=NEUTRAL, lw=1, zorder=0)
    ax.axvspan(4.5, 5, color=NEUTRAL, alpha=0.18, lw=0, label="expiry if shipped 6 months before install")
    ax.axvline(5, color=TEXT_2, ls="--", lw=1.2, label="warranty expiry, 5 y from install")
    ax.set_xlabel("drive age (years)")
    ax.set_ylabel("annualized failure rate (%)")
    ax.set_xlim(0, hz.age_y.max() + 1)
    ax.set_ylim(0, float(hz.afr_hi.max()) * 1.45)   # headroom for the legend
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Fleet failure rate by age, with the 5-year warranty", loc="left")
    # (b) next year's failures by who pays, for three clock-start assumptions
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    labs = {"0": "warranty from install", "0.25": "shipped 3 months earlier", "0.5": "shipped 6 months earlier",
            "0_retire": "from install, retiring at\nthis year's rate"}
    widest = max(sum(ny[k][p]["expected"] for p in ("in", "out", "unknown")) for k in labs)
    for i, (k, lab) in enumerate(labs.items()):
        s_ = ny[k]
        left = 0
        for part, c in (("in", SERIES[0]), ("out", SERIES[1]), ("unknown", NEUTRAL)):
            v = s_[part]["expected"]
            ax.barh(i, v, left=left, color=c, height=0.55, edgecolor=SURFACE, linewidth=2)
            if v >= 0.08 * widest:
                ax.text(left + v / 2, i, f"{v:,.0f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if part != "unknown" else TEXT)
            elif part == "unknown":   # too narrow to hold its number: write it past the bar's end
                ax.text(left + v + 0.01 * widest, i, f"{v:,.0f}", ha="left", va="center", fontsize=8, color=TEXT_2)
            left += v
    ax.set_xlim(0, widest * 1.1)
    ax.set_yticks(range(len(labs)), list(labs.values()), fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("expected failures, Oct 2026 – Sep 2027")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (SERIES[0], SERIES[1], NEUTRAL)]
    ax.legend(handles, ["vendor replaces (in warranty)", "buyer pays (past warranty)", "age unknown (models from 2016–17)"],
              fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=1, frameon=False)
    ax.set_title("Next year's failures: who pays?", loc="left")
    # (c) claims per drive over the warranty vs the datasheet
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(cl))
    for i, r in cl.iterrows():
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        ax.plot([i, i], [100 * r.h_w_lo, 100 * r.h_w_hi], color=c, lw=2)
        ax.scatter([i], [100 * r.h_w], s=40, zorder=3, color=c if r.complete else SURFACE, edgecolor=c, linewidth=1.6)
    ax.axhline(100 * spec_claims, color=TEXT_2, ls="--", lw=1.2)
    ax.text(len(cl) - 0.5, 100 * spec_claims * 1.06, f"datasheet: {100 * spec_claims:.2f} claims per 100 drives",
            color=TEXT_2, fontsize=8, ha="right", va="bottom")
    ax.set_yscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 50]
    lo, hi = 100 * cl.h_w_lo.min() * 0.8, 100 * cl.h_w_hi.max() * 1.25
    ax.set_ylim(lo, hi)
    plain_log_ticks(ax, [t for t in ticks if lo <= t <= hi], "y")
    ax.set_xticks(x, [_short(m) for m in cl.model], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("claims per 100 drives over the warranty")
    handles = [plt.Line2D([], [], color=MFR_COLOR[m], marker="o", lw=2, label=m)
               for m in ("HGST", "Seagate", "Toshiba", "WDC") if m in set(cl.manufacturer)]
    handles.append(plt.Line2D([], [], color=NEUTRAL, marker="o", mfc=SURFACE, lw=0,
                              label="hollow: not every age-year observed"))
    ax.legend(handles=handles, fontsize=8, loc="upper left", ncol=5)
    ax.set_title("Warranty claims per 100 drives sold, from the observed hazard at each age (95% CI, log scale)", loc="left")
    fig.tight_layout()
    save(fig, "23_warranty")


def fig_workload(wm: pd.DataFrame, wf: pd.DataFrame, wtr: dict) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 0.34 * len(wm) + 2.2), gridspec_kw={"width_ratios": [1.3, 1]})
    d = wm.sort_values("median_tb_yr").reset_index(drop=True)
    for i, r in d.iterrows():
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        a.plot([r.p10_tb_yr, r.p99_tb_yr], [i, i], color=c, lw=2)
        a.scatter([r.median_tb_yr], [i], color=c, s=36, zorder=3, edgecolor=SURFACE, linewidth=1.2)
        a.plot([r.rating_tb_yr] * 2, [i - 0.35, i + 0.35], color=TEXT, lw=2)
    a.set_xscale("log")
    lo, hi = d.p10_tb_yr.min() * 0.7, max(d.rating_tb_yr.max(), d.p99_tb_yr.max()) * 1.4
    a.set_xlim(lo, hi)
    plain_log_ticks(a, [t for t in (20, 50, 100, 200, 500, 1000) if lo <= t <= hi], "x")
    a.set_yticks(range(len(d)), [_short(m) for m in d.model], fontsize=8)
    a.set_xlabel("TB read + written per year (dot: median; line: 10th–99th percentile)")
    a.plot([], [], color=TEXT, lw=2, label="warranty workload rating")
    for m in ("HGST", "Seagate", "Toshiba", "WDC"):
        if m in set(d.manufacturer):
            a.plot([], [], color=MFR_COLOR[m], marker="o", lw=2, label=m)
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, frameon=False)
    a.set_title("Workload vs the rating the warranty assumes", loc="left")
    w = wf[wf.view == "within_model"].reset_index(drop=True)
    xs = np.arange(len(w))
    b.errorbar(xs, w.o_over_e, yerr=[w.o_over_e - w.lo, w.hi - w.o_over_e], fmt="o", color=SERIES[0], ms=7,
               lw=2, capsize=0)
    b.axhline(1, color=TEXT_2, ls="--", lw=1.2)
    b.set_xticks(xs, [f"{i + 1}\n{m:.0f} TB/yr" for i, m in enumerate(w.median_tb_yr)], fontsize=8)
    b.set_xlabel("baseline workload, fifths within each model (label: median)")
    b.set_ylabel("observed ÷ expected failures (model and age adjusted)")
    b.set_ylim(min(0.6, w.lo.min() - 0.05), max(1.4, w.hi.max() + 0.25))
    b.text(0.02, 0.97, f"{wtr['rr_per_doubling']:.2f}× per doubling of workload "
                       f"({wtr['lo']:.2f}–{wtr['hi']:.2f}, {_ptext(wtr['p'])})\n"
                       f"{wtr['models']} models, {wtr['failures']:,} failures after a 90-day baseline",
           transform=b.transAxes, fontsize=8, va="top", color=TEXT_2)
    rr = wtr["rr_per_doubling"]
    b.set_title("Busier drives don't fail more often" if wtr["p"] >= 0.05 else
                "Busier drives fail less often" if rr < 1 else
                "Busier drives fail a little more often" if rr < 1.25 else "Busier drives fail more often", loc="left")
    fig.tight_layout()
    save(fig, "24_workload_vs_rating")


POLICY_STYLE = {"run to failure": ("NEUTRAL", "--"), "age": (0, "-"), "monitoring": (1, "-"),
                "age + monitoring": (2, "-"), "later age + monitoring": (3, "-")}


def _pcolor(policy):
    c, ls = POLICY_STYLE[policy]
    return (NEUTRAL if c == "NEUTRAL" else SERIES[c]), ls


def fig_policy_sim(psim: pd.DataFrame, psum: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85])
    pols = list(policy_sim.POLICIES)
    # (a) unplanned failures per year, base cost ratio
    ax = fig.add_subplot(gs[0, 0])
    yr = (psim[(psim.false_alarm_scale == 1.0) & (psim.cost_ratio == BASE_COST_RATIO)]
          .groupby(["policy", "year"]).unplanned_failures.mean())
    for p_ in pols:
        c, ls = _pcolor(p_)
        y = yr.loc[p_]
        ax.plot(y.index + 1, y.values, color=c, ls=ls, lw=2, marker="o", ms=5, label=p_)
    ax.set_xticks(range(1, int(POLICY_HORIZON_Y) + 1), [f"year {i}" for i in range(1, int(POLICY_HORIZON_Y) + 1)])
    ax.set_ylabel("unplanned failures per year")
    ax.set_ylim(0, float(yr.max()) * 1.35)   # headroom: the legend sits above the lines
    ax.legend(fontsize=8, loc="upper left", ncol=3)
    ax.set_title(f"Unplanned failures, current fleet (Cf/Cp = {BASE_COST_RATIO})", loc="left")
    # (b) 5-year cost relative to run to failure, across cost ratios
    ax = fig.add_subplot(gs[0, 1])
    fa_alt = float(psum.false_alarm_scale[psum.false_alarm_scale != 1.0].iloc[0])
    for fa, alpha_ls in ((1.0, "-"), (fa_alt, ":")):
        g = psum[psum.false_alarm_scale == fa]
        for p_ in pols[1:]:
            c, _ = _pcolor(p_)
            h = g[g.policy == p_].sort_values("cost_ratio")
            ax.plot(h.cost_ratio, 100 * h.cost_vs_rtf, color=c, ls=alpha_ls, lw=2 if fa == 1.0 else 1.4,
                    marker="o" if fa == 1.0 else None, ms=5, label=p_ if fa == 1.0 else None)
    ax.axhline(100, color=NEUTRAL, ls="--", lw=1.2)
    ax.text(POLICY_COST_RATIOS[-1], 101.5, "run to failure", color=TEXT_2, fontsize=8, ha="right", va="bottom")
    ax.set_xscale("log")
    plain_log_ticks(ax, list(POLICY_COST_RATIOS), "x")
    ax.set_xlabel("cost of an unplanned failure ÷ cost of a planned swap (Cf/Cp)")
    ax.set_ylabel("5-year cost, % of run to failure")
    ax.plot([], [], color=TEXT_2, ls=":", lw=1.4,
            label=f"dotted: {100 * (1 - fa_alt):.0f} % of false alarms would have failed later")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Which policy is cheapest depends on what a failure costs", loc="left")
    # (c) 5-year removals by type, base cost ratio
    ax = fig.add_subplot(gs[1, :])
    b = psum[(psum.false_alarm_scale == 1.0) & (psum.cost_ratio == BASE_COST_RATIO)].set_index("policy").loc[pols]
    parts = (("unplanned_failures", "unplanned failure", SERIES[7]), ("alarm_swaps_true", "swap on alarm (drive was failing)", SERIES[1]),
             ("alarm_swaps_false", "swap on alarm (false alarm)", SERIES[3]), ("age_swaps", "scheduled swap at age T*", SERIES[0]))
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    for i, p_ in enumerate(pols):
        left = 0
        for col, lab, c in parts:
            v = b.loc[p_, col]
            ax.barh(i, v, left=left, color=c, height=0.6, edgecolor=SURFACE, linewidth=2, label=lab if i == 0 else None)
            if v > 9000:
                ax.text(left + v / 2, i, f"{v / 1000:.0f}k", ha="center", va="center", fontsize=8, color=SURFACE)
            left += v
    ax.set_yticks(range(len(pols)), pols, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"drives removed over {POLICY_HORIZON_Y:.0f} years ({int(psim.slots.iloc[0]):,} drive slots)")
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0"))
    ax.set_title("What each policy removes, and why", loc="left")
    fig.tight_layout()
    save(fig, "25_policy_simulation")


def shrinkage_section(drives: pd.DataFrame, fleet_afr: float) -> tuple[dict, dict]:
    cells = shrinkage.monthly_cells(drives)
    ok_afr = 100 * cells.failures.sum() / cells.drive_years.sum()      # age-usable fleet, the ratio's base
    tab, prior = shrinkage.model_table(drives, cells, ok_afr)
    tab["raw_rank"] = tab.afr_pct.rank(method="min")
    tab["shrunk_std_rank"] = tab.eb_mean.rank(method="min")
    tab.sort_values(["eb_mean", "afr_pct"]).to_csv(TABLES / "model_ratios_shrunk.csv", index=False)
    # the one-year study's check, inside the last study year: shrink on its first half, predict the second
    split_month = str((pd.Timestamp(BACKTEST[1])).to_period("M"))
    j, split = shrinkage.half_split_check(cells, split_month, first_month=BACKTEST[0][:7], last_month=BACKTEST[2][:7])
    j.to_csv(TABLES / "shrinkage_half_split.csv", index=False)
    # year ahead: shrink on all months before each study year, predict that year
    ya, ya_models = shrinkage.year_ahead_check(cells, YEARS)
    ya.insert(1, "label", ya.study_year.map(timeline.label))
    ya.to_csv(TABLES / "shrinkage_year_ahead.csv", index=False)
    ya_models.to_csv(TABLES / "shrinkage_year_ahead_models.csv", index=False)
    split["year_ahead"] = {
        "years": int(len(ya)),
        "shrunk_beats_raw_all": int((ya.mae_shrunk_all < ya.mae_raw_all).sum()),
        "shrunk_beats_raw_small": int((ya.mae_shrunk_small < ya.mae_raw_small).sum()),
        "shrunk_beats_fleet_average_all": int((ya.mae_shrunk_all < ya.mae_fleet_average_all).sum()),
        "mean_mae": {k: float(ya[f"mae_{k}_all"].mean()) for k in ("raw", "shrunk", "fleet_average")},
        "mean_mae_small": {k: float(ya[f"mae_{k}_small"].mean()) for k in ("raw", "shrunk", "fleet_average")},
        "rows": ya.round(3).to_dict("records")}

    all_months = sorted(cells.month.unique())
    burn_in = max(SCREEN_BURN_IN, all_months.index(SCREEN_FROM)) if SCREEN_FROM in all_months else SCREEN_BURN_IN
    scr = shrinkage.screen(cells, window=SCREEN_WINDOW, burn_in=burn_in)
    rate = shrinkage.screen(cells, window=SCREEN_WINDOW, burn_in=burn_in, calibrate=False)
    scr.to_csv(TABLES / "early_warning_screen.csv", index=False)
    conf = shrinkage.confirm(scr, SCREEN_WINDOW)
    scores = shrinkage.score_flags(conf).assign(screen="proportion (same-window comparator)")
    scores_rate = shrinkage.score_flags(shrinkage.confirm(rate, SCREEN_WINDOW, outcome=scr)).assign(
        screen="rate (reference-month level)")
    pd.concat([scores, scores_rate]).to_csv(TABLES / "early_warning_scores.csv", index=False)
    first = (scr[scr.flag_eb].groupby("model").agg(first_flag=("month", "min"), months_flagged=("month", "size"))
             .join(scr.groupby("model").agg(months_screened=("month", "size"))).reset_index()
             .merge(tab[["model", "manufacturer", "drives", "eb_mean", "verdict"]], on="model", how="left")
             .sort_values(["first_flag", "model"]))
    first.to_csv(TABLES / "early_warning_first_flags.csv", index=False)
    months = sorted(scr.month.unique())
    emerging = first[first.first_flag > months[min(SCREEN_BURN_IN, len(months)) - 1]]   # not flagged in the first quarter screened
    fig_shrunk_ratios(tab)
    fig_screen(scr, rate)

    big = tab[(tab.drive_days >= MIN_MODEL_DRIVE_DAYS)]
    best_raw = big.sort_values("afr_pct").iloc[0]
    best_std = big.dropna(subset=["eb_mean"]).sort_values("eb_mean").iloc[0]
    sh = {"prior": prior, "age_ok_fleet_afr_pct": ok_afr, "half_split": split,
          "verdicts": tab.verdict.value_counts().to_dict(),
          "verdicts_big_models": big.verdict.value_counts().to_dict(),
          "best_raw": best_raw[["model", "failures", "afr_pct", "crude_eb_afr_pct", "crude_eb_lo", "crude_eb_hi",
                                "eb_mean", "eb_q025", "eb_q975"]].to_dict(),
          "best_standardized": best_std[["model", "failures", "afr_pct", "median_age_y", "eb_mean", "eb_q025",
                                         "eb_q975", "std_afr_pct"]].to_dict(),
          "small_models": big[big.failures < 10][["model", "failures", "afr_pct", "crude_eb_afr_pct", "smr",
                                                   "eb_mean", "raw_rank", "shrunk_std_rank"]].round(3).to_dict("records"),
          "rank_moves_ge5": int(((big.raw_rank - big.shrunk_std_rank).abs() >= 5).sum())}
    ew = {"window_months": SCREEN_WINDOW, "burn_in_months": burn_in, "months": months,
          "models_screened_per_month": scr.groupby("month").size().to_dict(),
          "flags_per_month": scr.groupby("month").flag_eb.sum().to_dict(),
          "flags_per_month_rate_screen": rate.groupby("month").flag_eb.sum().to_dict(),
          "scores": scores.round(4).to_dict("records"), "scores_rate_screen": scores_rate.round(4).to_dict("records"),
          "models_ever_flagged": int(len(first)),
          "emerging": emerging[["model", "first_flag", "months_flagged", "drives"]].to_dict("records"),
          "raw_only_flags": int((scr.flag_raw & ~scr.flag_eb).sum()), "eb_only_flags": int((~scr.flag_raw & scr.flag_eb).sum()),
          "last_month": scr[scr.month == months[-1]].sort_values("eb_mean", ascending=False)[
              ["model", "observed", "expected", "ratio", "eb_mean", "eb_q050", "flag_eb"]].head(10).round(3).to_dict("records")}
    return sh, ew


def fig_shrunk_ratios(tab: pd.DataFrame) -> None:
    """26: raw vs shrunk age-standardized failure ratio per model (models with a usable age)."""
    t = tab[(tab.drive_days >= MIN_MODEL_DRIVE_DAYS) & tab.eb_mean.notna()].sort_values("eb_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 0.34 * len(t) + 1.8))
    y = np.arange(len(t))
    for i, (_, r) in enumerate(t.iterrows()):
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        ax.plot([max(r.smr_lo, 0.02), r.smr_hi], [i - 0.18] * 2, color=NEUTRAL, lw=1.2)
        ax.scatter([max(r.smr, 0.02)], [i - 0.18], s=30, facecolor=SURFACE, edgecolor=NEUTRAL, linewidth=1.3, zorder=3)
        ax.plot([r.eb_q025, r.eb_q975], [i + 0.18] * 2, color=c, lw=2)
        ax.scatter([r.eb_mean], [i + 0.18], s=40, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=4)
    ax.axvline(1, color=TEXT_2, lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 12)
    plain_log_ticks(ax, [0.1, 0.25, 0.5, 1, 2, 4, 8], "x")
    ax.set_yticks(y, [f"{m}  ({int(f)})" for m, f in zip(t.model, t.age_ok_failures)], fontsize=8)
    ax.set_xlabel("failures ÷ failures expected for drives of the same ages (95% interval, log scale)")
    handles = [plt.Line2D([], [], color=MFR_COLOR[m], marker="o", lw=2, label=f"{m}, shrunk")
               for m in ("HGST", "Seagate", "Toshiba", "WDC") if m in set(t.manufacturer)]
    handles.append(plt.Line2D([], [], color=NEUTRAL, marker="o", markerfacecolor=SURFACE, lw=1.2, label="raw"))
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set_title("Model failure rates, age-standardized and shrunk toward the fleet (label: failures)", loc="left")
    fig.tight_layout()
    save(fig, "26_shrunk_model_ratios")


def fig_screen(scr: pd.DataFrame, rate: pd.DataFrame) -> None:
    """27: (a) monthly screen heat map, models ever flagged; (b) flags per month, proportion vs rate screen."""
    from matplotlib.colors import LinearSegmentedColormap

    dark = SURFACE != "#ffffff"
    # 1× must stand clear of the page, where cells with no data show through: a mid grey on a dark page
    mid = "#8a8f98" if dark else "#efefef"
    cmap = LinearSegmentedColormap.from_list("div", [SERIES[0], mid, SERIES[7]])
    flagged = scr.groupby("model").flag_eb.any()
    models = flagged[flagged].index
    order = (scr[scr.model.isin(models)].groupby("model").eb_mean.mean().sort_values(ascending=False).index)
    months = sorted(scr.month.unique())
    val = scr.pivot(index="model", columns="month", values="eb_mean").reindex(index=order, columns=months)
    flg = scr.pivot(index="model", columns="month", values="flag_eb").reindex(index=order, columns=months)
    fig = plt.figure(figsize=(13, 0.36 * len(order) + 2.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    z = np.log2(val.to_numpy(float).clip(1 / 8, 8))
    im = ax.imshow(np.ma.masked_invalid(z), cmap=cmap, vmin=-3, vmax=3, aspect="auto")
    yy, xx = np.nonzero(flg.fillna(False).to_numpy(bool))
    if dark:   # a dark dot with a light rim reads on the grey midpoint and on both colour ends
        ax.scatter(xx, yy, s=16, color=SURFACE, edgecolor=TEXT, linewidth=0.7, marker="o", zorder=3)
    else:
        ax.scatter(xx, yy, s=14, color=TEXT, marker="o", zorder=3)
    step = 1 if len(months) <= 18 else 6 if len(months) <= 48 else 12
    ax.set_xticks(range(0, len(months), step),
                  [np.datetime64(m, "M").astype(object).strftime("%b %Y") for m in months[::step]], rotation=90)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-3, -2, -1, 0, 1, 2, 3])
    cb.ax.set_yticklabels(["⅛×", "¼×", "½×", "1×", "2×", "4×", "8×"], fontsize=8)
    cb.outline.set_visible(False)
    ax.set_xlabel("window ending (3 months)")
    ax.set_title("Out of proportion for its age? Shrunk ratio, ● = flagged (EB05 > 1)", loc="left")
    ax2 = fig.add_subplot(gs[1])
    x = np.arange(len(months))
    p_ = scr.groupby("month").flag_eb.sum().reindex(months)
    r_ = rate.groupby("month").flag_eb.sum().reindex(months)
    ms = 6 if step == 1 else 2
    ax2.plot(x, p_.to_numpy(), "-o", color=SERIES[0], ms=ms, label="same-window comparator")
    ax2.plot(x, r_.to_numpy(), "-o", color=SERIES[1], ms=ms, label="earlier months' level")
    step2 = step if len(months) <= 18 else 2 * step   # the narrow panel takes half as many labels
    ax2.set_xticks(x[::step2], [np.datetime64(m, "M").astype(object).strftime("%b %Y") for m in months[::step2]],
                   rotation=90)
    ax2.set_ylim(0, max(p_.max(), r_.max()) + 3)
    ax2.set_ylabel("models flagged")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_title("Flags per month", loc="left")
    save(fig, "27_early_warning_screen")


CM_MIN_MODEL_FAILURES = 50      # models shown in the per-model catch and break-even tables
CM_MIN_MODEL_ALARMS = 100
CM_LATE_HAZARD_BIN = (180, 365)  # post-alarm hazard held constant beyond the data, for the false-alarm scale
CM_FTTI_D = 7                    # lead an alarm needs to allow a planned swap (the FMEA-MSR fault-tolerant time)
PREDICT_FIRST_YEAR = 2019        # first yearly prediction test set (2019-20): three train years before it
CM_FOLLOW_UP_D = 365             # full history: alarm -> failure linked within one year (catch and false alarms)
CM_HAZARD_BINS = (0, 7, 30, 90, 180, 365, 730, 1095, 1826)  # days since alarm, to 5 years


def cm_section(pcon, drives: pd.DataFrame) -> dict:
    """Condition-monitoring efficacy: applicability by model and age, polling interval x lead time, the risk after
    an alarm and when acting on it pays. Uses the whole fleet's pol table from alarms.build_policy."""
    drv, fail_alarms = cm_efficacy.summarize_drives(pcon)
    d0 = int(drv.first_day.min())
    f = cm_efficacy.failures(drv, d0).merge(drives[["serial_number", "exit_age_d", "age_ok"]], on="serial_number")
    f["age_band"] = pd.cut(f.exit_age_d / 365.25, cm_efficacy.AGE_BANDS)
    f["quarter"] = timeline.study_year(pd.Series(f.fail_day.astype("int64").to_numpy().astype("datetime64[D]"))).to_numpy() \
        if len(YEARS) > 1 else ((f.fail_day - d0) // 91).astype(int) + 1   # study year (full history) or quarter
    by_model = cm_efficacy.catch_table(f, "model", CM_MIN_MODEL_FAILURES).sort_values("catch")
    by_mfr = cm_efficacy.catch_table(f, "manufacturer")
    by_age = cm_efficacy.catch_table(f[f.age_ok], "age_band")
    by_age["age_band"] = by_age.age_band.astype(str)
    by_q = cm_efficacy.catch_table(f, "quarter")
    by_q = by_q[by_q.failures >= 100]
    fleet = cm_efficacy.catch_table(f.assign(all="fleet"), "all").iloc[0]
    age_or = cm_efficacy.age_effect(f, CM_MIN_MODEL_FAILURES)
    # catch with enough lead for a planned swap, for the FMEA-MSR monitoring ratings
    f["caught_ftti"] = f.first_alarm.notna() & (f.first_alarm <= f.fail_day - CM_FTTI_D)
    age_y = f.exit_age_d / 365.25

    def catch_ftti(mask) -> dict:
        s = f[mask]
        k, n = int(s.caught_ftti.sum()), int(len(s))
        lo, hi = cm_efficacy.wilson(k, n)
        return {"failures": n, "caught": k, "catch": k / n, "catch_lo": float(lo), "catch_hi": float(hi)}

    ftti = {"lead_d": CM_FTTI_D, "fleet": catch_ftti(f.serial_number.notna()),
            "media_precursor": catch_ftti(~f.silent), "no_precursor": catch_ftti(f.silent),
            "first_3_months": catch_ftti(f.age_ok & (age_y <= 0.25)), "past_5_years": catch_ftti(f.age_ok & (age_y > 5)),
            "by_model": {m: catch_ftti(f.model == m) for m in by_model.model}}
    age_or_ex = cm_efficacy.age_effect(f[f.model != by_model.model.iloc[0]], CM_MIN_MODEL_FAILURES)

    grid = cm_efficacy.poll_lead_grid(fail_alarms[fail_alarms.serial_number.isin(f.serial_number)], len(f),
                                      f.set_index("serial_number").fail_day)
    inc = cm_efficacy.incident_alarms(drv, d0)
    base = cm_efficacy.baseline_rate(drv)
    haz = cm_efficacy.post_alarm_hazard(inc, CM_HAZARD_BINS if len(YEARS) > 1 else (0, 7, 30, 90, 180, 365))
    risk = pd.concat([cm_efficacy.post_alarm_risk(inc, None, base).assign(by="all"),
                      cm_efficacy.post_alarm_risk(inc, "kind", base).assign(by="alarm type"),
                      cm_efficacy.post_alarm_risk(inc, "model", base, min_alarms=CM_MIN_MODEL_ALARMS)
                      .assign(by="model")], ignore_index=True)
    late = haz[(haz.from_d == CM_LATE_HAZARD_BIN[0]) & (haz.to_d == CM_LATE_HAZARD_BIN[1])].hazard.iloc[0]
    fa = cm_efficacy.false_alarm_scale(late, base, POLICY_HORIZON_Y)
    fa["scale"] = round(fa["scale"], 3)
    # later failure of 30-day "false alarms": alarmed drives that survived 30 days, over the following ~11 months
    s30 = inc[inc.t > 30]
    f_after30 = float(cm_efficacy.km_cdf(s30.t - 30, s30.event, [335])[0])

    by_model.to_csv(TABLES / "cm_catch_by_model.csv", index=False)
    pd.concat([by_mfr.assign(by="manufacturer").rename(columns={"manufacturer": "group"}),
               by_age.assign(by="age at failure").rename(columns={"age_band": "group"}),
               by_q.assign(by="study year" if len(YEARS) > 1 else "quarter").rename(columns={"quarter": "group"})],
              ignore_index=True).to_csv(TABLES / "cm_catch_by_group.csv", index=False)
    grid.pivot(index="poll_every_d", columns="min_lead_d", values="catch").to_csv(TABLES / "cm_polling_lead.csv")
    haz.to_csv(TABLES / "cm_post_alarm_hazard.csv", index=False)
    risk.to_csv(TABLES / "cm_post_alarm_risk.csv", index=False)
    fig_cm_applicability(by_model, by_age, fleet)
    fig_cm_action(haz, base, grid, risk)

    g = grid.set_index(["poll_every_d", "min_lead_d"]).catch
    worst = by_model.iloc[0]
    rk = risk.set_index(["by", "group"])
    return {
        "alarm_rule": cm_efficacy.ALARM, "failures_scored": int(len(f)), "catch": float(fleet["catch"]),
        "silent_share": float(fleet.silent_share), "median_lead_d": float(fleet.median_lead_d),
        "by_manufacturer": by_mfr.set_index("manufacturer")[["failures", "catch", "silent_share", "median_lead_d"]]
        .round(4).to_dict("index"),
        "by_age": by_age[["age_band", "failures", "catch", "catch_lo", "catch_hi", "silent_share", "median_lead_d"]]
        .round(4).to_dict("records"),
        "by_quarter": by_q[["quarter", "failures", "catch"]].round(4).to_dict("records"),
        "by_quarter_is": "study year" if len(YEARS) > 1 else "quarter",
        "follow_up_d": CM_FOLLOW_UP_D if len(YEARS) > 1 else None,
        "age_effect": age_or, "age_effect_excl_worst_catch_model": age_or_ex,
        "models": int(len(by_model)), "lowest_catch": worst[["model", "manufacturer", "failures", "catch", "catch_lo",
                                                             "catch_hi", "silent_share"]].to_dict(),
        "by_model": by_model[["model", "failures", "catch", "silent_share", "median_lead_d"]].round(4).to_dict("records"),
        "polling": {f"{k}d_poll_{L}d_lead": float(g[(k, L)]) for k in (1, 7, 14, 30) for L in (1, 7, 30)},
        "incident_alarms": int(len(inc)), "incident_alarms_failed": int(inc.event.sum()),
        "baseline_rate_per_y": base,
        "hazard_since_alarm": haz.round(4).to_dict("records"),
        "false_alarms_30d_failing_next_11m": f_after30,
        "risk_1y": {f"{b}: {n}": {k: float(v) for k, v in r[["alarms", "p_fail", "p_lo", "p_hi", "breakeven_cf_cp",
                                                              "breakeven_lo", "breakeven_hi"]].items()}
                    for (b, n), r in rk.iterrows()},
        "risk_1y_model_range": [float(risk[risk.by == "model"].p_fail.min()),
                                float(risk[risk.by == "model"].p_fail.max())],
        "false_alarm_scale": fa,
        "weekday_caught_vs_silent": cm_efficacy.weekday_test(f),
        "lowest_catch_median_age_y": float(f[(f.model == worst.model) & f.age_ok].exit_age_d.median() / 365.25),
        "catch_ftti": ftti,
    }


def fig_cm_applicability(by_model: pd.DataFrame, by_age: pd.DataFrame, fleet: pd.Series) -> None:
    """28: (a) share of failures caught by the alarm, and never warned, per model; (b) the same by age at failure."""
    fig = plt.figure(figsize=(13, 0.34 * len(by_model) + 2.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    t = by_model.reset_index(drop=True)
    for i, r in t.iterrows():
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        ax.plot([100 * r.catch_lo, 100 * r.catch_hi], [i, i], color=c, lw=2)
        ax.scatter([100 * r["catch"]], [i], s=42, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.scatter([100 * r.silent_share], [i], s=34, facecolor=SURFACE, edgecolor=NEUTRAL, linewidth=1.3, zorder=3)
    ax.axvline(100 * fleet["catch"], color=TEXT_2, lw=1.2, ls="--")
    ax.text(100 * fleet["catch"] - 1, len(t) - 0.4, f"fleet {100 * fleet['catch']:.0f} % caught", color=TEXT_2,
            fontsize=8, ha="right", va="bottom")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(t) + 0.2)
    ax.set_yticks(range(len(t)), [f"{m}  ({int(n)})" for m, n in zip(t.model, t.failures)], fontsize=8)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("share of the model's failures (label: failures)")
    handles = [plt.Line2D([], [], color=MFR_COLOR[m], marker="o", lw=2, label=m)
               for m in ("HGST", "Seagate", "Toshiba", "WDC") if m in set(t.manufacturer)]
    handles.append(plt.Line2D([], [], color=NEUTRAL, marker="o", markerfacecolor=SURFACE, lw=0,
                              label="never showed a media error"))
    # below the axis, in one row: inside, it sat on the model rows
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=len(handles),
              title="filled: alarmed before failure (95% CI), colored by manufacturer", title_fontsize=8,
              handletextpad=0.4, columnspacing=1.2)
    ax.set_title("Which drive models can SMART monitoring protect?", loc="left")
    ax2 = fig.add_subplot(gs[1])
    a = by_age.reset_index(drop=True)
    x = np.arange(len(a))
    ax2.fill_between(x, 100 * a.catch_lo, 100 * a.catch_hi, color=SERIES[0], alpha=0.18, lw=0)
    ax2.plot(x, 100 * a["catch"], "-o", color=SERIES[0], lw=2, ms=6, label="alarmed before failure (95% CI)")
    ax2.plot(x, 100 * a.silent_share, "-o", color=NEUTRAL, lw=2, ms=6, markerfacecolor=SURFACE,
             label="never showed a media error")
    labels = {"(0.0, 0.25]": "< 3 mo", "(0.25, 1.0]": "3–12 mo", "(1.0, 3.0]": "1–3 y", "(3.0, 5.0]": "3–5 y",
              "(5.0, 7.0]": "5–7 y", "(7.0, 10.0]": "7–10 y", "(10.0, 40.0]": "10+ y"}
    ax2.set_xticks(x, [f"{labels.get(b, b)}\n({int(n)})" for b, n in zip(a.age_band, a.failures)], fontsize=8)
    ax2.set_ylim(0, 100)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax2.set_xlabel("age at failure (failures)")
    ax2.set_ylabel("share of failures")
    ax2.set_title("Wear-out warns, early failures don't", loc="left")
    ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.095), ncol=1)
    save(fig, "28_cm_applicability")


def fig_cm_action(haz: pd.DataFrame, base: float, grid: pd.DataFrame, risk: pd.DataFrame) -> None:
    """29: (a) failure rate by time since the first alarm; (b) catch vs polling interval and required lead;
    (c) break-even Cf/Cp for replacing on the alarm, by alarm type and model."""
    r = risk[risk.by != "all"].copy()
    r = pd.concat([r[r.by == "alarm type"], r[r.by == "model"].sort_values("breakeven_cf_cp")])
    fig = plt.figure(figsize=(14, max(6.2, 0.3 * len(r) + 2.4)))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.45, wspace=0.42)
    # (a)
    ax = fig.add_subplot(gs[0, 0])
    for _, h in haz.iterrows():
        ax.plot([h.from_d, h.to_d], [100 * h.hazard] * 2, color=SERIES[7], lw=2.4, solid_capstyle="butt")
        ax.fill_between([h.from_d, h.to_d], 100 * h.hazard_lo, 100 * h.hazard_hi, color=SERIES[7], alpha=0.18, lw=0)
    ax.axhline(100 * base, color=NEUTRAL, ls="--", lw=1.2)
    ax.text(360, 100 * base * 1.25, f"never alarmed: {100 * base:.2f} % a year", color=TEXT_2, fontsize=8,
            ha="right", va="bottom")
    ax.set_yscale("log")
    plain_log_ticks(ax, [0.2, 0.5, 1, 2, 5, 10, 20, 50], "y")
    ax.set_xlim(0, 365)
    ax.set_xticks([0, 30, 90, 180, 365])
    ax.set_xlabel("days since the drive's first alarm")
    ax.set_ylabel("failure rate, % a year (log)")
    ax.set_title("After an alarm, risk stays high", loc="left")
    # (b)
    ax = fig.add_subplot(gs[1, 0])
    for j, L in enumerate((1, 7, 30)):
        g = grid[grid.min_lead_d == L].sort_values("poll_every_d")
        ax.plot(g.poll_every_d, 100 * g["catch"], "-o", color=SERIES[j], lw=2, ms=6, label=f"act ≥ {L} d before failure")
    ax.set_xscale("log")
    plain_log_ticks(ax, [1, 2, 3, 7, 14, 30], "x")
    ax.set_ylim(50, 85)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_xlabel("SMART read every … days")
    ax.set_ylabel("failures caught")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Weekly polling loses little", loc="left")
    # (c)
    ax = fig.add_subplot(gs[:, 1])
    y = np.arange(len(r))
    for i, (_, q) in enumerate(r.iterrows()):
        c = SERIES[1] if q.by == "alarm type" else SERIES[0]
        hi = min(q.breakeven_hi, 200)
        ax.plot([q.breakeven_lo, hi], [i, i], color=c, lw=2)
        ax.scatter([min(q.breakeven_cf_cp, 200)], [i], s=40, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=4)
    ax.axvline(BASE_COST_RATIO, color=TEXT_2, ls="--", lw=1.2)
    ax.text(BASE_COST_RATIO * 1.05, -0.9, f"base case {BASE_COST_RATIO}", color=TEXT_2, fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1.5, 200)
    plain_log_ticks(ax, [2, 5, 10, 20, 50, 100], "x")
    ax.set_ylim(len(r) - 0.4, -1.2)
    ax.set_yticks(y, [f"{g}  ({100 * p:.0f} %)" for g, p in zip(r.group, r.p_fail)], fontsize=8)
    ax.set_xlabel("replace on alarm if Cf/Cp is above … (95% CI, log)")
    ax.set_title("When replacing on an alarm pays\n(label: P(fail within a year of the alarm))", loc="left")
    save(fig, "29_cm_when_to_act")


IMP_BASE_REBUILD_DAYS = 7.0
IMP_RANGES = {"rebuild_days": (1.0, 14.0), "cluster_weeks": (0.0, 8.0),   # swept: not in the data
              "ure_per_bit": (1e-16, 1e-14), "drive_tb": (8.0, 26.0)}     # datasheet classes; fleet capacities
IMP_LABELS = {"afr": "AFR", "rebuild_days": "rebuild time", "tau2": "one batch per group (τ²)",
              "cluster_weeks": "cluster weeks a year", "ure_per_bit": "unreadable-sector rate", "drive_tb": "drive capacity"}


def importance_section(M: dict) -> dict:
    """Birnbaum-family importance measures for the redundancy model: levers on one scale (elasticity / DIM and
    realistic ranges), a weak drive in a group, degraded groups (joint importance), and how groups are filled."""
    red = M["redundancy"]
    lam, tau2, rr = red["rates"]["fleet"], red["tau2"], red["cluster_rr"]
    W = IMP_BASE_REBUILD_DAYS
    mt = pd.read_csv(TABLES / "model_ratios_shrunk.csv")
    big = mt[mt.drives >= 5000]
    best = big.loc[big.afr_pct.idxmin()]
    lam_best, lam_worst = float(best.afr_pct) / 100, red["rates"]["worst large model"]
    h = pd.DataFrame(M["cm_efficacy"]["hazard_since_alarm"])
    h90 = h[h.to_d <= 90]
    lam_alarm = float(h90.failures.sum() / h90.drive_years.sum())   # first 90 days after a drive's first alarm

    lev, comp, deg, joint, asg, contrib = [], [], [], [], [], []
    models = mt.assign(afr=mt.crude_eb_afr_pct / 100)[["model", "drives", "afr"]]
    for lay, (k, m) in redundancy.LAYOUTS.items():
        n = k + m
        base = dict(layout=lay, afr=lam, rebuild_days=W, tau2=tau2, cluster_weeks=red["cluster_weeks"], cluster_rr=rr)
        rng = {"afr": (lam_best, lam_worst), "rebuild_days": IMP_RANGES["rebuild_days"], "tau2": (0.0, tau2),
               "cluster_weeks": IMP_RANGES["cluster_weeks"]}
        lev.append(importance.lever_table(importance.group_loss, base, rng).assign(layout=lay, metric="group loss"))
        sb = dict(layout=lay, afr=lam, rebuild_days=W, ure_per_bit=1e-15, drive_tb=float(URE_DRIVE_TB))
        rng2 = {"afr": (lam_best, lam_worst), "rebuild_days": IMP_RANGES["rebuild_days"],
                "ure_per_bit": IMP_RANGES["ure_per_bit"], "drive_tb": IMP_RANGES["drive_tb"]}
        lev.append(importance.lever_table(importance.stripe_loss, sb, rng2).assign(layout=lay, metric="stripe loss"))
        w0 = importance.loss_frequency(np.full(n, lam), m, W)
        for name, special in (("alarmed drive", lam_alarm), ("worst-model drive", lam_worst),
                              ("best-model drive", lam_best)):
            lams = np.r_[[special], np.full(n - 1, lam)]
            c = importance.component_measures(lams, m, W)
            row = {"layout": lay, "scenario": name, "afr": special, "loss_multiplier": importance.loss_frequency(lams, m, W) / w0}
            for col in ("birnbaum", "criticality", "fussell_vesely", "raw", "rrw", "trigger_share"):
                row[f"{col}_special"], row[f"{col}_ordinary"] = float(c[col].iloc[0]), float(c[col].iloc[1])
                row[f"{col}_ratio"] = row[f"{col}_special"] / row[f"{col}_ordinary"]
            comp.append(row)
        joint.append({"layout": lay, **importance.joint_importance(np.full(n, lam), m, W)})
        for d_ in range(1, m + 2):
            deg.append({"layout": lay, "drives_down": d_, "p_loss_before_rebuild": importance.p_loss_degraded(n, m, lam, W, d_)})
        deg.append({"layout": lay, "drives_down": 0, "p_loss_before_rebuild": w0 * W / 365.25})
        a = importance.assignment(models, lay, W, tau2)
        asg.append(a)
        per = models.assign(groups=models.drives / n,
                            loss=[g_ * redundancy.p_loss(n, m, l_, W) for g_, l_ in zip(models.drives / n, models.afr)])
        contrib.append(per.assign(layout=lay, share=per.loss / per.loss.sum()).sort_values("share", ascending=False))
    lev, comp, deg, joint = (pd.concat(lev, ignore_index=True), pd.DataFrame(comp), pd.DataFrame(deg),
                             pd.DataFrame(joint))
    deg = deg.sort_values(["layout", "drives_down"]).reset_index(drop=True)
    asg, contrib = pd.concat(asg, ignore_index=True), pd.concat(contrib, ignore_index=True)
    lev.to_csv(TABLES / "importance_levers.csv", index=False)
    comp.to_csv(TABLES / "importance_components.csv", index=False)
    deg.to_csv(TABLES / "importance_degraded.csv", index=False)
    joint.to_csv(TABLES / "importance_joint.csv", index=False)
    asg.to_csv(TABLES / "importance_assignment.csv", index=False)
    contrib.to_csv(TABLES / "importance_assignment_models.csv", index=False)
    fig_levers(lev)
    fig_component_importance(comp, deg, asg)

    c17 = contrib[contrib.layout == "17+3"]
    return {
        "base": {"afr": lam, "rebuild_days": W, "tau2": tau2, "cluster_weeks": red["cluster_weeks"], "cluster_rr": rr},
        "afr_range": {"best_large_model": best.model, "best": lam_best, "worst_large_model": red["worst_large_model"],
                      "worst": lam_worst},
        "alarmed_drive_afr": lam_alarm,
        "levers": lev[["layout", "metric", "parameter", "low", "high", "metric_base", "factor_low", "factor_high",
                       "elasticity", "dim"]].to_dict("records"),
        "components": comp.to_dict("records"),
        "joint": joint.to_dict("records"),
        "degraded": deg.to_dict("records"),
        "assignment": asg[["layout", "filling", "loss_events_per_year", "vs_mixed"]].to_dict("records"),
        "fleet_groups_17_3": float(asg[asg.layout == "17+3"].groups.iloc[0]),
        "top_models_17_3": c17.head(5)[["model", "drives", "afr", "share"]].to_dict("records"),
        "models_for_half_17_3": int((c17.share.cumsum() < 0.5).sum() + 1),
        "drive_share_of_those": float(c17.drives.head(int((c17.share.cumsum() < 0.5).sum() + 1)).sum() / c17.drives.sum()),
    }


def fig_levers(lev: pd.DataFrame) -> None:
    """30: each lever's realistic range, as a factor on the loss probability (tornado), per layout and metric."""
    lays = list(redundancy.LAYOUTS)
    fig, axes = plt.subplots(2, len(lays), figsize=(14, 6.6), sharex="row")
    for r, (metric, title) in enumerate((("group loss", "Whole-group loss"),
                                         ("stripe loss", "Stripe loss from an unreadable sector"))):
        for c, lay in enumerate(lays):
            ax = axes[r, c]
            t = lev[(lev.layout == lay) & (lev.metric == metric)].reset_index(drop=True)
            t = t.iloc[np.argsort(-np.log(t.factor_high / t.factor_low).to_numpy())].reset_index(drop=True)
            for i, q in t.iterrows():
                ax.barh(i, np.log10(q.factor_low), color=SERIES[0], height=0.55)
                ax.barh(i, np.log10(q.factor_high), color=SERIES[7], height=0.55)
                ax.text(max(np.log10(q.factor_high), 0) + 0.08, i, f"e = {q.elasticity:.1f}", va="center",
                        fontsize=8, color=TEXT_2)
            ax.axvline(0, color=TEXT, lw=1)
            ax.set_axisbelow(True)
            ax.set_yticks(range(len(t)), [f"{IMP_LABELS[p]}" for p in t.parameter], fontsize=8)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{title}, {lay}" if c == 0 else lay, loc="left", fontsize=10 if c else 11)
        lo = np.floor(np.log10(lev[lev.metric == metric].factor_low.min()))
        hi = np.ceil(np.log10(lev[lev.metric == metric].factor_high.max())) + 0.6
        axes[r, 0].set_xlim(lo, hi)
        ticks = np.arange(lo, np.ceil(hi))
        for ax in axes[r]:
            ax.set_xticks(ticks, ["1×" if t_ == 0 else f"$10^{{{int(t_)}}}$" for t_ in ticks], fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("annual risk ÷ base case (log)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0], label="lever at its best"),
               plt.Rectangle((0, 0), 1, 1, color=SERIES[7], label="lever at its worst")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Which redundancy lever matters most: each over its realistic range (e = elasticity at the base case)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "30_redundancy_levers")


def fig_component_importance(comp: pd.DataFrame, deg: pd.DataFrame, asg: pd.DataFrame) -> None:
    """31: (a) one weak drive in a 17+3 group: importance measures relative to an ordinary drive; (b) loss before the
    rebuild finishes, by drives already down; (c) fleet losses by how groups are filled."""
    fig = plt.figure(figsize=(14, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    meas = [("birnbaum", "Birnbaum"), ("raw", "risk achievement worth"), ("criticality", "criticality ≈ Fussell–Vesely"),
            ("rrw", "risk reduction worth")]
    c = comp[comp.layout == "17+3"].set_index("scenario")
    scen = [("alarmed drive", SERIES[7]), ("worst-model drive", SERIES[3]), ("best-model drive", SERIES[0])]
    for j, (s_, col) in enumerate(scen):
        for i, (k_, _) in enumerate(meas):
            ax.scatter([c.loc[s_, f"{k_}_ratio"]], [i + (j - 1) * 0.22], s=46, color=col, edgecolor=SURFACE,
                       linewidth=1.2, zorder=3, label=f"{s_} ({100 * c.loc[s_, 'afr']:.1f} %/yr)" if i == 0 else None)
    ax.axvline(1, color=TEXT_2, lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 13)
    plain_log_ticks(ax, [0.1, 0.2, 0.5, 1, 2, 5, 10], "x")
    ax.set_yticks(range(len(meas)), [lab for _, lab in meas], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("measure for that drive ÷ measure for an ordinary drive (log)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    ax.set_title("One unusual drive in a 17+3 group", loc="left")
    ax = fig.add_subplot(gs[1])
    for j, lay in enumerate(redundancy.LAYOUTS):
        g = deg[(deg.layout == lay) & (deg.drives_down >= 1) & (deg.p_loss_before_rebuild < 1)]
        ax.plot(g.drives_down, g.p_loss_before_rebuild, "-o", color=SERIES[j], lw=2, ms=6, label=lay)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("drives already down in the group")
    ax.set_ylabel("P(data loss before the rebuild finishes)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"A degraded group ({IMP_BASE_REBUILD_DAYS:.0f}-day rebuild)", loc="left")
    ax = fig.add_subplot(gs[2])
    fills = ["models mixed across groups", "one model per group, batches mixed", "one model and one batch per group"]
    lays = list(redundancy.LAYOUTS)
    x = np.arange(len(lays))
    for j, f_ in enumerate(fills):
        v = [asg[(asg.layout == l_) & (asg.filling == f_)].vs_mixed.iloc[0] for l_ in lays]
        ax.bar(x + (j - 1) * 0.26, v, width=0.24, color=[NEUTRAL, SERIES[1], SERIES[7]][j], label=f_,
               edgecolor=SURFACE, linewidth=1.5)
        for xi, vi in zip(x, v):
            if j:
                ax.text(xi + (j - 1) * 0.26, vi * 1.12, f"{vi:.0f}×", ha="center", fontsize=8, color=TEXT)
    ax.set_yscale("log")
    ax.set_xticks(x, lays)
    ax.set_ylabel("fleet data-loss events ÷ mixed groups (log)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_ylim(0.5, asg.vs_mixed.max() * 12)
    ax.set_title("How groups are filled", loc="left")
    save(fig, "31_redundancy_component_importance")


# ------------------------------------------------------------------------------- AIAG-VDA FMEA-MSR

FMEA_REBUILD_DAYS = 7.0
FMEA_FAST_REBUILD_DAYS = 1.0
FMEA_LAYOUTS = ("17+3", "8+2")
FMEA_SURVIVE = 0.95        # a critical rebuild meets an unreadable sector at most 5 % of the time: M3
FMEA_AP_COLOR = {"n/a": "#9aa0a6", "H": SERIES[7], "M": SERIES[3], "L": SERIES[2]}


def fmea_group_rows(M: dict, rebuild_days: float, ure_per_bit: float | None) -> list[dict]:
    """Group-level failure chains: a group has all its parity in use (cause); effects are the loss of the whole group
    (another drive fails before the rebuild ends) and of a stripe (an unreadable sector on a surviving drive).
    ure_per_bit None: the rate at which the critical rebuild survives FMEA_SURVIVE of the time (scrubbing)."""
    afr_ = M["fleet"]["afr_pct"] / 100
    r = M["redundancy"]
    tau2 = M["batches"]["install cohort"]["tau2_pooled"]
    rows = []
    for lay in FMEA_LAYOUTS:
        k, m = redundancy.LAYOUTS[lay]
        n = k + m
        groups = M["fleet"]["drives"] / n
        bits = k * r["drive_tb"] * 1e12 * 8
        ure = fmea.ure_rate_for(FMEA_SURVIVE, bits) if ure_per_bit is None else ure_per_bit
        # annual probability that a group has all m parity drives down at once (batch correlation and a cluster)
        reach = redundancy.p_loss_frailty(n, m - 1, afr_, rebuild_days, tau2, cluster_rr=r["cluster_rr"],
                                          cluster_weeks=r["cluster_weeks"])
        p_deg = importance.p_loss_degraded(n, m, afr_, rebuild_days, m)
        p_ure = redundancy.ure_probability(k * r["drive_tb"], ure)
        common = {"focus": f"{lay} group", "mode": "all parity in use", "cause": "concurrent drive failures",
                  "severity": 10, "p_item": fmea.life_probability(reach), "fleet_items": groups,
                  "monitoring_control": f"shard loss detected at once; rebuild in {rebuild_days:g} d",
                  "rebuild_days": rebuild_days, "ure_per_bit": ure}
        rows.append({**common, "id": f"G{lay}-a", "effect": "whole group lost: another drive fails first",
                     "monitored": 1 - p_deg,
                     "basis": f"{reach * groups:.2g} groups a year use all parity; {100 * p_deg:.2g} % lose "
                              f"another drive before the {rebuild_days:g}-day rebuild ends"})
        rows.append({**common, "id": f"G{lay}-b", "effect": "stripe lost: unreadable sector during the rebuild",
                     "monitored": 1 - p_ure,
                     "basis": f"reading {k} × {r['drive_tb']:g} TB at {ure:.1g}/bit meets an unreadable sector "
                              f"{100 * p_ure:.0f} % of the time"})
    return rows


def fmea_section(M: dict) -> dict:
    """AIAG-VDA FMEA-MSR of the fleet in service: drive-level and group-level failure chains, with frequency and
    monitoring rated from the measured rates and catch, Action Priority, the RPN for comparison, and the
    re-rating after the actions the data support (step 6)."""
    afr_ = M["fleet"]["afr_pct"] / 100
    n_drives = M["fleet"]["drives"]
    cm = M["cm_efficacy"]
    ft = cm["catch_ftti"]
    sil = cm["silent_share"]
    band = M["idema_r2_98"]["fleet"]
    am = pd.read_csv(TABLES / "afr_by_model.csv").set_index("model")
    life = fmea.life_probability
    low_catch = cm["lowest_catch"]["model"]
    worst = M["importance"]["afr_range"]["worst_large_model"]
    early, old = band["0-3 mo"]["afr_pct"] / 100, band["5 y+ (beyond R2-98)"]["afr_pct"] / 100
    drive = {"focus": "drive", "mode": "drive fails in service", "severity": 5,
             "effect": "unplanned failure: reduced parity until rebuilt",
             "monitoring_control": f"SMART read daily; swap on the first alarm ≥ {ft['lead_d']} d ahead",
             "fleet_items": n_drives}

    def pct(x):
        return f"{100 * x:.0f} %"

    rows = [
        {**drive, "id": "D1", "cause": "media degradation with a SMART precursor", "p_item": life(afr_ * (1 - sil)),
         "monitored": ft["media_precursor"]["catch"],
         "basis": f"AFR {100 * afr_:.2f} %, {pct(1 - sil)} with a media-error precursor; "
                  f"{pct(ft['media_precursor']['catch'])} of them alarmed in time"},
        {**drive, "id": "D2", "cause": "failure with no SMART precursor (heads, electronics)",
         "p_item": life(afr_ * sil), "monitored": ft["no_precursor"]["catch"],
         "basis": f"{pct(sil)} of failures; {pct(ft['no_precursor']['catch'])} alarmed in time"},
        {**drive, "id": "D3", "cause": "early-life defect (first 3 months)", "p_item": life(early, 0.25),
         "monitored": ft["first_3_months"]["catch"],
         "basis": f"{100 * early:.2f} % AFR in the first 3 months; {pct(ft['first_3_months']['catch'])} alarmed in time"},
        {**drive, "id": "D4", "cause": "wear-out (kept past 5 years)", "p_item": life(old),
         "monitored": ft["past_5_years"]["catch"],
         "basis": f"{100 * old:.2f} % AFR past 5 years, for 5 more years; "
                  f"{pct(ft['past_5_years']['catch'])} alarmed in time"},
    ]
    # the model SMART protects least, and the large model that fails most; one row when they are the same model
    weak = [(low_catch, "lowest catch")] + ([(worst, "highest AFR")] if worst != low_catch else [])
    for i, (m, why) in enumerate(weak):
        why = "highest AFR, lowest catch" if len(weak) == 1 else why
        rows.append({**drive, "id": f"D{5 + i}", "cause": f"design weakness: {m} ({why})",
                     "p_item": life(am.loc[m, "afr_pct"] / 100), "monitored": ft["by_model"][m]["catch"],
                     "basis": f"AFR {am.loc[m, 'afr_pct']:.1f} %; {pct(ft['by_model'][m]['catch'])} alarmed in time"})
    rows += fmea_group_rows(M, FMEA_REBUILD_DAYS, M["redundancy"]["ure_per_bit"])
    ws = fmea.score(rows)

    # step 6: re-rate the group chains after the actions the analysis can quantify
    fast = fmea.score(fmea_group_rows(M, FMEA_FAST_REBUILD_DAYS, M["redundancy"]["ure_per_bit"]))
    both = fmea.score(fmea_group_rows(M, FMEA_FAST_REBUILD_DAYS, None))
    act = ws[ws.focus != "drive"][["id", "focus", "effect", "S", "F", "M", "AP", "RPN"]].merge(
        fast[["id", "F", "M", "AP"]].rename(columns={"F": "F_fast", "M": "M_fast", "AP": "AP_fast"}), on="id").merge(
        both[["id", "F", "M", "AP", "ure_per_bit"]].rename(columns={"F": "F_both", "M": "M_both", "AP": "AP_both",
                                                                    "ure_per_bit": "ure_needed"}), on="id")
    ws["AP_after"] = ws.id.map(act.set_index("id").AP_both).fillna(ws.AP)

    # rows whose RPN order contradicts their AP order
    rank = {"n/a": 3, "L": 0, "M": 1, "H": 2}
    conflicts = [(a.id, b.id) for _, a in ws.iterrows() for _, b in ws.iterrows()
                 if a.RPN > b.RPN and rank[a.AP] < rank[b.AP]]

    ws.to_csv(TABLES / "fmea_worksheet.csv", index=False)
    act.to_csv(TABLES / "fmea_actions.csv", index=False)
    scales = pd.concat([
        pd.DataFrame([{"scale": "S", "rating": k, "criterion": v} for k, v in fmea.SEVERITY.items()]),
        pd.DataFrame([{"scale": "F", "rating": r, "criterion": t} for r, _, t in fmea.FREQUENCY + fmea.FREQUENCY_FLEET]),
        pd.DataFrame([{"scale": "M", "rating": r, "criterion": t} for r, _, t in fmea.MONITORING]
                     + [{"scale": "M", "rating": fmea.MONITORING_NONE[0], "criterion": fmea.MONITORING_NONE[1]}]),
    ], ignore_index=True)
    scales.to_csv(TABLES / "fmea_scales.csv", index=False)
    fig_fmea(ws)

    keep = ["id", "focus", "cause", "effect", "S", "F", "M", "AP", "AP_after", "RPN", "p_item", "expected_in_fleet",
            "monitored", "basis"]
    return {
        "life_y": fmea.LIFE_Y, "ftti_d": ft["lead_d"], "rebuild_days": FMEA_REBUILD_DAYS,
        "worksheet": ws[keep].to_dict("records"),
        "ap_counts": ws.AP.value_counts().to_dict(),
        "ap_after_counts": ws.AP_after.value_counts().to_dict(),
        "actions": act.to_dict("records"),
        "ure_needed": {lay: float(act[act.id == f"G{lay}-b"].ure_needed.iloc[0]) for lay in FMEA_LAYOUTS},
        "rpn_conflicts": len(conflicts), "rpn_conflict_pairs": conflicts[:20],
    }


def _ink(hex_color: str) -> str:
    """Dark or light text for a filled cell, by the fill's relative luminance."""
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lum = sum(w * (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
              for w, c in zip((0.2126, 0.7152, 0.0722), rgb))
    return "#191919" if lum > 0.36 else "#ffffff"


def _mix(a: str, b: str, t: float) -> str:
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def fig_fmea(ws: pd.DataFrame, meas: pd.DataFrame | None = None, act: pd.DataFrame | None = None) -> None:
    """32: (a) the FMEA-MSR worksheet: S, F, M shaded by rating, Action Priority now and after the actions the data
    support; with meas, the group chains also on the fault tree's measured inputs, and the Action Priority after a
    1-day rebuild and the 30-day repair deadline; (b) the RPN of the same rows, coloured by Action Priority."""
    from matplotlib.patches import Rectangle
    ws = ws.copy()
    if meas is not None:
        for c in ("F", "M", "AP"):
            ws[f"{c}_meas"] = ws.id.map(meas[c]).fillna(ws[c])
        ws["AP_after"] = ws.id.map(act.AP_both).fillna(ws.AP)
        ws["F_meas"], ws["M_meas"] = ws.F_meas.astype(int), ws.M_meas.astype(int)
        cols = [("S", "S"), ("F", "F"), ("M", "M"), ("AP", "AP"), ("F_meas", "F"), ("M_meas", "M"),
                ("AP_meas", "AP"), ("AP_after", "AP after\nactions")]
    else:
        cols = [("S", "S"), ("F", "F"), ("M", "M"), ("AP", "AP"), ("AP_after", "AP after\nactions")]
    fig = plt.figure(figsize=(14.5 if meas is not None else 14, 0.52 * len(ws) + 1.6 + (0.3 if meas is not None else 0)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25 if meas is not None else 1.0, 0.8 if meas is not None else 0.9],
                          wspace=0.05)
    ax = fig.add_subplot(gs[0])
    for i, r in ws.reset_index(drop=True).iterrows():
        for j, (c, _) in enumerate(cols):
            v = r[c]
            fill = FMEA_AP_COLOR[v] if c.startswith("AP") else _mix(SURFACE, SERIES[0], 0.08 + 0.92 * (v - 1) / 9)
            ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, color=fill, lw=0))
            ax.text(j + 0.5, i + 0.5, str(v), ha="center", va="center", fontsize=10, fontweight="bold",
                    color=_ink(fill))
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(ws), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))], [lab for _, lab in cols], fontsize=9)
    ax.xaxis.tick_top()
    labels = [(f"{r.focus}: " + r.effect.split(":")[0]) if r.focus != "drive" else f"{r.id}  {r.cause}"
              for r in ws.itertuples()]
    ax.set_yticks([i + 0.5 for i in range(len(ws))], labels, fontsize=9)
    ax.tick_params(length=0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    n_drive = int((ws.focus == "drive").sum())
    ax.axhline(n_drive, color=TEXT_2, lw=1)
    if meas is not None:
        for x0, x1, lab in ((1, 4, "as scoped: 7-day rebuild,\ndatasheet error rate"),
                            (4, 7, "measured: 4-day window,\ntome correlation, pending sectors")):
            ax.annotate("", xy=(x0 + 0.08, -0.95), xytext=(x1 - 0.08, -0.95), annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=1))
            ax.text((x0 + x1) / 2, -1.05, lab, ha="center", va="bottom", fontsize=8, color=TEXT_2,
                    clip_on=False)
        ax.axvline(4, color=SURFACE, lw=3)
        ax.axvline(7, color=SURFACE, lw=3)
    ax.set_title("FMEA-MSR worksheet, scored from the data", loc="left", pad=88 if meas is not None else 28)

    ax = fig.add_subplot(gs[1])
    y = np.arange(len(ws)) + 0.5
    ax.set_axisbelow(True)
    ax.barh(y, ws.RPN, height=0.62, color=[FMEA_AP_COLOR[a] for a in ws.AP], edgecolor=SURFACE, linewidth=1.5)
    for yi, v in zip(y, ws.RPN):
        ax.text(v + 6, yi, f"{v}", va="center", fontsize=9, color=TEXT)
    ax.set_ylim(len(ws), 0)
    ax.set_yticks([])
    ax.axhline(n_drive, color=TEXT_2, lw=1)
    ax.set_xlim(0, ws.RPN.max() * 1.15)
    ax.set_xlabel("RPN = S × F × M")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FMEA_AP_COLOR[k], label=f"AP {lab}") for k, lab in
                       (("H", "High"), ("M", "Medium"), ("L", "Low"))],
              loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=9)
    ax.set_title("The RPN would rank the same rows differently\n(as scoped)" if meas is not None else
                 "The RPN would rank the same rows differently", loc="left", pad=88 if meas is not None else 28)
    save(fig, "32_fmea_worksheet")


# ------------------------------------------------------------------------------- latent sector errors (SMART 197)

LSE_MIN_MODEL_DAYS = 2_000_000
LSE_DEADLINES = (1, 3, 7, 14, 30, 60, 90, 180, 365)
LSE_STATUS = (("pending", "still pending", SERIES[3]), ("cleared", "cleared", SERIES[2]),
              ("failed", "drive failed", SERIES[7]), ("removed", "drive removed", NEUTRAL))


def lse_section(M: dict, drives: pd.DataFrame) -> dict:
    """Pending sectors (SMART 197) as a measurement of latent sector errors: prevalence by model and age, what
    happens to an episode, and what a critical rebuild meets, against the datasheet limit the redundancy model and
    the FMEA use; then the repair deadline that would meet the FMEA's target."""
    con = alarms.connect()
    dd, dr = PROC / "drive_days.parquet", PROC / "drives.parquet"
    cells, per = lse.daily_summary(con, dd, dr)
    rows = lse.positive_drive_days(con, dd, dr)
    lby = lse.by_study_year(con, dd, dr)
    con.close()
    lby.insert(1, "label", lby.study_year.map(timeline.label))
    lby.to_csv(TABLES / "lse_by_year.csv", index=False)
    last = int((pd.Timestamp(drives.last_date.max()) - pd.Timestamp("1970-01-01")).days)
    ep = lse.episodes(rows, drives.set_index("serial_number").event.astype(bool), last)
    inc = ep[ep.incident]
    dur, ended = inc.dur.to_numpy(), (inc.outcome != "open").to_numpy()

    tot = cells[["days", "pos_days", "risk_days", "onsets"]].sum()
    prev, prev_lo, prev_hi = lse.ratio_ci(per.pos_days, per.days)
    onset_rate = float(tot.onsets / tot.risk_days * lse.Y)
    cap = drives.groupby("model").capacity_tb.first()
    mean_cap = float((per.days * per.model.map(cap)).sum() / per.days.sum())
    ure = M["redundancy"]["ure_per_bit"]

    def table(by: str) -> pd.DataFrame:
        g = per.groupby(by)
        t = pd.DataFrame([{by: k, "drives": len(x), "days": int(x.days.sum()),
                           **dict(zip(("prevalence", "lo", "hi"), lse.ratio_ci(x.pos_days, x.days)))}
                          for k, x in g])
        c = cells.groupby(by)[["risk_days", "onsets"]].sum()
        t["onsets_per_100_drive_years"] = t[by].map(100 * c.onsets / c.risk_days * lse.Y)
        return t

    by_model = table("model")
    by_model = by_model[by_model.days >= LSE_MIN_MODEL_DAYS].copy()
    by_model["manufacturer"] = by_model.model.map(per.groupby("model").manufacturer.first())
    by_model["capacity_tb"] = by_model.model.map(cap)
    by_model["datasheet_bound"] = by_model.capacity_tb.map(lambda c: lse.datasheet_p_drive(c, ure))
    by_model["field_to_datasheet"] = by_model.prevalence / by_model.datasheet_bound
    by_model["p_rebuild_17_same_model"] = by_model.prevalence.map(lambda p: lse.p_rebuild_meets(p, 17))
    by_model = by_model.sort_values("prevalence").reset_index(drop=True)
    by_mfr = table("manufacturer")
    a = cells.dropna(subset=["age_lo"]).groupby("age_lo")[["days", "pos_days", "risk_days", "onsets"]].sum()
    hi = dict(zip(lse.AGE_BANDS[:-1], lse.AGE_BANDS[1:]))
    by_age = pd.DataFrame({
        "age_band": [f"{lo:g}–{hi[lo]:g} y" if hi[lo] < 40 else f"{lo:g} y+" for lo in a.index],
        "days": a.days.to_numpy(), "prevalence": (a.pos_days / a.days).to_numpy(),
        "onsets_per_100_drive_years": (100 * a.onsets / a.risk_days * lse.Y).to_numpy()})

    status = lse.status_by_day(inc, last)
    # what a critical rebuild meets: measured prevalence, the datasheet limit, and with a repair deadline
    lay_rows, dl_rows = [], []
    ure_tab = pd.DataFrame(M["redundancy"]["ure"])
    ure_tab = ure_tab[ure_tab.rebuild_days == FMEA_REBUILD_DAYS].set_index("layout")
    for lay, (k, m_) in redundancy.LAYOUTS.items():
        target = lse.prevalence_needed(FMEA_SURVIVE, k)
        deadline = lse.deadline_for(target, onset_rate, dur, ended)
        p_field = lse.p_rebuild_meets(prev, k)
        p_ds = redundancy.ure_probability(k * M["redundancy"]["drive_tb"], ure)
        reach = float(ure_tab.loc[lay, "reach_all_parity_per_group_year"])
        groups = M["fleet"]["drives"] / (k + m_)
        lay_rows.append({"layout": lay, "drives_read": k, "p_meets_field": p_field,
                         "p_meets_field_lo": lse.p_rebuild_meets(prev_lo, k),
                         "p_meets_field_hi": lse.p_rebuild_meets(prev_hi, k), "p_meets_datasheet": p_ds,
                         "stripe_loss_per_group_year_field": reach * p_field,
                         "stripe_loss_per_group_year_datasheet": reach * p_ds,
                         "fleet_stripe_loss_events_per_year_field": reach * p_field * groups,
                         "prevalence_target": target, "repair_deadline_d": deadline})
        for d in LSE_DEADLINES:
            pv = lse.prevalence_with_deadline(onset_rate, dur, ended, d)
            dl_rows.append({"layout": lay, "deadline_d": d, "prevalence": pv, "p_meets": lse.p_rebuild_meets(pv, k)})
    layouts = pd.DataFrame(lay_rows)
    deadlines = pd.DataFrame(dl_rows)

    # the FMEA's stripe-loss chains re-rated on the measurement, and with the repair deadline met
    ws = pd.DataFrame(M["fmea"]["worksheet"]).set_index("id")
    L = layouts.set_index("layout")
    fm = []
    for lay in FMEA_LAYOUTS:
        r = ws.loc[f"G{lay}-b"]
        m_field = fmea.monitoring_rating(1 - L.loc[lay, "p_meets_field"])
        m_dead = fmea.monitoring_rating(FMEA_SURVIVE)
        fm.append({"layout": lay, "S": int(r.S), "F": int(r.F), "M_datasheet": int(r.M), "AP_datasheet": r.AP,
                   "M_field": m_field, "AP_field": fmea.action_priority(int(r.S), int(r.F), m_field),
                   "M_deadline": m_dead, "AP_deadline": fmea.action_priority(int(r.S), int(r.F), m_dead),
                   "repair_deadline_d": L.loc[lay, "repair_deadline_d"]})
    fm = pd.DataFrame(fm)

    by_model.to_csv(TABLES / "lse_by_model.csv", index=False)
    by_age.to_csv(TABLES / "lse_by_age.csv", index=False)
    status.to_csv(TABLES / "lse_episode_status.csv", index=False)
    layouts.to_csv(TABLES / "lse_rebuild.csv", index=False)
    deadlines.to_csv(TABLES / "lse_repair_deadline.csv", index=False)
    fm.to_csv(TABLES / "lse_fmea_rerating.csv", index=False)
    fig_lse(by_model, status, deadlines, layouts)

    st = status.set_index("day")
    worst, best = by_model.iloc[-1], by_model.iloc[0]
    return {
        "drives_reporting": int(len(per)), "drive_days": int(tot.days),
        "share_of_fleet_drive_days": float(tot.days / M["fleet"]["drive_days"]),
        "prevalence": prev, "prevalence_lo": prev_lo, "prevalence_hi": prev_hi,
        "drives_ever_pending": int(ep.serial_number.nunique()),
        "mean_capacity_tb": mean_cap, "datasheet_bound_per_drive": lse.datasheet_p_drive(mean_cap, ure),
        "equivalent_ure_per_bit": lse.equivalent_ure(prev, mean_cap),
        "onsets": int(tot.onsets), "onsets_per_100_drive_years": 100 * onset_rate,
        "by_manufacturer": by_mfr.set_index("manufacturer")[["prevalence", "lo", "hi", "onsets_per_100_drive_years"]]
        .to_dict("index"),
        "by_age": by_age.to_dict("records"),
        "by_model": by_model[["model", "manufacturer", "prevalence", "lo", "hi", "datasheet_bound",
                              "field_to_datasheet", "p_rebuild_17_same_model"]].to_dict("records"),
        "models": int(len(by_model)), "models_above_datasheet": int((by_model.field_to_datasheet > 1).sum()),
        "best_model": best[["model", "prevalence"]].to_dict(), "worst_model": worst[["model", "prevalence", "datasheet_bound",
                                                                                     "p_rebuild_17_same_model"]].to_dict(),
        "episodes": int(len(ep)), "episodes_incident": int(len(inc)),
        "pending_days_share_in_episodes_open_at_entry": float(ep[~ep.incident].dur.sum() / ep.dur.sum()),
        "status_after_onset": {int(d): st.loc[d, ["pending", "cleared", "failed", "removed"]].to_dict() for d in (1, 7, 30, 90)},
        "status_episodes": int(status.episodes.iloc[0]),
        "steady_state_check": {"observed": prev, "from_onsets_and_durations_365d":
                               lse.prevalence_with_deadline(onset_rate, dur, ended, 365)},
        "rebuild": layouts.to_dict("records"),
        "by_year": lby.round(6).to_dict("records"),
        "repair_deadline": deadlines.to_dict("records"),
        "fmea_rerating": fm.to_dict("records"),
    }


def fig_lse(by_model: pd.DataFrame, status: pd.DataFrame, deadlines: pd.DataFrame, layouts: pd.DataFrame) -> None:
    """33: (a) share of drive-days with a pending sector by model, against the datasheet bound; (b) where a new
    pending-sector episode stands in the 90 days after onset; (c) chance a critical rebuild meets a pending sector,
    by repair deadline."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(14.5, 0.3 * len(by_model) + 1.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1.05], wspace=0.34)
    ax = fig.add_subplot(gs[0])
    for i, r in by_model.iterrows():
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        ax.plot([100 * r.lo, 100 * r.hi], [i, i], color=c, lw=2)
        ax.scatter([100 * r.prevalence], [i], s=42, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.scatter([100 * r.datasheet_bound], [i], s=44, marker="D", facecolor="none", edgecolor=TEXT_2, linewidth=1.3,
                   zorder=2)
    ax.set_xscale("log")
    plain_log_ticks(ax, [0.2, 0.5, 1, 2, 5, 10, 20], "x")
    ax.set_xlim(0.15, 25)
    ax.set_yticks(range(len(by_model)), by_model.model, fontsize=8)
    ax.set_xlabel("% of drive-days with a pending sector (log)")
    h = [Line2D([], [], marker="o", ls="", color=MFR_COLOR[m], label=m) for m in MFR_COLOR
         if m in set(by_model.manufacturer)]
    h.append(Line2D([], [], marker="D", ls="", markerfacecolor="none", color=TEXT_2, label="datasheet bound"))
    ax.legend(handles=h, fontsize=8, loc="upper center", bbox_to_anchor=(0.42, -0.13), ncol=5, columnspacing=1.0,
              handletextpad=0.2)
    ax.set_title("A drive carries a pending sector", loc="left")

    ax = fig.add_subplot(gs[1])
    y0 = np.zeros(len(status))
    for key, lab, col in LSE_STATUS:
        y1 = y0 + 100 * status[key].to_numpy()
        ax.fill_between(status.day, y0, y1, color=col, lw=0)
        ax.plot(status.day, y1, color=SURFACE, lw=1.5)
        mid, share = (y0[-1] + y1[-1]) / 2, 100 * status[key].iloc[-1]
        if share >= 4:
            ax.text(88, mid, f"{lab} {share:.0f} %", ha="right", va="center", fontsize=9, color=_ink(col))
        else:
            ax.text(0.5, -0.2, f"{lab} without failing (top edge): {share:.1f} %", transform=ax.transAxes,
                    ha="center", fontsize=8, color=TEXT)
        y0 = y1
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 7, 30, 60, 90])
    ax.grid(False)
    ax.set_xlabel("days since the first pending sector")
    ax.set_ylabel("% of episodes")
    ax.set_title("What happens next", loc="left")

    ax = fig.add_subplot(gs[2])
    L = layouts.set_index("layout")
    for j, lay in enumerate(FMEA_LAYOUTS):
        col = SERIES[0] if j == 0 else SERIES[1]
        d = deadlines[deadlines.layout == lay]
        ax.plot(d.deadline_d, 100 * d.p_meets, "-o", color=col, lw=2, ms=5, label=f"{lay}, pending sectors repaired by a deadline")
        ax.axhline(100 * L.loc[lay, "p_meets_field"], color=col, lw=1.4, ls="--")
        ax.text(1.1, 100 * L.loc[lay, "p_meets_field"] * 1.12, f"{lay} as measured: {100 * L.loc[lay, 'p_meets_field']:.0f} %",
                fontsize=8, color=TEXT)
        ax.axhline(100 * L.loc[lay, "p_meets_datasheet"], color=col, lw=1.4, ls=":")
        ax.text(1.1, 100 * L.loc[lay, "p_meets_datasheet"] * (1.12 if j == 0 else 0.72),
                f"{lay} at the datasheet limit: {100 * L.loc[lay, 'p_meets_datasheet']:.0f} %", fontsize=8, color=TEXT)
    ax.axhline(100 * (1 - FMEA_SURVIVE), color=TEXT_2, lw=1.2)
    ax.text(1.1, 100 * (1 - FMEA_SURVIVE) * 1.12, "FMEA target: 5 %", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, [1, 3, 7, 14, 30, 90, 365], "x")
    plain_log_ticks(ax, [0.1, 0.3, 1, 3, 10, 30, 100], "y")
    ax.set_ylim(0.05, 180)
    ax.set_xlabel("repair deadline, days after onset (log)")
    ax.set_ylabel("% of critical rebuilds that meet a pending sector (log)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    ax.set_title("A rebuild with no parity left", loc="left")
    save(fig, "33_latent_sector_errors")


# ------------------------------------------------------------------------------- spares provisioning

SPARES_LEADS = (1, 2, 4, 8, 12)       # resupply lead time in weeks: not in the data, so swept
SPARES_BASE_LEAD = 4
SPARES_SERVICE = (0.95, 0.99)
SPARES_BT_LEADS = (1, 2, 4, 8)
SPARES_METHODS = (("rate", "last half-year's rate, Poisson", NEUTRAL), ("poisson", "forecast, Poisson", SERIES[0]),
                  ("nb", "forecast, dispersion at the lead time", SERIES[2]))
SPARES_POOLS = (("model", "one stock per drive model", SERIES[0]), ("capacity", "one stock per capacity", SERIES[1]),
                ("fleet", "one stock for the fleet", SERIES[2]))


def spares_rolling(rtabs: dict, horizon: int = 6, fit_weeks: int = 52, rate_weeks: int = 26) -> pd.DataFrame:
    """Spares backtest at every rolling forecast origin: stock set at the freeze from the origin's forecast
    (Poisson, or with the dispersion of the trailing `fit_weeks` at the lead time) or from the trailing
    `rate_weeks` rate, then scored on every lead-time window of the `horizon` months after the origin.
    Windows touching a detected failure cluster are also scored separately."""
    con = alarms.connect()
    rows = []
    for (o, h), fc_tab in rtabs.items():
        if h != horizon:
            continue
        test_weeks = int((pd.Timestamp(forecast.horizon_end(o, h)) - pd.Timestamp(o)).days + 1) // 7
        start = str((pd.Timestamp(o) - pd.Timedelta(fit_weeks, "W")).date())
        w = spares.weekly_counts(con, PROC / "daily_counts.parquet", start, fit_weeks + test_weeks)
        fit, test = w[w.week < fit_weeks], w[w.week >= fit_weeks]
        week_start = pd.Timestamp(start) + pd.to_timedelta(np.arange(fit_weeks + test_weeks) * 7, unit="D")
        cl_weeks = [k for k, ws in enumerate(week_start)
                    if in_clusters([str((ws + pd.Timedelta(i, "D")).date()) for i in range(7)]).any()]
        fc_ = fc_tab.set_index("model").expected
        for lvl, pool_of in (("model", None), ("fleet", {m: "fleet" for m in w.model.unique()})):
            Ff, Ef = spares.pool_matrix(fit, pool_of), spares.pool_matrix(fit, pool_of, "drives")
            Ft = spares.pool_matrix(test, pool_of)
            mu_rate = Ff[Ff.index >= fit_weeks - rate_weeks].mean()
            mu_fc = fc_ / test_weeks if lvl == "model" else pd.Series({"fleet": fc_.sum() / test_weeks})
            for L in SPARES_BT_LEADS:
                ph = spares.dispersion_at(Ff, Ef, L)
                for key, mu_, p_ in (("rate", mu_rate, 1.0), ("poisson", mu_fc, 1.0), ("nb", mu_fc, ph)):
                    r = spares.backtest(mu_, Ft, L, SPARES_SERVICE[0], p_)
                    x = spares.backtest(mu_, Ft, L, SPARES_SERVICE[0], p_, exclude_weeks=cl_weeks)
                    rows.append({"origin": o, "pooling": lvl, "lead_weeks": L, "method": key, "dispersion": p_, **r,
                                 "cluster_weeks_in_test": int(sum(k >= fit_weeks for k in cl_weeks)),
                                 "windows_outside_cluster": x["windows"],
                                 "stockout_share_outside_cluster": x["stockout_share"]})
    con.close()
    return pd.DataFrame(rows)


def spares_section(M: dict, drives: pd.DataFrame, rtabs: dict) -> dict:
    """Base-stock levels for next year by resupply lead time, service level and pooling, with the demand spread
    measured at the lead time; and a backtest: stock set at the forecast freeze date, scored on the next half-year."""
    start, tc, _ = BACKTEST
    weeks_all = (pd.Timestamp(M["fleet"]["dates"][1]) - pd.Timestamp(start)).days // 7
    con = alarms.connect()
    w = spares.weekly_counts(con, PROC / "daily_counts.parquet", start, weeks_all)
    con.close()
    cap = drives.groupby("model").capacity_tb.first().round().astype(int)
    pool_of = {"model": None, "capacity": cap.to_dict(), "fleet": {m: "fleet" for m in w.model.unique()}}
    F = {k: spares.pool_matrix(w, v) for k, v in pool_of.items()}
    E = {k: spares.pool_matrix(w, v, "drives") for k, v in pool_of.items()}
    phi = pd.DataFrame({k: [spares.dispersion_at(F[k], E[k], L) for L in SPARES_LEADS] for k in F},
                       index=pd.Index(SPARES_LEADS, name="lead_weeks"))

    # next year's stock: mean from the failure forecast, spread from this year at the lead time
    fc = pd.read_csv(TABLES / "forecast_next_year.csv").set_index("model")
    mu_week = fc.expected / (lse.Y / 7)
    mu_pool = {"model": mu_week, "capacity": mu_week.groupby(cap.reindex(mu_week.index)).sum(),
               "fleet": pd.Series({"fleet": mu_week.sum()})}
    rows = []
    for L in SPARES_LEADS:
        for a in SPARES_SERVICE:
            r = {"lead_weeks": L, "service": a, "mean_demand": float(mu_week.sum() * L)}
            for k in F:
                r[f"stock_{k}"] = int(spares.stock_level(mu_pool[k] * L, phi.loc[L, k], a).sum())
                r[f"stock_{k}_poisson"] = int(spares.stock_level(mu_pool[k] * L, 1.0, a).sum())
            # one fleet stock if the models' demands were independent (their own dispersion only)
            r["stock_fleet_if_independent"] = int(spares.stock_level(mu_week.sum() * L, phi.loc[L, "model"], a)[0])
            rows.append(r)
    stock = pd.DataFrame(rows)
    base_phi = phi.loc[SPARES_BASE_LEAD, "model"]
    by_model = pd.DataFrame({"model": mu_week.index, "capacity_tb": cap.reindex(mu_week.index).to_numpy(),
                             "drives": fc.drives.to_numpy(),
                             "mean_demand": (mu_week * SPARES_BASE_LEAD).to_numpy()})
    for a in SPARES_SERVICE:
        by_model[f"stock_{round(100 * a)}"] = spares.stock_level(by_model.mean_demand, base_phi, a)
    by_model["stock_95_poisson"] = spares.stock_level(by_model.mean_demand, 1.0, SPARES_SERVICE[0])
    by_model["expected_short_95"] = [spares.expected_short(m, base_phi, s)
                                     for m, s in zip(by_model.mean_demand, by_model.stock_95)]
    by_model = by_model.sort_values("mean_demand", ascending=False).reset_index(drop=True)

    # backtest: stock set from data to the forecast freeze date, scored on every lead-time window after it
    n_fit = ((pd.Timestamp(tc) - pd.Timestamp(start)).days + 1) // 7
    fit, test = w[w.week < n_fit], w[w.week >= n_fit]
    bt_fc = pd.read_csv(TABLES / "forecast_backtest_ex_ante.csv").set_index("model").expected
    test_weeks = (pd.Timestamp(BACKTEST[2]) - pd.Timestamp(tc)).days / 7
    # weeks of the last study year's detected clusters (stage 3 replaces this one-origin backtest)
    lyc = last_year_clusters()
    camp_weeks = sorted({wk_ for r in lyc.itertuples(index=False)
                         for wk_ in range((pd.Timestamp(r.start) - pd.Timestamp(start)).days // 7,
                                          (pd.Timestamp(r.end) - pd.Timestamp(start)).days // 7 + 1)})
    bt = []
    for lvl in ("model", "fleet"):
        Ff, Ef = spares.pool_matrix(fit, pool_of[lvl]), spares.pool_matrix(fit, pool_of[lvl], "drives")
        Ft = spares.pool_matrix(test, pool_of[lvl])
        mu_rate = Ff.mean()
        mu_fc = bt_fc / test_weeks if lvl == "model" else pd.Series({"fleet": bt_fc.sum() / test_weeks})
        for L in SPARES_BT_LEADS:
            ph = spares.dispersion_at(Ff, Ef, L)
            for key, mu_, p_ in (("rate", mu_rate, 1.0), ("poisson", mu_fc, 1.0), ("nb", mu_fc, ph)):
                r = spares.backtest(mu_, Ft, L, SPARES_SERVICE[0], p_)
                x = spares.backtest(mu_, Ft, L, SPARES_SERVICE[0], p_, exclude_weeks=camp_weeks)
                bt.append({"pooling": lvl, "lead_weeks": L, "method": key, "dispersion": p_, **r,
                           "windows_outside_cluster": x["windows"],
                           "stockout_share_outside_cluster": x["stockout_share"]})
    bt = pd.DataFrame(bt)

    phi.reset_index().to_csv(TABLES / "spares_dispersion.csv", index=False)
    stock.to_csv(TABLES / "spares_stock.csv", index=False)
    by_model.to_csv(TABLES / "spares_by_model.csv", index=False)
    bt.to_csv(TABLES / "spares_backtest.csv", index=False)
    fig_spares(phi, stock, bt)
    rb = spares_rolling(rtabs)
    rb.to_csv(TABLES / "spares_rolling_backtest.csv", index=False)
    rsum = (rb.groupby(["pooling", "lead_weeks", "method"])
            .agg(origins=("origin", "nunique"), mean_stockout_share=("stockout_share", "mean"),
                 median_stockout_share=("stockout_share", "median"), max_stockout_share=("stockout_share", "max"),
                 origins_over_target=("stockout_share", lambda v: int((v > 1 - SPARES_SERVICE[0]).sum())),
                 mean_stockout_share_outside_cluster=("stockout_share_outside_cluster", "mean"))
            .reset_index())
    rsum.to_csv(TABLES / "spares_rolling_summary.csv", index=False)

    b = stock[(stock.lead_weeks == SPARES_BASE_LEAD)].set_index("service")
    return {
        "weeks": int(weeks_all), "leads": list(SPARES_LEADS), "base_lead_weeks": SPARES_BASE_LEAD,
        "service": list(SPARES_SERVICE), "pools": {k: int(F[k].shape[1]) for k in F},
        "forecast_models": int(len(fc)), "forecast_next_year": float(fc.expected.sum()),
        "failures_this_year": int(M["last_year"]["failures"]),
        "dispersion": {k: {int(L): float(phi.loc[L, k]) for L in SPARES_LEADS} for k in F},
        "stock": stock.to_dict("records"),
        "base": {str(a): b.loc[a].to_dict() for a in SPARES_SERVICE},
        "fleet_drives": int(fc.drives.sum()),
        "top_models": by_model.head(8).to_dict("records"),
        "backtest": {"fit_weeks": int(n_fit), "test_weeks": int(w.week.max() + 1 - n_fit),
                     "service": SPARES_SERVICE[0], "cluster_weeks": [int(w_) for w_ in camp_weeks],
                     "rows": bt.to_dict("records")},
        "rolling": {"origins": int(rb.origin.nunique()), "target_stockout_share": 1 - SPARES_SERVICE[0],
                    "summary": rsum.round(4).to_dict("records")},
    }


def fig_rolling(fb: pd.DataFrame, sb: pd.DataFrame, ya: pd.DataFrame) -> None:
    """39: the rolling-origin backtests -- failure forecast, spares stock, shrunk model ratios."""
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, (h, g) in enumerate(fb.groupby("horizon_months")):
        x = np.asarray([np.datetime64(o) for o in g.origin]) + np.timedelta64(12 * k, "D")
        a1.vlines(x, g.pi_disp_lo / g.expected, g.pi_disp_hi / g.expected, color=SERIES[k], lw=2, alpha=0.5)
        a1.plot(x, g.actual / g.expected, "D", color=SERIES[k], ms=6, label=f"{h}-month horizon (90% PI as a bar)")
    a1.axhline(1, color=NEUTRAL, ls="--", lw=1)
    a1.set_ylabel("actual / forecast failures (frozen fleet)")
    a1.set_title("Failure forecast at each origin", fontsize=10)
    a1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    t = sb[(sb.pooling == "model") & (sb.lead_weeks == SPARES_BASE_LEAD)]
    for key, lab, col in SPARES_METHODS:
        g = t[t.method == key]
        a2.plot(np.asarray([np.datetime64(o) for o in g.origin]), 100 * g.stockout_share, "-o", color=col, ms=4, label=lab)
    a2.axhline(100 * (1 - SPARES_SERVICE[0]), color=NEUTRAL, ls="--", lw=1)
    a2.set_ylabel(f"% of {SPARES_BASE_LEAD}-week windows short (one stock per model)")
    a2.set_title(f"Spares at {round(100 * SPARES_SERVICE[0])}% service, next 6 months", fontsize=10)
    a2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)
    x = np.arange(len(ya))
    for k, (key, lab) in enumerate((("raw", "raw ratio"), ("shrunk", "shrunk ratio"), ("fleet_average", "every model average"))):
        a3.bar(x + (k - 1) * 0.27, ya[f"mae_{key}_all"], width=0.27, color=[SERIES[0], SERIES[1], NEUTRAL][k], label=lab)
    a3.set_xticks(x, ya.label, rotation=45)
    a3.set_ylabel("mean absolute error, failures per model")
    a3.set_title("Model ratios fit before each year, scored on it", fontsize=10)
    a3.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    a3.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "39_rolling_backtests")


def fig_spares(phi: pd.DataFrame, stock: pd.DataFrame, bt: pd.DataFrame) -> None:
    """34: (a) variance-to-mean ratio of demand by lead time and pooling; (b) stock for next year by lead time;
    (c) backtest: share of lead-time windows short, by how the stock was set."""
    fig = plt.figure(figsize=(14.5, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.05, 1.15], wspace=0.34)
    ax = fig.add_subplot(gs[0])
    for k, lab, col in SPARES_POOLS:
        ax.plot(phi.index, phi[k], "-o", color=col, lw=2, ms=5, label=lab)
        ax.text(phi.index[-1] * 1.08, phi[k].iloc[-1], f"{phi[k].iloc[-1]:.0f}×", va="center", fontsize=9, color=TEXT)
    ax.axhline(1, color=TEXT_2, lw=1.2, ls="--")
    ax.text(1.05, 1.08, "Poisson", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, list(SPARES_LEADS), "x")
    plain_log_ticks(ax, [1, 3, 10, 30, 100], "y")
    ax.set_xlim(0.9, 16)
    ax.set_xlabel("lead time, weeks (log)")
    ax.set_ylabel("variance ÷ mean of failures in a lead time (log)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title("Burstier over a longer wait", loc="left")

    ax = fig.add_subplot(gs[1])
    s = stock[stock.service == SPARES_SERVICE[0]].set_index("lead_weeks")
    ax.plot(s.index, s.mean_demand, "-", color=NEUTRAL, lw=2, label="expected failures in a lead time")
    ax.plot(s.index, s.stock_model_poisson, "--o", color=SERIES[0], lw=1.6, ms=4, label="per model, if demand were Poisson")
    ax.plot(s.index, s.stock_model, "-o", color=SERIES[0], lw=2, ms=5, label=SPARES_POOLS[0][1])
    ax.plot(s.index, s.stock_fleet, "-o", color=SERIES[2], lw=2, ms=5, label=SPARES_POOLS[2][1])
    ax.set_xticks(list(SPARES_LEADS))
    ax.set_xlabel("lead time, weeks")
    ax.set_ylabel("drives to hold")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title(f"Stock for next year ({100 * SPARES_SERVICE[0]:.0f} % service)", loc="left")

    ax = fig.add_subplot(gs[2])
    b = bt[bt.pooling == "model"]
    x = np.arange(len(SPARES_BT_LEADS))
    for j, (key, lab, col) in enumerate(SPARES_METHODS):
        v = [100 * b[(b.method == key) & (b.lead_weeks == L)].stockout_share.iloc[0] for L in SPARES_BT_LEADS]
        ax.bar(x + (j - 1) * 0.27, v, width=0.25, color=col, edgecolor=SURFACE, linewidth=1.5, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 1) * 0.27, vi + 0.5, f"{vi:.0f}", ha="center", fontsize=8, color=TEXT)
    target = 100 * (1 - SPARES_SERVICE[0])
    ax.axhline(target, color=TEXT_2, lw=1.2, ls="--")
    ax.set_xlim(-0.55, len(x) + 0.35)
    ax.text(len(x) + 0.3, target + 0.6, f"target\n{target:.0f} %", fontsize=8, color=TEXT, ha="right", va="bottom")
    ax.set_axisbelow(True)
    ax.set_xticks(x, [f"{L} wk" for L in SPARES_BT_LEADS])
    ax.set_xlabel("lead time")
    ax.set_ylabel("% of lead-time windows short, April–September")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title("Backtest: stock set in March", loc="left")
    save(fig, "34_spares_provisioning")


# ------------------------------------------------------------------------------- reliability demonstration

DEMO_L0, DEMO_L1 = 0.01, 0.02          # accept a model at 1 %/yr, reject at 2 %/yr
DEMO_ALPHA = DEMO_BETA = 0.10
DEMO_MIN_DRIVE_YEARS = 500
DEMO_START_EVERY_D = 7
DEMO_EXAMPLES = ("ST24000NM002H", "WUH722222ALE6L4", "ST14000NM001G", "MG09ACA16TE")
DEMO_SIM_RATES = (0.003, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.025, 0.03, 0.04, 0.055)
DEMO_PILOTS = (1000, 5000)


def demo_section(M: dict) -> dict:
    """Wald's sequential test of a model's failure rate, replayed on the year's daily failures: from 1 October, and
    from every week after it (how the decision depends on when the test starts). The plain test assumes Poisson
    failures; the quasi-likelihood test divides the log likelihood ratio by the measured dispersion."""
    start = M["fleet"]["dates"][0]
    con = alarms.connect()
    d = con.execute(f"""
        SELECT model, (date - DATE '{start}')::INT AS day, sum(failures) AS f, sum(drives) / 365.25 AS dy
        FROM '{PROC / "daily_counts.parquet"}' GROUP BY ALL ORDER BY 1, 2""").df()
    con.close()
    phi = M["forecast"]["next_year"]["dispersion"]["phi_model"]
    args = (DEMO_L0, DEMO_L1, DEMO_ALPHA, DEMO_BETA)
    c_fixed, t_fixed = demo.fixed_plan(*args)
    lines = demo.sprt_lines(*args, phi=phi)

    rows, runs, paths = [], [], {}
    for m, g in d.groupby("model"):
        f, t = g.f.to_numpy(), g.dy.to_numpy()
        if t.sum() < DEMO_MIN_DRIVE_YEARS:
            continue
        first = demo.sprt_run(np.cumsum(f), np.cumsum(t), *args, phi=phi)
        if m in DEMO_EXAMPLES:
            k = first["index"] + 1
            paths[m] = (np.r_[0, np.cumsum(t)[:k]], np.r_[0, np.cumsum(f)[:k]], first["decision"])
        for test, ph in (("plain", 1.0), ("quasi", phi)):
            for s0 in range(0, len(f) - 28, DEMO_START_EVERY_D):
                r = demo.sprt_run(np.cumsum(f[s0:]), np.cumsum(t[s0:]), *args, phi=ph)
                runs.append({"model": m, "test": test, "start_day": s0, **r})
        rows.append({"model": m, "afr": f.sum() / t.sum(), "drive_years": t.sum(), "failures": int(f.sum()),
                     "decision_from_start": first["decision"], "days_from_start": first["index"] + 1,
                     "drive_years_from_start": first["drive_years"], "failures_from_start": int(first["failures"])})
    runs = pd.DataFrame(runs)
    tab = pd.DataFrame(rows)
    for test in ("plain", "quasi"):
        g = runs[runs.test == test].groupby("model")
        tab[f"accept_share_{test}"] = tab.model.map(g.decision.apply(lambda x: (x == "accept").mean()))
        tab[f"reject_share_{test}"] = tab.model.map(g.decision.apply(lambda x: (x == "reject").mean()))
        tab[f"undecided_share_{test}"] = tab.model.map(g.decision.apply(lambda x: (x == "continue").mean()))
        tab[f"median_drive_years_{test}"] = tab.model.map(
            runs[(runs.test == test) & (runs.decision != "continue")].groupby("model").drive_years.median())
    tab = tab.sort_values("afr").reset_index(drop=True)

    sims = []
    for lam in DEMO_SIM_RATES:
        for name, ph, cl in (("plain test, Poisson failures", 1.0, 1.0), ("plain test, clustered failures", 1.0, phi),
                             ("quasi test, clustered failures", phi, phi)):
            sims.append({"rate": lam, "case": name, **demo.simulate(lam, *args, phi=ph, clustered=cl)})
    sims = pd.DataFrame(sims)

    good, bad = tab[tab.afr <= DEMO_L0], tab[tab.afr >= DEMO_L1]
    realized = {t_: {"reject_share_of_models_at_or_below_accept_rate": float(good[f"reject_share_{t_}"].mean()),
                     "accept_share_of_models_at_or_above_reject_rate": float(bad[f"accept_share_{t_}"].mean()),
                     "undecided_share": float(tab[f"undecided_share_{t_}"].mean())} for t_ in ("plain", "quasi")}
    sim = sims.set_index(["case", "rate"])
    q_case = "quasi test, clustered failures"
    pilot = []
    for lab, dy in (("accept with no failures", -lines["accept_intercept"] / lines["slope"]),
                    ("model at 0.5 %", sim.loc[(q_case, 0.005), "drive_years"]),
                    ("model at 1 % (accept rate)", sim.loc[(q_case, 0.01), "drive_years"]),
                    ("model at 2 % (reject rate)", sim.loc[(q_case, 0.02), "drive_years"]),
                    ("model at 4 %", sim.loc[(q_case, 0.04), "drive_years"]),
                    ("fixed-length test", t_fixed * phi)):
        pilot.append({"case": lab, "drive_years": float(dy),
                      **{f"days_with_{n}_drives": float(dy / n * 365.25) for n in DEMO_PILOTS}})
    pilot = pd.DataFrame(pilot)

    tab.to_csv(TABLES / "demonstration_by_model.csv", index=False)
    sims.to_csv(TABLES / "demonstration_simulated.csv", index=False)
    pilot.to_csv(TABLES / "demonstration_pilot.csv", index=False)
    fig_demo(tab, sims, paths, lines, t_fixed * phi)

    ex = tab.set_index("model")
    return {
        "accept_rate": DEMO_L0, "reject_rate": DEMO_L1, "alpha": DEMO_ALPHA, "beta": DEMO_BETA, "phi": phi,
        "fixed_plan": {"accept_up_to_failures": int(c_fixed), "drive_years": t_fixed,
                       "drive_years_with_dispersion": t_fixed * phi},
        "lines": lines, "models": int(len(tab)), "start_dates": int(runs.start_day.nunique()),
        "decisions_from_start": tab.decision_from_start.value_counts().to_dict(),
        "realized": realized,
        "simulated": {c: g.drop(columns="case").to_dict("records") for c, g in sims.groupby("case")},
        "pilot": pilot.to_dict("records"),
        "examples": {m: ex.loc[m].to_dict() for m in DEMO_EXAMPLES if m in ex.index},
        "start_sensitive": tab[(tab.accept_share_quasi > 0.1) & (tab.reject_share_quasi > 0.1)][
            ["model", "afr", "accept_share_quasi", "reject_share_quasi"]].to_dict("records"),
    }


def fig_demo(tab: pd.DataFrame, sims: pd.DataFrame, paths: dict, lines: dict, t_fixed: float) -> None:
    """35: (a) the sequential test chart with four models' paths from 1 October; (b) operating characteristic:
    simulated curves and each model's share of start dates accepted; (c) drive-years to a decision."""
    fig = plt.figure(figsize=(14.5, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    xmax = 3000
    x = np.array([0, xmax])
    ax.plot(x, lines["reject_intercept"] + lines["slope"] * x, color=TEXT_2, lw=1.4)
    ax.plot(x, lines["accept_intercept"] + lines["slope"] * x, color=TEXT_2, lw=1.4)
    ax.text(1500, lines["reject_intercept"] + lines["slope"] * 1500 + 2.5, "reject above", fontsize=8, color=TEXT,
            rotation=18, ha="center")
    ax.text(2300, lines["accept_intercept"] + lines["slope"] * 2300 - 5.5, "accept below", fontsize=8, color=TEXT,
            rotation=18, ha="center")
    for j, (m, (t, n, dec)) in enumerate(paths.items()):
        col = SERIES[j]
        ax.step(t, n, where="post", color=col, lw=2)
        ax.scatter([t[-1]], [n[-1]], s=40, color=col, edgecolor=SURFACE, linewidth=1.2, zorder=3,
                   label=f"{m}: {'no decision in the year' if dec == 'continue' else dec + f' at {t[-1]:,.0f}'}")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, lines["reject_intercept"] + lines["slope"] * xmax)
    ax.set_xlabel("drive-years on test")
    ax.set_ylabel("failures")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title("Sequential test, started 1 October", loc="left")

    ax = fig.add_subplot(gs[1])
    ax.axvspan(100 * DEMO_L0, 100 * DEMO_L1, color=NEUTRAL, alpha=0.18, lw=0,
               label="between the accept and reject rates")
    styles = {"plain test, Poisson failures": (NEUTRAL, "--"), "plain test, clustered failures": (SERIES[7], "-"),
              "quasi test, clustered failures": (SERIES[2], "-")}
    for case, (col, ls) in styles.items():
        g = sims[sims.case == case]
        ax.plot(100 * g.rate, 100 * g.accept, ls, color=col, lw=2, label=case + " (simulated)")
    ax.scatter(100 * tab.afr, 100 * tab.accept_share_quasi, s=34, color=SERIES[0], edgecolor=SURFACE, linewidth=1.1,
               zorder=3, label="a drive model: share of start dates accepted")
    ax.set_xscale("log")
    plain_log_ticks(ax, [0.2, 0.5, 1, 2, 5], "x")
    ax.set_xlim(0.15, 7)
    ax.set_xlabel("failure rate, % a year (log)")
    ax.set_ylabel("% accepted")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title("Operating characteristic", loc="left")

    ax = fig.add_subplot(gs[2])
    g = sims[sims.case == "quasi test, clustered failures"]
    ax.plot(100 * g.rate, g.drive_years, "-", color=SERIES[2], lw=2, label="quasi test, expected (simulated)")
    ax.scatter(100 * tab.afr, tab.median_drive_years_quasi, s=34, color=SERIES[0], edgecolor=SURFACE, linewidth=1.1,
               zorder=3, label="a drive model: median over start dates")
    ax.axhline(t_fixed, color=TEXT_2, lw=1.2, ls="--")
    ax.text(0.17, t_fixed * 1.03, f"fixed-length test: {t_fixed:,.0f}", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    plain_log_ticks(ax, [0.2, 0.5, 1, 2, 5], "x")
    ax.set_xlim(0.15, 7)
    ax.set_ylim(0, t_fixed * 1.15)
    ax.set_xlabel("failure rate, % a year (log)")
    ax.set_ylabel("drive-years to a decision")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    ax.set_title("How long the test runs", loc="left")
    save(fig, "35_reliability_demonstration")


# ------------------------------------------------------------------------------- fault tree for data loss

FTA_LAYOUT = "17+3"
FTA_GENERIC_BETAS = (0.01, 0.05)
FTA_UNDEVELOPED = ("enclosure, power or cooling event that takes several drives at once",
                   "software or firmware defect", "operator error", "loss of a site")
FTA_FILL_DAYS = 1.0     # writing the new drive from the rest of the tome, on top of the measured window
FTA_MEASURED = Path("reports/repair_window.json")   # scripts/repair_window.py: the window, the tomes and kappa
FTA_TOME = Path("reports/tome_overlap.json")        # scripts/tome_overlap.py: tome frailty, pending on survivors
FTA_DEADLINE = Path("reports/pending_deadline.json")  # scripts/pending_deadline.py: q under a repair deadline
FTA_DEADLINE_SHOW = (1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 63, 90, 120, 180, 270, 365)


def fta_inputs(M: dict) -> dict:
    """The degraded time, the number of groups and the tome dependence the tree uses. Measured when
    scripts/repair_window.py has run (mean window to a new drive in the slot, plus FTA_FILL_DAYS; the tomes in
    service; kappa from location_study.py); otherwise the redundancy study's assumed 7-day rebuild, the fleet's
    drives / 20 and independence."""
    n = sum(redundancy.LAYOUTS[FTA_LAYOUT])
    assumed = {"source": "assumed", "rebuild_days": IMP_BASE_REBUILD_DAYS, "groups": M["fleet"]["drives"] / n,
               "kappa": 1.0}
    if not FTA_MEASURED.exists():
        return {"used": assumed, "assumed": assumed}
    rw = json.loads(FTA_MEASURED.read_text())
    used = {"source": "measured", "window_days": rw["overall"]["mean_days"], "fill_days": FTA_FILL_DAYS,
            "rebuild_days": rw["overall"]["mean_days"] + FTA_FILL_DAYS, "groups": float(rw["tomes_in_service"]),
            "kappa": rw["kappa_tome"]["est"], "kappa_lo": rw["kappa_tome"]["lo"], "kappa_hi": rw["kappa_tome"]["hi"]}
    if FTA_TOME.exists():
        to = json.loads(FTA_TOME.read_text())
        c, r = to["calibrated"], to["read_17"]
        used.update(tome_checked=True, tau2=c["est"]["tau2"], tau2_lo=c["lo"]["tau2"], tau2_hi=c["hi"]["tau2"],
                    q_lse=r["q"], q_lse_lo=r["q_lo"], q_lse_hi=r["q_hi"])
    return {"used": used, "assumed": assumed}


def sci(x: float) -> str:
    e = int(np.floor(np.log10(x)))
    return rf"${x / 10 ** e:.1f}\times10^{{{e}}}$"


def fta_section(M: dict) -> dict:
    """Fault tree for "customer data lost in a 17+3 group": whole-group loss (4 of 20 drives down) OR stripe loss
    (3 down AND a pending sector on a survivor). Minimal cut sets, top-event frequency with the measured batch
    and cluster correlation, the cut-set model checked against the Markov model, and the implied beta factor.

    The degraded time, group count and tome dependence come from fta_inputs, and so, once scripts/tome_overlap.py
    has run, do the frailty a group's drives share (fitted to the observed count of tomes with two drives down at
    once, in place of the install cohorts' batch variance) and the chance that a 17-drive rebuild read meets a
    pending sector (measured on the surviving tome-mates of each failure, in place of the 2015-26 fleet
    prevalence); the tree with the batch variance and the fleet prevalence is kept as "before_tome_check". The dependence kappa multiplies a
    drive's failure rate while its group already has one down, so a cut set of j drives gains kappa^(j-1): kappa^3
    for the whole group, kappa^2 for the stripe branch's three drives (as in redundancy.loss_rate). The tree at the
    assumed 7-day rebuild, drives / 20 groups and independence is kept beside it as "assumed"."""
    k, m = redundancy.LAYOUTS[FTA_LAYOUT]
    n = k + m
    inp = fta_inputs(M)
    lam, W, kap = M["fleet"]["afr_pct"] / 100, inp["used"]["rebuild_days"], inp["used"]["kappa"]
    r = M["redundancy"]
    tau2_batch = M["batches"]["install cohort"]["tau2_pooled"]
    prev = M["lse"]["prevalence"]
    onset = M["lse"]["onsets_per_100_drive_years"] / 100
    q_fleet = lse.p_rebuild_meets(prev, k)
    u = inp["used"]
    checked = bool(u.get("tome_checked"))
    tau2, q_lse = (u["tau2"], u["q_lse"]) if checked else (tau2_batch, q_fleet)
    drives_ = [f"drive {i + 1}" for i in range(n)]
    tree = ("or", [("koon", m + 1, drives_), ("and", ["pending sector", ("koon", m, drives_)])])
    cuts = fta.cut_sets(tree)
    is_stripe = np.array(["pending sector" in c for c in cuts])

    def branches(z: float, W: float = W, kap: float = kap, ql: float = q_lse, on: float = 1.0) -> np.ndarray:
        q1 = float(importance.down_prob([lam * z], W)[0])
        q = {**dict.fromkeys(drives_, q1), "pending sector": ql}
        w = {**dict.fromkeys(drives_, lam * z * (1 - q1)), "pending sector": k * onset * on * (1 - ql)}
        f = fta.cut_frequency(cuts, q, w)
        return np.array([f[~is_stripe].sum() * kap ** m, f[is_stripe].sum() * kap ** (m - 1)])

    share = "tome frailty" if checked else "one batch per group"
    scen = {"independent failures": (0.0, 1.0, 0.0), share: (tau2, 1.0, 0.0),
            f"{share} and a cluster": (tau2, r["cluster_rr"], r["cluster_weeks"])}
    rows = []
    for name, (t2, rr, wk) in scen.items():
        g_, s_ = (fta.mix_environments(lambda z, j=j: branches(z)[j], t2, rr, wk) for j in (0, 1))
        rows.append({"scenario": name, "whole_group": g_, "stripe": s_, "top": g_ + s_, "cluster_weeks": wk})
    tab = pd.DataFrame(rows)
    ind, full = tab.iloc[0], tab.iloc[-1]
    groups = inp["used"]["groups"]
    # the same tree at the assumed inputs, and at kappa's interval ends, with all the correlation
    t2, rr, wk = scen[f"{share} and a cluster"]

    def parts_at(W_, k_, t2_=t2, q_=q_lse, on_=1.0):
        return [fta.mix_environments(lambda z, j=j: branches(z, W_, k_, q_, on_)[j], t2_, rr, wk) for j in (0, 1)]

    top_at = lambda *a: sum(parts_at(*a))  # noqa: E731
    a_ = inp["assumed"]
    top_assumed = top_at(a_["rebuild_days"], a_["kappa"], tau2_batch, q_fleet)
    kappa_range = ({b: top_at(W, u[f"kappa_{b}"]) for b in ("lo", "hi")} if u["source"] == "measured" else {})
    before, tome_range = {}, {}
    if checked:
        g0, s0 = parts_at(W, kap, tau2_batch, q_fleet)
        before = {"tau2": tau2_batch, "q_lse": q_fleet, "whole_group": g0, "stripe": s0, "top": g0 + s0,
                  "fleet_years_between_events": float(1 / ((g0 + s0) * groups))}
        tome_range = {b: top_at(W, kap, u[f"tau2_{b}"], u[f"q_lse_{b}"]) for b in ("lo", "hi")}
    deadline = fta_deadline(parts_at, top_at, W, kap, t2, u, q_lse, groups, before) if checked else {}

    q1 = float(importance.down_prob([lam], W)[0])
    q = {**dict.fromkeys(drives_, q1), "pending sector": q_lse}
    w = {**dict.fromkeys(drives_, lam * (1 - q1)), "pending sector": k * onset * (1 - q_lse)}
    fv = fta.fussell_vesely(cuts, q, w)
    p_rare, p_bound = fta.top_probability(cuts, q)
    markov_group = redundancy.loss_rate(n, m, lam, W, dependence=kap)
    markov_stripe = redundancy.reach_rate(n, m, m, lam, W) * kap ** (m - 1) * q_lse
    beta = fta.implied_beta(full.whole_group, ind.whole_group, lam)
    generic = [{"beta": b, "whole_group_per_group_year": b * lam, "fleet_events_per_year": b * lam * groups}
               for b in FTA_GENERIC_BETAS]

    tab.to_csv(TABLES / "fault_tree_frequency.csv", index=False)
    pd.DataFrame({"basic_event": ["drive down (each of 20)", "pending sector on a surviving drive"],
                  "unavailability": [q1, q_lse], "occurrences_per_year": [w[drives_[0]], w["pending sector"]],
                  "fussell_vesely": [fv[drives_[0]], fv["pending sector"]]}).to_csv(
        TABLES / "fault_tree_basic_events.csv", index=False)
    fig_fta(tab, q1, q_lse, groups, inp, top_assumed, before)

    return {
        "layout": FTA_LAYOUT, "rebuild_days": W, "afr": lam, "tau2": tau2, "tau2_batch": tau2_batch,
        "q_lse_fleet": q_fleet, "inputs": inp, "kappa": kap, "top_at_kappa_interval": kappa_range,
        "before_tome_check": before, "top_at_tome_interval": tome_range, "repair_deadline": deadline,
        "assumed": {"top": top_assumed, "groups": a_["groups"],
                    "fleet_years_between_events": float(1 / (top_assumed * a_["groups"]))},
        "cut_sets": int(len(cuts)), "cut_sets_whole_group": int((~is_stripe).sum()),
        "cut_sets_stripe": int(is_stripe.sum()), "cut_set_order": sorted({len(c) for c in cuts}),
        "basic_events": {"drive_down": {"q": q1, "per_year": w[drives_[0]], "fussell_vesely": fv[drives_[0]]},
                         "pending_sector_on_a_survivor": {"q": q_lse, "per_year": w["pending sector"],
                                                          "fussell_vesely": fv["pending sector"]}},
        "top_probability": {"rare_event": p_rare, "min_cut_bound": p_bound},
        "frequency": tab.to_dict("records"),
        "stripe_share_of_top": float(full.stripe / full.top),
        "fleet_groups": groups, "fleet_events_per_year": float(full.top * groups),
        "fleet_years_between_events": float(1 / (full.top * groups)),
        "check": {"whole_group_cut_sets": float(ind.whole_group), "whole_group_markov": markov_group,
                  "stripe_cut_sets": float(ind.stripe), "stripe_markov_x_measured": markov_stripe},
        "common_cause": {"multiplier_whole_group": float(full.whole_group / ind.whole_group),
                         "multiplier_stripe": float(full.stripe / ind.stripe), "implied_beta": beta,
                         "generic": generic},
        "undeveloped": list(FTA_UNDEVELOPED),
    }


FMEA_MEASURED_DEADLINE_D = 30   # the action plan's repair deadline for pending sectors


def chain_frequencies(lay: str, lam: float, W: float, kap: float, tau2: float, rr: float, wk: float, q: float,
                      onset: float) -> dict:
    """Per group-year, for an erasure-coded layout, on the fault tree's model: the rate at which a group reaches all
    its parity in use (m drives down), loses the whole group (m + 1 down) and loses a stripe (m down and a pending
    sector on a drive the rebuild reads, present with probability q). The dependence kappa multiplies a drive's rate
    while its group has one down; a shared gamma frailty (tau2) and a cluster (rr for wk weeks a year) are mixed in."""
    k, m = redundancy.LAYOUTS[lay]
    n = k + m
    names = [f"drive {i + 1}" for i in range(n)]
    trees = {"reach": ("koon", m, names), "whole": ("koon", m + 1, names),
             "stripe": ("and", ["pending sector", ("koon", m, names)])}
    cuts = {key: fta.cut_sets(t) for key, t in trees.items()}
    power = {"reach": m - 1, "whole": m, "stripe": m - 1}

    def freq(z: float, key: str) -> float:
        q1 = float(importance.down_prob([lam * z], W)[0])
        qq = {**dict.fromkeys(names, q1), "pending sector": q}
        w = {**dict.fromkeys(names, lam * z * (1 - q1)), "pending sector": k * onset * (1 - q)}
        return float(fta.cut_frequency(cuts[key], qq, w).sum()) * kap ** power[key]

    return {key: fta.mix_environments(lambda z, key=key: freq(z, key), tau2, rr, wk) for key in trees}


def fmea_measured(M: dict) -> dict:
    """The FMEA's group chains rescored on the fault tree's measured inputs, in place of the worksheet's assumed
    7-day rebuild, install-cohort batch variance, independence and datasheet unreadable-sector rate: the measured
    window to a working new drive, the tome frailty, the tome dependence kappa, and the chance a rebuild's read meets
    a pending sector on the surviving tome-mates of an actual failure. The same chains are re-rated with the action
    plan's 30-day repair deadline, a 1-day rebuild, and both; and the longest deadline that brings the stripe chain
    to M3 (95 % of critical rebuilds meet no pending sector)."""
    if not (FTA_TOME.exists() and FTA_DEADLINE.exists()):
        return {}
    ft = M["fault_tree"]
    u = ft["inputs"]["used"]
    lam, W, kap, t2 = ft["afr"], ft["rebuild_days"], ft["kappa"], ft["tau2"]
    r = M["redundancy"]
    rr, wk = r["cluster_rr"], r["cluster_weeks"]
    onset = M["lse"]["onsets_per_100_drive_years"] / 100
    per = pd.read_csv(TABLES / "tome_overlap_read17.csv")
    dl = pd.DataFrame(json.loads(FTA_DEADLINE.read_text())["deadlines"])
    grid = dl.dropna(subset=["deadline_d"])
    ratio = dict(zip(grid.deadline_d.astype(int), grid.prevalence_ratio))

    def q_for(k: int, ratio_: float = 1.0) -> float:
        f = per[per.n >= k]
        return float(lse.p_read_meets_mates(f.n, f.x, k, ratio_).mean())

    rows, acts = [], []
    for lay in FMEA_LAYOUTS:
        k, m = redundancy.LAYOUTS[lay]
        groups = u["groups"] if lay == FTA_LAYOUT else M["fleet"]["drives"] / (k + m)
        q_now = u["q_lse"] if lay == FTA_LAYOUT else q_for(k)
        q_dead = q_for(k, ratio[FMEA_MEASURED_DEADLINE_D])
        q_by_d = {d: q_for(k, rt) for d, rt in ratio.items()} if lay != FTA_LAYOUT else \
            dict(zip(grid.deadline_d.astype(int), grid.q))
        ok = [d for d, qq in q_by_d.items() if qq <= 1 - FMEA_SURVIVE]
        d_m3 = max(ok) if ok else None

        def chains(W_: float, q_: float) -> list[dict]:
            f = chain_frequencies(lay, lam, W_, kap, t2, rr, wk, q_, onset)
            common = {"focus": f"{lay} group", "severity": 10, "p_item": fmea.life_probability(f["reach"]),
                      "fleet_items": groups, "rebuild_days": W_, "q_pending": q_, "reach_per_group_year": f["reach"]}
            return [{**common, "id": f"G{lay}-a", "effect": "whole group lost: another drive fails first",
                     "monitored": 1 - f["whole"] / f["reach"], "loss_per_group_year": f["whole"]},
                    {**common, "id": f"G{lay}-b", "effect": "stripe lost: unreadable sector during the rebuild",
                     "monitored": 1 - f["stripe"] / f["reach"], "loss_per_group_year": f["stripe"]}]

        now = fmea.score(chains(W, q_now))
        dead = fmea.score(chains(W, q_dead))
        fast = fmea.score(chains(FMEA_FAST_REBUILD_DAYS, q_now))
        both = fmea.score(chains(FMEA_FAST_REBUILD_DAYS, q_dead))
        for i in range(2):
            a, d_, f_, b_ = now.iloc[i], dead.iloc[i], fast.iloc[i], both.iloc[i]
            rows.append({**a.to_dict(), "groups_reaching_all_parity_per_year": a.reach_per_group_year * groups,
                         "deadline_for_M3_d": d_m3 if a.id.endswith("-b") else None})
            acts.append({"id": a.id, "effect": a.effect, "F": a.F, "M": a.M, "AP": a.AP,
                         "F_deadline": d_.F, "M_deadline": d_.M, "AP_deadline": d_.AP,
                         "F_fast": f_.F, "M_fast": f_.M, "AP_fast": f_.AP,
                         "F_both": b_.F, "M_both": b_.M, "AP_both": b_.AP,
                         "monitored": a.monitored, "monitored_deadline": d_.monitored,
                         "monitored_fast": f_.monitored, "monitored_both": b_.monitored})
    t, act = pd.DataFrame(rows), pd.DataFrame(acts)
    t.to_csv(TABLES / "fmea_worksheet_measured.csv", index=False)
    act.to_csv(TABLES / "fmea_actions_measured.csv", index=False)
    ws = pd.DataFrame(M["fmea"]["worksheet"])
    fig_fmea(ws, t.set_index("id"), act.set_index("id"))
    keep = ["id", "focus", "effect", "S", "F", "M", "AP", "RPN", "p_item", "expected_in_fleet", "monitored",
            "rebuild_days", "q_pending", "reach_per_group_year", "loss_per_group_year",
            "groups_reaching_all_parity_per_year", "deadline_for_M3_d"]
    return {"rebuild_days": W, "kappa": kap, "tau2": t2, "deadline_d": FMEA_MEASURED_DEADLINE_D,
            "worksheet": t[keep].replace({np.nan: None}).to_dict("records"), "actions": act.to_dict("records"),
            "ap_counts": t.AP.value_counts().to_dict(), "ap_both_counts": act.AP_both.value_counts().to_dict()}


FTA_PROJECTION = Path("reports/lse_projection.json")   # scripts/lse_projection.py: the onset rate projected


def fta_projection(top_at, W: float, kap: float, t2: float, q_lse: float, t: pd.DataFrame, groups: float) -> list:
    """The repair deadline the tree needs for 1 in a million at a projected pending-sector onset rate: the tome
    window's chance a read meets a pending sector, under each deadline, becomes 1 - (1 - q)^g with g the projected
    onset rate over the window's, and pending sectors arrive g times as often."""
    if not FTA_PROJECTION.exists():
        return []
    from scipy.optimize import brentq
    out = []
    for p_ in json.loads(FTA_PROJECTION.read_text())["projection"]:
        row = {"scenario": p_["scenario"], "year": p_["year"]}
        for tag, g in (("", p_["g_tree"]),):
            qd = 1 - (1 - t.q.to_numpy()) ** g
            q_none = 1 - (1 - q_lse) ** g
            top = lambda q_, g=g: top_at(W, kap, t2, q_, g)  # noqa: E731
            if top(qd.min()) > 1e-6:
                best = None
            elif top(q_none) <= 1e-6:
                best = int(t.deadline_d.max())
            else:
                q_star = brentq(lambda q_: top(q_) - 1e-6, qd.min(), q_none)
                ok = t.deadline_d.to_numpy()[qd <= q_star]
                best = int(ok.max()) if len(ok) else None
            row[f"deadline_for_1e6{tag}"] = best
            if not tag:
                d30 = float(qd[t.deadline_d.to_numpy() == 30][0])
                row.update(g=g, top_no_deadline=top(q_none), top_at_30d=top(d30),
                           fleet_years_at_30d=float(1 / (top(d30) * groups)))
        out.append(row)
    return out


def fta_deadline(parts_at, top_at, W: float, kap: float, t2: float, u: dict, q_lse: float, groups: float,
                 before: dict) -> dict:
    """The recalibrated tree with every pending sector repaired within D days (scripts/pending_deadline.py gives the
    chance a 17-drive read meets one under each D), and the longest deadline that meets each target."""
    if not FTA_DEADLINE.exists():
        return {}
    from scipy.optimize import brentq
    t = pd.DataFrame(json.loads(FTA_DEADLINE.read_text())["deadlines"]).dropna(subset=["deadline_d"])
    rows = []
    for r_ in t[t.deadline_d.isin(FTA_DEADLINE_SHOW)].itertuples():
        g_, s_ = parts_at(W, kap, t2, r_.q)
        rows.append({"deadline_d": int(r_.deadline_d), "q": r_.q, "q_lo": r_.q_lo, "q_hi": r_.q_hi,
                     "whole_group": g_, "stripe": s_, "top": g_ + s_,
                     "top_lo": top_at(W, kap, u["tau2_lo"], r_.q_lo), "top_hi": top_at(W, kap, u["tau2_hi"], r_.q_hi),
                     "fleet_years": float(1 / ((g_ + s_) * groups))})
    top_now = top_at(W, kap, t2, q_lse)

    def longest(target: float, col: str = "q") -> int | None:
        """Longest whole-day deadline whose q keeps the top event at or below target."""
        if top_at(W, kap, t2, t[col].min()) > target:
            return None
        if top_now <= target:
            return int(t.deadline_d.max())
        q_star = brentq(lambda q: top_at(W, kap, t2, q) - target, t[col].min(), q_lse)
        ok = t[t[col] <= q_star]
        return int(ok.deadline_d.max()) if len(ok) else None

    targets = {"1e-6": 1e-6, "before_check": before.get("top"), "half": top_now / 2}
    proj = fta_projection(top_at, W, kap, t2, q_lse, t, groups)
    return {"rows": rows, "no_deadline": top_now, "before_check": before.get("top"), "projection": proj,
            **{f"deadline_for_{k}": longest(v) for k, v in targets.items() if v},
            **{f"deadline_for_{k}_optimistic": longest(v, "q_model") for k, v in targets.items() if v}}


def fig_fta(tab: pd.DataFrame, q_drive: float, q_lse: float, groups: float, inp: dict, top_assumed: float,
            before: dict | None = None) -> None:
    """36: (a) the fault tree with its frequencies; (b) each branch's frequency as correlation is added."""
    from matplotlib.patches import FancyBboxPatch, Polygon
    full = tab.iloc[-1]
    fig = plt.figure(figsize=(14.5, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w_, h_, text, col=None, fs=8.5, bold_first=True):
        ax.add_patch(FancyBboxPatch((x - w_ / 2, y - h_ / 2), w_, h_, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=SURFACE, edgecolor=col or TEXT_2, linewidth=1.6))
        first, _, rest = text.partition("\n")
        if bold_first:
            ax.text(x, y + h_ / 2 - 0.2, first, ha="center", va="top", fontsize=fs, fontweight="bold", color=TEXT)
            ax.text(x, y + h_ / 2 - 0.5, rest, ha="center", va="top", fontsize=fs - 0.5, color=TEXT, linespacing=1.35)
        else:
            ax.text(x, y, text, ha="center", va="center", fontsize=fs - 0.5, color=TEXT, linespacing=1.35)

    def link(x0, y0, x1, y1):
        ax.plot([x0, x0, x1, x1], [y0, (y0 + y1) / 2, (y0 + y1) / 2, y1], color=TEXT_2, lw=1.2, zorder=0)

    def gate(x, y, text):
        ax.text(x, y, text, ha="center", va="center", fontsize=8, fontweight="bold", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=SURFACE, edgecolor=TEXT_2, linewidth=1.2))

    xg, xs, xu = 1.75, 5.45, 8.75
    box(5, 5.3, 4.6, 1.0, f"Customer data lost in a 17+3 group\n{sci(full.top)} per group-year\n"
        f"one event in {1 / (full.top * groups):.0f} years across {groups:,.0f} groups")
    for x in (xg, xs, xu):
        link(5, 4.8, x, 3.95)
    gate(5, 4.45, "OR")
    box(xg, 3.45, 3.1, 1.0, f"Whole group lost\n4 or more of 20 drives down together\n{sci(full.whole_group)} per group-year",
        col=SERIES[0])
    box(xs, 3.45, 3.5, 1.0, f"Stripe lost\n3 drives down and an unreadable sector\non a survivor: "
        f"{sci(full.stripe)} per group-year", col=SERIES[1])
    ax.add_patch(Polygon([[xu, 4.0], [xu + 1.2, 3.45], [xu, 2.9], [xu - 1.2, 3.45]], closed=True, facecolor=SURFACE,
                         edgecolor=TEXT_2, linewidth=1.4, linestyle="--"))
    ax.text(xu, 3.45, "Not in the data\n(undeveloped)", ha="center", va="center", fontsize=8, color=TEXT)
    ax.text(xu, 2.72, "enclosure or power event,\nsoftware, operator error,\nloss of a site", ha="center", va="top",
            fontsize=7.5, color=TEXT_2)
    link(xg, 2.95, xg, 1.75)
    gate(xg, 2.45, "4 of 20")
    link(xs, 2.95, xs - 1.05, 1.75)
    link(xs, 2.95, xs + 1.25, 1.75)
    gate(xs, 2.45, "AND")
    u = inp["used"]
    down = (f"{u['window_days']:.1f} d to a new drive + {u['fill_days']:.0f} d fill"
            if u["source"] == "measured" else
            f"failed, not yet rebuilt ({u['rebuild_days']:.0f} days)")
    box(xg, 1.3, 3.1, 0.9, f"Drive down\n{down}\nq = {sci(q_drive)} each")
    box(xs - 1.05, 1.3, 1.9, 0.9, "3 of 20\ndrives down")
    box(xs + 1.25, 1.3, 2.4, 0.9, f"Pending sector\non one of 17 survivors\nq = {q_lse:.2f} "
        + ("(on tome-mates)" if before else "(measured)"))
    note = ("Frequencies include the measured correlation: one batch per group and "
            f"{full.cluster_weeks:.1f} cluster weeks a year")
    if before:
        note = (f"Frequencies include a tome frailty fitted to the tomes seen with two drives down (variance "
                f"{u['tau2']:.2f}), {full.cluster_weeks:.1f} cluster weeks a year\nand the tome dependence kappa = "
                f"{u['kappa']:.2f}. With the batch variance {before['tau2']:.2f} and the 2015-26 pending-sector rate "
                f"(q = {before['q_lse']:.2f}): {sci(before['top'])},\none event in "
                f"{before['fleet_years_between_events']:.0f} years. With the assumed {inp['assumed']['rebuild_days']:.0f}-day "
                f"rebuild as well, {inp['assumed']['groups']:,.0f} groups and no kappa: {sci(top_assumed)}, one in "
                f"{1 / (top_assumed * inp['assumed']['groups']):.0f} years.")
    elif u["source"] == "measured":
        a_ = inp["assumed"]
        note += (f",\nand the tome dependence kappa = {u['kappa']:.2f}. With the assumed {a_['rebuild_days']:.0f}-day "
                 f"rebuild, {a_['groups']:,.0f} groups\nand no kappa: {sci(top_assumed)} per group-year, one event in "
                 f"{1 / (top_assumed * a_['groups']):.0f} years.")
    else:
        note += "."
    ax.text(0.2, -0.05 if not before else -0.1, note, fontsize=8, color=TEXT_2, va="bottom", linespacing=1.4)
    ax.set_title("Fault tree for data loss, quantified from the data", loc="left")

    ax = fig.add_subplot(gs[1])
    labels, vals, cols = [], [], []
    for key, lab, col in (("whole_group", "whole group", SERIES[0]), ("stripe", "stripe", SERIES[1])):
        for _, r_ in tab.iterrows():
            labels.append(f"{lab}: {r_.scenario}")
            vals.append(r_[key])
            cols.append(col)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, edgecolor=SURFACE, linewidth=1.5, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v * 1.25, yi, sci(v), va="center", fontsize=8, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(min(vals) / 3, max(vals) * 30)
    ax.set_yticks(y, labels, fontsize=8)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlabel("events per group-year (log)")
    ax.set_title("What correlation adds", loc="left")
    save(fig, "36_fault_tree")


# ------------------------------------------------------------------------------- burn-in

BURNIN_EDGES_D = (0, 7, 14, 30, 60, 90, 180, 365)
BURNIN_MAX_D = 90
BURNIN_SETTLED_FROM_D = 30
BURNIN_MODEL_MIN_DRIVE_YEARS = 100     # in the first 30 days, to show a model
BURNIN_DEPRECIATION_Y = 5.0            # an idle drive-year costs 1/5 of a drive's price (assumption, stated)


def burnin_section(M: dict, drives: pd.DataFrame) -> dict:
    """Would burning in new drives pay? Early-life hazard in fine age bands, failures a burn-in of b days would
    catch, the idle drive-days spent per failure caught, and the same by model."""
    a = drives[drives.age_ok]
    t = burnin.early_hazard(a, BURNIN_EDGES_D)
    late = t[t.age_lo_d >= BURNIN_SETTLED_FROM_D]
    settled = float(late.failures.sum() / late.drive_years.sum())
    days = np.arange(1, BURNIN_MAX_D + 1)
    curve = pd.DataFrame({"burn_in_days": days, "caught": burnin.cumulative_failure(t, days),
                          "idle_days_per_failure": burnin.idle_days_per_failure(t, days),
                          "idle_days_per_failure_lo": burnin.idle_days_per_failure(t, days, "rate_hi"),
                          "idle_days_per_failure_hi": burnin.idle_days_per_failure(t, days, "rate_lo")})
    b_star, r_star = burnin.break_even(t, BURNIN_MAX_D)
    row = curve.set_index("burn_in_days").loc[b_star]
    # drives first seen at or before that age, in the last year (the whole study in a one-year run)
    new = int(((a.entry_age_d <= b_star) & (pd.to_datetime(a.first_date) >= pd.Timestamp(LAST_YEAR[0]))).sum())
    caught = float(new * row.caught)
    early = t[t.age_hi_d <= b_star]
    early_rate = float(early.failures.sum() / early.drive_years.sum())

    rows = []
    for m, x in a.groupby("model"):
        tm = burnin.early_hazard(x, (0, BURNIN_SETTLED_FROM_D, 365))
        if tm.drive_years.iloc[0] < BURNIN_MODEL_MIN_DRIVE_YEARS:
            continue
        e, l_ = tm.iloc[0], tm.iloc[1]
        rows.append({"model": m, "manufacturer": x.manufacturer.iloc[0],
                     "early_failures": int(e.failures), "early_drive_years": e.drive_years, "early_rate": e.rate,
                     "early_lo": e.rate_lo, "early_hi": e.rate_hi, "later_failures": int(l_.failures),
                     "later_rate": l_.rate, "later_lo": l_.rate_lo, "later_hi": l_.rate_hi,
                     "ratio": e.rate / l_.rate if l_.rate > 0 else np.nan})
    by_model = pd.DataFrame(rows).sort_values("early_rate").reset_index(drop=True)

    k, m_ = redundancy.LAYOUTS["17+3"]
    risk_x = redundancy.loss_rate(k + m_, m_, early_rate, IMP_BASE_REBUILD_DAYS) / \
        redundancy.loss_rate(k + m_, m_, settled, IMP_BASE_REBUILD_DAYS)

    t.to_csv(TABLES / "burn_in_hazard.csv", index=False)
    curve.to_csv(TABLES / "burn_in_curve.csv", index=False)
    by_model.to_csv(TABLES / "burn_in_by_model.csv", index=False)
    fig_burnin(t, curve, by_model, settled, b_star, r_star)
    return {
        "bands": t.to_dict("records"), "settled_rate": settled, "settled_from_d": BURNIN_SETTLED_FROM_D,
        "early_rate_to_break_even_age": early_rate,
        "break_even": {"burn_in_days": b_star, "idle_drive_days_per_failure": r_star,
                       "idle_drive_years_per_failure": r_star / burnin.Y,
                       "lo_drive_years": float(row.idle_days_per_failure_lo / burnin.Y),
                       "hi_drive_years": float(row.idle_days_per_failure_hi / burnin.Y),
                       "caught_per_drive": float(row.caught),
                       "in_drive_prices": r_star / burnin.Y / BURNIN_DEPRECIATION_Y,
                       "depreciation_years_assumed": BURNIN_DEPRECIATION_Y},
        "steady_state_idle_drive_years_per_failure": 1 / settled,
        "fleet": {"new_drives_in_year": new, "failures_caught": caught,
                  "share_of_year_failures": caught / M["last_year"]["failures"],
                  "idle_drive_years": new * b_star / burnin.Y},
        "curve": curve[curve.burn_in_days.isin([7, 14, 30, 60, 90])].to_dict("records"),
        "by_model": by_model.to_dict("records"),
        "all_new_group_risk_multiplier": float(risk_x),
    }


def fig_burnin(t: pd.DataFrame, curve: pd.DataFrame, by_model: pd.DataFrame, settled: float, b_star: int,
               r_star: float) -> None:
    """37: (a) failure rate by age over the first year; (b) idle drive-years of burn-in per failure caught, by
    burn-in length; (c) first-30-day and later rates by model."""
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(14.5, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1, 0.2, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    for r in t.itertuples():
        x0 = max(r.age_lo_d, 1)
        ax.fill_between([x0, r.age_hi_d], 100 * r.rate_lo, 100 * r.rate_hi, color=SERIES[0], alpha=0.22, lw=0)
        ax.plot([x0, r.age_hi_d], [100 * r.rate] * 2, color=SERIES[0], lw=2.4)
    ax.axhline(100 * settled, color=TEXT_2, lw=1.2, ls="--")
    ax.text(360, 100 * settled - 0.5, f"after {BURNIN_SETTLED_FROM_D} days: {100 * settled:.2f} %", fontsize=8,
            color=TEXT, ha="right")
    ax.set_xscale("log")
    plain_log_ticks(ax, [1, 7, 14, 30, 90, 365], "x")
    ax.set_xlim(1, 365)
    ax.set_ylim(0, None)
    ax.set_xlabel("drive age, days (log)")
    ax.set_ylabel("failure rate, % a year (95 % interval)")
    ax.set_title("The early excess lasts two weeks", loc="left")

    ax = fig.add_subplot(gs[1])
    ax.fill_between(curve.burn_in_days, curve.idle_days_per_failure_lo / burnin.Y,
                    curve.idle_days_per_failure_hi / burnin.Y, color=SERIES[1], alpha=0.22, lw=0)
    ax.plot(curve.burn_in_days, curve.idle_days_per_failure / burnin.Y, color=SERIES[1], lw=2.4)
    ax.scatter([b_star], [r_star / burnin.Y], s=46, color=SERIES[1], edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.annotate(f"best case: {b_star} days,\n{r_star / burnin.Y:.0f} idle drive-years per failure caught",
                (b_star, r_star / burnin.Y), xytext=(26, r_star / burnin.Y * 0.42), fontsize=8, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))
    ax.axhline(1 / settled, color=TEXT_2, lw=1.2, ls="--")
    ax.text(88, 1 / settled + 3, f"no early excess: {1 / settled:.0f}", fontsize=8, color=TEXT, ha="right")
    ax.set_xlim(3, BURNIN_MAX_D)
    ax.set_ylim(0, 1 / settled * 1.25)
    ax.set_xticks([7, 14, 30, 60, 90])
    ax.set_xlabel("burn-in length, days")
    ax.set_ylabel("idle drive-years per failure caught")
    ax.set_title("What a caught failure costs", loc="left")

    ax = fig.add_subplot(gs[3])
    for i, r in by_model.iterrows():
        c = MFR_COLOR.get(r.manufacturer, NEUTRAL)
        ax.plot([100 * r.later_lo, 100 * r.later_hi], [i - 0.13] * 2, color=NEUTRAL, lw=2)
        ax.scatter([100 * r.later_rate], [i - 0.13], s=34, color=NEUTRAL, edgecolor=SURFACE, linewidth=1.1, zorder=3)
        ax.plot([100 * r.early_lo, 100 * r.early_hi], [i + 0.13] * 2, color=c, lw=2)
        ax.scatter([100 * r.early_rate], [i + 0.13], s=42, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.set_yticks(range(len(by_model)), by_model.model, fontsize=8)
    ax.set_xlim(0, None)
    ax.set_xlabel("failure rate, % a year (95 % interval)")
    h = [Line2D([], [], marker="o", ls="", color=MFR_COLOR[m], label=f"{m}, first {BURNIN_SETTLED_FROM_D} days")
         for m in MFR_COLOR if m in set(by_model.manufacturer)]
    h.append(Line2D([], [], marker="o", ls="", color=NEUTRAL, label=f"days {BURNIN_SETTLED_FROM_D}–365"))
    ax.legend(handles=h, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set_title("By model", loc="left")
    save(fig, "37_burn_in")


# ------------------------------------------------------------------------------- failure against retirement

CR_MAX_AGE_Y = 8.0                    # past this the risk set is a selected remnant (under 1,000 drives)
CR_GRACE_D = 7                        # a non-failed drive gone more than a week before the end was retired
CR_MIN_MODEL_DRIVES = 5000


def comprisk_section(M: dict) -> dict:
    """A drive leaves by failing or by being retired. Cumulative incidence of each by age (Aalen-Johansen, left
    truncated), against the 1 - Kaplan-Meier figure that treats retirement as censoring."""
    fd = forecast.load_drives(PROC / "drives.parquet")
    end = int(fd.last_day.max())
    fd["cause"] = np.where(fd.event, 1, np.where(fd.last_day < end - CR_GRACE_D, 2, 0))
    a = fd[fd.age_ok]
    grid = np.round(np.arange(0, 10.01, 0.25), 2)
    r = comprisk.aalen_johansen(a.entry_age_d / lse.Y, a.exit_age_d / lse.Y, a.cause, grid)
    fleet = pd.DataFrame({"age_y": grid, "at_risk": r["at_risk"], "in_service": r["in_service"],
                          "failed": r["cif"][1], "retired": r["cif"][2], "failed_km": r["km"][1],
                          "retired_km": r["km"][2]})
    rows = []
    for m, x in a.groupby("model"):
        if len(x) < CR_MIN_MODEL_DRIVES:
            continue
        lo, hi = float(np.quantile(x.entry_age_d, 0.05)) / lse.Y, float(np.quantile(x.exit_age_d, 0.95)) / lse.Y
        q = comprisk.aalen_johansen(x.entry_age_d / lse.Y, x.exit_age_d / lse.Y, x.cause, [hi], start=lo)
        rows.append({"model": m, "manufacturer": x.manufacturer.iloc[0], "drives": len(x), "from_age_y": lo,
                     "to_age_y": hi, "failed": float(q["cif"].get(1, [0.0])[0]),
                     "retired": float(q["cif"].get(2, [0.0])[0]), "failed_km": float(q["km"].get(1, [0.0])[0]),
                     "n_failed": int((x.cause == 1).sum()), "n_retired": int((x.cause == 2).sum())})
    by_model = pd.DataFrame(rows).sort_values("retired").reset_index(drop=True)
    fleet.to_csv(TABLES / "competing_risks_fleet.csv", index=False)
    by_model.to_csv(TABLES / "competing_risks_by_model.csv", index=False)
    fig_comprisk(fleet, by_model)
    f = fleet.set_index("age_y")
    cols = ["at_risk", "in_service", "failed", "retired", "failed_km"]
    return {
        "exits": {"failed": int((fd.cause == 1).sum()), "retired": int((fd.cause == 2).sum()),
                  "in_service_at_end": int((fd.cause == 0).sum())},
        "max_age_y": CR_MAX_AGE_Y,
        "by_age": {str(int(y)): f.loc[float(y), cols].to_dict() for y in (1, 3, 5, 7, 8, 9, 10)},
        "km_overstatement_at_max_age": float(f.loc[CR_MAX_AGE_Y, "failed_km"] - f.loc[CR_MAX_AGE_Y, "failed"]),
        "by_model": by_model.to_dict("records"),
        "largest_model_gap": float((by_model.failed_km - by_model.failed).max()),
    }


def fig_comprisk(fleet: pd.DataFrame, by_model: pd.DataFrame) -> None:
    """38: (a) where a drive is by age: failed, retired, still in service; (b) failed in service: cumulative
    incidence against 1 - Kaplan-Meier; (c) failed and retired by model over its observed ages."""
    fig = plt.figure(figsize=(14.5, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.5, 0.95], wspace=0.28)
    f = fleet[fleet.age_y <= CR_MAX_AGE_Y]
    ax = fig.add_subplot(gs[0])
    y0 = np.zeros(len(f))
    last = f.iloc[-1]
    for key, lab, col in (("failed", "failed", SERIES[7]), ("retired", "retired", SERIES[3]),
                          ("in_service", "still in service", SERIES[2])):
        y1 = y0 + 100 * f[key].to_numpy()
        ax.fill_between(f.age_y, y0, y1, color=col, lw=0)
        ax.plot(f.age_y, y1, color=SURFACE, lw=1.5)
        mid = (y0[-1] + y1[-1]) / 2
        if key == "in_service" or y1[-1] - y0[-1] >= 7:
            ax.text(CR_MAX_AGE_Y - 0.15, mid, f"{lab} {100 * last[key]:.0f} %", ha="right", va="center",
                    fontsize=9, color=_ink(col))
        else:
            ax.annotate(f"{lab} {100 * last[key]:.0f} %", (CR_MAX_AGE_Y - 0.25, mid),
                        xytext=(4.4, 44 if key == "retired" else 32), fontsize=9, color=_ink(SERIES[2]),
                        arrowprops=dict(arrowstyle="-", color=_ink(SERIES[2]), lw=0.8))
        y0 = y1
    ax.set_xlim(0, CR_MAX_AGE_Y)
    ax.set_ylim(0, 100)
    ax.grid(False)
    ax.set_xlabel("drive age, years")
    ax.set_ylabel("% of drives")
    ax.set_title("Where a drive is, by age", loc="left")

    ax = fig.add_subplot(gs[1])
    ax.plot(f.age_y, 100 * f.failed_km, "--", color=NEUTRAL, lw=2, label="1 − Kaplan–Meier: if no drive were retired")
    ax.plot(f.age_y, 100 * f.failed, "-", color=SERIES[7], lw=2.4, label="cumulative incidence: fails in service")
    gap = max(0.0, 0.9 - (last.failed_km - last.failed) * 100) / 2   # keep the two labels apart
    ax.text(CR_MAX_AGE_Y + 0.12, 100 * last.failed_km + gap, f"{100 * last.failed_km:.1f} %", fontsize=8,
            color=TEXT, ha="left", va="center")
    ax.text(CR_MAX_AGE_Y + 0.12, 100 * last.failed - gap, f"{100 * last.failed:.1f} %", fontsize=8,
            color=TEXT, ha="left", va="center")
    ax.set_xlim(0, CR_MAX_AGE_Y * 1.12)
    ax.set_xticks(np.arange(0, CR_MAX_AGE_Y + 0.1, 2))
    ax.set_ylim(0, 100 * last.failed_km * 1.42)
    ax.set_xlabel("drive age, years")
    ax.set_ylabel("% of drives failed by that age")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Retirement barely changes the answer", loc="left")

    ax = fig.add_subplot(gs[3])
    y = np.arange(len(by_model))
    ax.barh(y, 100 * by_model.failed, color=SERIES[7], edgecolor=SURFACE, linewidth=1.2, height=0.62, label="failed")
    ax.barh(y, 100 * by_model.retired, left=100 * by_model.failed, color=SERIES[3], edgecolor=SURFACE, linewidth=1.2,
            height=0.62, label="retired")
    ax.set_yticks(y, [f"{r.model} ({r.from_age_y:.1f}–{r.to_age_y:.1f} y)" for r in by_model.itertuples()], fontsize=7.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of drives, over the ages observed")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("By model", loc="left")
    save(fig, "38_competing_risks")


# =========================================================== additions for the long history (stage 6)
DECOMP_MIN_DRIVE_YEARS = 10_000   # study years before 2016-17 have too few drives for a year effect


def model_level_section(drives: pd.DataFrame, cuts) -> dict:
    """Brand compared across drive models rather than drive-years, and the year-to-year AFR swings split into
    what the fleet's age and model mix predicts and a calendar-year effect (bbrel.apc)."""
    cells = apc.model_cells(drives, cuts)
    cr = apc.cluster_robust_brand(cells)
    cr.to_csv(TABLES / "brand_clustered_by_model.csv", index=False)
    eff, yrs, ages, m, cc = apc.model_effects(cells)
    first = pd.to_datetime(drives.groupby("model").first_date.min()).dt.year
    eff["first_year"] = eff.model.map(first)
    eff["rate_at_ref_pct"] = 100 * np.exp(eff.log_rate)   # failures per drive-year at age 3-4, reference year
    eff.sort_values("log_rate").to_csv(TABLES / "model_effects.csv", index=False)
    br, bi = apc.brand_meta(eff)
    brv, bvi = apc.brand_meta(eff, vintage=first)
    meta = pd.concat([br.assign(vintage=False), brv.assign(vintage=True)], ignore_index=True)
    meta.to_csv(TABLES / "brand_meta_regression.csv", index=False)
    g = apc.decompose_years(cc, m, yrs)
    g.insert(1, "label", g.period.str[:4].astype(int).map(timeline.label))
    g.to_csv(TABLES / "afr_year_decomposition.csv", index=False)
    ages.to_csv(TABLES / "model_effects_age_bands.csv", index=False)
    shares = apc.variance_shares(g[g.drive_years >= DECOMP_MIN_DRIVE_YEARS])
    fig_model_level(eff, meta, g)
    pick = lambda t: t.set_index("manufacturer" if "manufacturer" in t else "term")[  # noqa: E731
        [c for c in ("irr", "irr_lo", "irr_hi", "ratio", "lo", "hi", "p_value") if c in t]].round(4).to_dict("index")
    return {"models_in_cells": int(cells.model.nunique()), "models_in_effects": int(len(eff)),
            "min_model_failures": apc.MIN_MODEL_FAILURES, "dispersion": float(m.scale),
            "quasi_poisson": pick(cr[cr.errors == "quasi-Poisson"]),
            "clustered_by_model": pick(cr[cr.errors == "clustered by model"]),
            "meta": pick(br), "meta_vintage": pick(brv), "tau2": bi["tau2"], "tau2_with_vintage": bvi["tau2"],
            "models_by_manufacturer": bi["models_by_manufacturer"],
            "years": g.round(4).to_dict("records"), "variance": shares,
            "mix_first_last": [float(g.afr_from_age_and_model_mix_pct.iloc[0]),
                               float(g.afr_from_age_and_model_mix_pct.iloc[-1])]}


def fig_model_level(eff: pd.DataFrame, meta: pd.DataFrame, g: pd.DataFrame) -> None:
    """41: (a) each model's failure rate at age 3-4 against the year it entered the fleet, by brand; (b) observed
    AFR by study year against what the age and model mix predicts, with the year effect."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
    for mf, d in eff.groupby("manufacturer"):
        a1.scatter(d.first_year + np.random.default_rng(0).uniform(-0.2, 0.2, len(d)), d.rate_at_ref_pct,
                   s=12 + 60 * np.sqrt(d.failures / eff.failures.max()), color=MFR_COLOR.get(mf, NEUTRAL),
                   alpha=0.8, label=mf, edgecolor="none")
    a1.set_yscale("log")
    plain_log_ticks(a1, [0.25, 0.5, 1, 2, 4, 8, 16], axis="y")
    a1.set_xlabel("year the model first appears in the fleet")
    a1.set_ylabel("AFR %, age 3-4, 2025–26 (model effect)")
    v = meta[meta.vintage & (meta.term == "vintage_per_year")].iloc[0]
    a1.set_title(f"Drive models: {v.ratio:.2f}× the rate per later year of entry ({v.lo:.2f}–{v.hi:.2f})", fontsize=10)
    a1.legend(fontsize=8, loc="upper left")
    g = g[g.drive_years >= DECOMP_MIN_DRIVE_YEARS].reset_index(drop=True)   # the 2014-16 fleet is too small
    x = np.arange(len(g))
    a2.plot(x, g.afr_pct, "-o", color=SERIES[0], ms=5, label="observed AFR")
    a2.plot(x, g.afr_from_age_and_model_mix_pct, "-o", color=NEUTRAL, ms=5,
            label="age and model mix alone (year effect of 2025–26)")
    a2.set_xticks(x, g.label, rotation=45)
    a2.set_ylabel("AFR %")
    a2.set_ylim(0, None)
    b = a2.twinx()
    b.bar(x, g.year_effect, width=0.5, color=SERIES[3], alpha=0.25, label="year effect (right)")
    b.set_ylabel("year effect (rate ratio vs 2025–26)")
    b.set_ylim(0, max(3, float(g.year_effect.max()) * 1.4))
    b.grid(False)
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a2.set_ylim(0, float(g.afr_pct.max()) * 1.45)
    a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", ncol=2)
    a2.set_title("Fleet AFR: the trend is aging, the swings are calendar years", fontsize=10)
    fig.tight_layout()
    save(fig, "41_model_level_and_years")


def drift_summary(drift: pd.DataFrame) -> dict:
    base = drift[(drift.subset == "all") & (drift.train == "3y") & (drift.horizon_d == predict.HORIZON)].set_index("study_year")
    allh = drift[(drift.subset == "all") & (drift.train == "all")].set_index("study_year")
    out = {"years": int(len(base)),
           "all_history_beats_3y": int((allh.logistic_pr_auc > base.logistic_pr_auc).sum()),
           "median_pr_auc_3y": float(base.logistic_pr_auc.median()),
           "median_pr_auc_all_history": float(allh.logistic_pr_auc.median())}
    for h, d in drift[(drift.subset == "all") & (drift.train == "3y")].groupby("horizon_d"):
        out[f"horizon_{h}"] = {"median_pr_auc": float(d.logistic_pr_auc.median()),
                               "median_roc_auc": float(d.logistic_roc_auc.median()),
                               "median_lift": float(d.logistic_lift.median()),
                               "median_rule_pr_auc": float(d.rule_pr_auc.median()),
                               "median_prevalence": float(d.prevalence.median())}
    for sub in ("new models", "established models"):
        d = drift[drift.subset == sub]
        out[sub.replace(" ", "_")] = {"median_pr_auc": float(d.logistic_pr_auc.median()),
                                      "median_roc_auc": float(d.logistic_roc_auc.median()),
                                      "median_lift": float(d.logistic_lift.median()),
                                      "failures_7d_rows": int(d.test_pos.sum())}
    return out


def calibration_section(rbt: pd.DataFrame, fw_tot: dict, d1) -> dict:
    cal = forecast.calibrated_intervals(rbt)
    cal.to_csv(TABLES / "forecast_rolling_calibrated.csv", index=False)
    win = {w: forecast.calibration_summary(forecast.calibrated_intervals(rbt, window=w)) for w in (4, 8)}
    fwd = forecast.calibrate_forward(rbt, fw_tot["expected"], fw_tot["pi_disp_hi"], 12, str(d1))
    fig_calibration(cal, fwd)
    return {"level": 0.9, "min_prior": 3, "summary": forecast.calibration_summary(cal),
            "trailing_window": win, "next_year": fwd, "model_interval_next_year": [fw_tot["pi_disp_lo"], fw_tot["pi_disp_hi"]],
            "bias_mean_log_12m": float(np.log(rbt[rbt.horizon_months == 12].actual_over_expected).mean()),
            "sd_log_12m": float(np.log(rbt[rbt.horizon_months == 12].actual_over_expected).std(ddof=1)),
            "sd_log_6m": float(np.log(rbt[rbt.horizon_months == 6].actual_over_expected).std(ddof=1))}


def fig_calibration(cal: pd.DataFrame, fwd: dict) -> None:
    """42: rolling forecasts with the model's own 90 % interval and the calibrated one."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for a, (h, g) in zip(axes, cal.groupby("horizon_months")):
        x = pd.to_datetime(g.origin)
        a.fill_between(x, g.pi_cal_lo, g.pi_cal_hi, color=SERIES[1], alpha=0.18, step=None,
                       label="calibrated 90 % (earlier forecasts' errors)")
        a.vlines(x, g.pi_disp_lo, g.pi_disp_hi, color=SERIES[0], lw=4, alpha=0.6, label="model's own 90 %")
        a.plot(x, g.actual, "o", color=TEXT, ms=4, label="actual")
        cov = g[g.pi_cal_lo.notna()]
        a.set_title(f"{h}-month horizon: own interval covers {cov.inside_pi_disp.mean():.0%}, "
                    f"calibrated {cov.inside_pi_cal.astype(bool).mean():.0%} ({len(cov)} origins)", fontsize=10)
        a.set_ylabel("failures in the frozen fleet")
        a.set_ylim(0, None)
    axes[1].errorbar([pd.Timestamp(cal.origin.max()) + pd.DateOffset(months=6)],
                     [fwd["expected"]], yerr=[[fwd["expected"] - fwd["pi_cal_lo"]], [fwd["pi_cal_hi"] - fwd["expected"]]],
                     fmt="s", color=SERIES[1], ms=6, capsize=4, label="next year, calibrated")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "42_calibrated_forecast")


CUSUM_RR, CUSUM_H = 2.0, 3.0


def prospective_section(daily: pd.DataFrame) -> dict:
    """Real-time detection of the retrospective clusters: a CUSUM replayed week by week (bbrel.spc)."""
    fl = daily.groupby("date", as_index=False)[["drives", "failures"]].sum()
    wk = spc.weekly_u_chart(fl)
    start = str(timeline.year_span(YEARS[0])[0])
    grid = spc.cusum_grid(wk, CLUSTERS, start=start)
    grid.to_csv(TABLES / "cusum_grid.csv", index=False)
    cus = spc.prospective_cusum(wk, rr=CUSUM_RR, h=CUSUM_H, start=start)
    cus.to_csv(TABLES / "cusum_weekly.csv", index=False)
    per, sm = spc.score_prospective(cus, CLUSTERS)
    per.to_csv(TABLES / "cusum_clusters.csv", index=False)
    fig_cusum(cus, CLUSTERS)
    return {"rr": CUSUM_RR, "h": CUSUM_H, "baseline_weeks": 52, "lag_weeks": 4, **sm,
            "clusters": per.round(2).to_dict("records"), "grid": grid.round(4).to_dict("records")}


def fig_cusum(cus: pd.DataFrame, clusters: pd.DataFrame) -> None:
    """43: weekly failures / trailing-baseline expectation, CUSUM alarms and the retrospective clusters."""
    c = cus[cus.expected.notna()]
    x = pd.to_datetime(c.date)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True, height_ratios=(2, 1))
    for r in clusters.itertuples():
        for a in (a1, a2):
            a.axvspan(pd.Timestamp(r.start), pd.Timestamp(r.end) + pd.Timedelta(1, "D"), color=SERIES[3], alpha=0.2, lw=0)
    a1.plot(x, c.ratio, color=SERIES[0], lw=1)
    a1.axhline(1, color=NEUTRAL, lw=1)
    al = c[c.alarm]
    a1.plot(pd.to_datetime(al.date), al.ratio, "v", color=SERIES[7], ms=6, label="CUSUM alarm")
    a1.set_ylabel("failures / trailing baseline")
    a1.set_title(f"Real-time cluster detection (CUSUM, rate ratio {CUSUM_RR:g}, h = {CUSUM_H:g}); "
                 f"shaded: clusters found afterwards", fontsize=10)
    a1.legend(fontsize=8, loc="upper left")
    a2.plot(x, c.cusum, color=TEXT_2, lw=1)
    a2.axhline(CUSUM_H, color=SERIES[7], lw=1, ls="--")
    a2.plot(pd.to_datetime(al.date), np.full(len(al), CUSUM_H), "v", color=SERIES[7], ms=5)   # S resets after an alarm
    a2.set_ylabel("CUSUM")
    fig.tight_layout()
    save(fig, "43_prospective_cusum")


def retirement_section(pcon) -> dict:
    c = retire.cells(pcon, PROC / "drives.parquet", years_from=str(timeline.year_span(YEARS[0])[0]))
    c.to_csv(TABLES / "retirement_cells.csv", index=False)
    glm = retire.retirement_glm(c)
    hy, hs = retire.hidden_failures(c)
    hy.insert(1, "label", hy.study_year.map(timeline.label))
    hy.to_csv(TABLES / "retirement_hidden_failures.csv", index=False)
    return {"end_margin_days": retire.END_MARGIN_D, "alarm_rule": "policy_high (SMART 197/198 > 0 or 187 > 0)",
            **glm, "hidden": hs, "by_year": hy.round(3).to_dict("records")}


def fault_tree_only() -> None:
    """Rerun only the fault tree on the stored metrics (after scripts/repair_window.py), and store it back."""
    setup()
    M = json.loads(METRICS.read_text())
    M["fault_tree"] = fta_section(M)
    M["fmea"]["measured"] = fmea_measured(M)
    METRICS.write_text(json.dumps(M, indent=2, default=_json))
    print(json.dumps(M["fault_tree"], indent=1, default=_json))


if __name__ == "__main__":
    import sys
    fault_tree_only() if sys.argv[1:] == ["--fault-tree"] else main()

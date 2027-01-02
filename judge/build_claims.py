"""The claims to judge: what reports/FULL_HISTORY.md says, one sentence at a time, each with the results that back it.

    python judge/build_claims.py            # writes judge/claims.json

About half say what the report says, reworded where a sentence needs the text around it. The rest were changed on purpose so
that the evidence no longer supports them. That is the answer key: it was fixed before any model saw a claim. The changes are about wording (cause for
association, certainty for chance, a wider scope, a reversed direction, a glossary term used wrongly), because code already checks the numbers.
The evidence is made from the results files on every run, never typed in.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
M = json.loads((ROOT / "reports/metrics.json").read_text())
S = json.loads((HERE / "one_year_study.json").read_text())             # the one-year study's own results
ALL = json.loads((ROOT / "reports/survivorship.json").read_text())


def t(name):
    return pd.read_csv(ROOT / "reports/tables" / f"{name}.csv")


def ci(x, lo, hi, d=2):
    return f"{x:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def p_(p):
    return "below 0.001" if p < 0.001 else f"{p:.3f}"


def table(title, columns, rows, note=""):
    return {"title": title, "columns": columns, "rows": [[str(c) for c in r] for r in rows], "note": note}


def irr(d):
    return ci(d["irr"], d["irr_lo"], d["irr_hi"])


def ratio(d):
    return ci(d["ratio"], d["lo"], d["hi"])


def evidence() -> dict:
    f, sf, ml = M["fleet"], S["fleet"], M["model_level"]
    e = {}
    e["fleet"] = table("The two data sets", ["", "One-year study", "Full history"], [
        ["Period", " to ".join(sf["dates"]), " to ".join(f["dates"])], ["Drive models", sf["models"], f["models"]], ["Drives", f"{sf['drives']:,}", f"{f['drives']:,}"],
        ["Drive-days", f"{sf['drive_days']:,}", f"{f['drive_days']:,}"], ["Failures", f"{sf['failures']:,}", f"{f['failures']:,}"],
        ["AFR, % (95% interval)", ci(sf["afr_pct"], sf["afr_lo"], sf["afr_hi"]), ci(f["afr_pct"], f["afr_lo"], f["afr_hi"])]])
    y = t("afr_year_decomposition")
    y = y[y.drive_years > 10_000]
    e["years"] = table("Failure rate by study year", ["Study year", "AFR, %", "AFR expected from the fleet's ages and models alone, %", "Year effect: actual / expected (95% interval)"],
                       [[r.label, f"{r.afr_pct:.2f}", f"{r.afr_from_age_and_model_mix_pct:.2f}", "1 (the reference year)" if r.year_effect == 1 else ci(r.year_effect, r.year_effect_lo, r.year_effect_hi)] for r in y.itertuples()],
                       f"Correlation between the expected rates and the year effects: {ml['variance']['corr_mix_year']:.2f}.")
    b = lambda k: [k, irr(ml["quasi_poisson"][k]), f"{irr(ml['clustered_by_model'][k])}, p = {p_(ml['clustered_by_model'][k]['p_value'])}", ratio(ml["meta"][k]), ratio(ml["meta_vintage"][k])]  # noqa: E731
    v = ml["meta_vintage"]["vintage_per_year"]
    e["brand"] = table("Failure rate compared with Toshiba (95% interval). Below 1 means fewer failures. All adjusted for age, capacity and year",
                       ["Brand", "Drives counted as independent", "Allowing for drives of one model being alike", "Every model counts equally", "Every model counts equally, and entry year included"],
                       [b("HGST"), b("Seagate"), b("WDC"), ["Each year later the model entered the fleet", "", "", "", f"{ratio(v)}, p = {p_(v['p_value'])}"]])
    e["brand_study"] = table("Failure rate compared with Toshiba, one-year study (95% interval)", ["Brand", "Rate ratio"], [[k, irr(S["glm_manufacturer_irr"][k])] for k in ("HGST", "Seagate", "WDC")])
    n = ml["models_by_manufacturer"]
    e["models"] = table("Models behind the brand comparison (10 or more failures)", ["Brand", "Models", "Rate against Toshiba, every model counting equally (95% interval)"],
                        [[k, n[k], ratio(ml["meta"][k]) if k in ml["meta"] else "1"] for k in ("Seagate", "Toshiba", "HGST", "WDC")],
                        f"Spread between models of one brand: τ² = {ml['tau2']:.2f}, so one standard deviation is a factor of {2.718281828 ** ml['tau2'] ** .5:.1f} up or down.")
    name = {"wear-out (increasing hazard)": "Wear-out", "random / constant hazard": "Constant", "infant mortality (decreasing hazard)": "Infant mortality", "shape not identifiable (narrow age window)": "Can't be identified"}
    e["regimes"] = table("How each model's failure rate changes with age (number of models)", ["", "One-year study", "Full history"],
                         [[label, S["weibull_regimes"].get(k, 0), M["weibull_regimes"].get(k, 0)] for k, label in name.items()])
    study = {r["band_lo"]: r for r in S["afr_by_age_band_fleet"]}
    e["ages"] = table("Failures per 100 drive-years by age (95% interval)", ["Age, years", "One-year study", "Full history"],
                      [[f"{r.band_lo:g} to {r.band_hi:g}", ci(study[r.band_lo]["afr_pct"], study[r.band_lo]["afr_lo"], study[r.band_lo]["afr_hi"]) if r.band_lo in study else "", ci(r.afr_pct, r.afr_lo, r.afr_hi)]
                       for r in t("afr_by_age_band_fleet").itertuples() if r.drive_years > 500])
    cur, every = ALL["current models"], ALL["all models"]
    w = lambda d: ci(d["workload"]["rr_per_doubling"], d["workload"]["lo"], d["workload"]["hi"])  # noqa: E731
    e["workload"] = table("Failure rate for each doubling of the data read and written (95% interval)", ["", "Rate ratio", "Drive models", "Failures"],
                          [["Models in service today", w(cur), cur["workload"]["models"], f"{cur['workload']['failures']:,}"], ["All models, retired ones included", w(every), every["workload"]["models"], f"{every['workload']['failures']:,}"]],
                          "Drives were compared as they were found. Nobody assigned them a workload.")
    b1, b0 = M["batches"]["install cohort"], S["batches"]["install cohort"]
    e["batches"] = table("Do drives of one model, installed in the same month at the same datacenter, share a failure rate?", ["", "One-year study", "Full history"],
                         [["Models tested", b0["models"], b1["models"]], ["Models whose batches clearly differ", b0["significant"], b1["significant"]], ["Spread between batches, τ²", f"{b0['tau2_pooled']:.2f}", f"{b1['tau2_pooled']:.2f}"]],
                         "Backblaze publishes no batch numbers. Model, datacenter and install month stand in for them.")
    x = b1["timing"]
    e["pairs"] = table("Do failures of one batch come close together in time?", ["", "Value"],
                       [["Pairs of failures in one batch within 14 days", f"{x['pairs_observed']:,}"], ["Expected if age alone set the timing (from shuffling)", f"{x['pairs_null_mean']:,.0f}"], ["Observed / expected", f"{x['excess_ratio']:.3f}"], ["p", p_(x["p_value"])]])
    k1, k0 = M["temperature_arrhenius"], S["temperature_arrhenius"]
    e["temperature"] = table("Does heat speed up failures? Activation energy: above 0 means hotter drives fail sooner", ["", "One-year study", "Full history"],
                             [["Activation energy, eV (95% interval)", ci(k0["ea_ev"], k0["ea_lo"], k0["ea_hi"]), ci(k1["ea_ev"], k1["ea_lo"], k1["ea_hi"])], ["p for a curved relation", p_(k0["quad_p"]), f"{k1['quad_p']:.4f}"]],
                             f"Nearly all drives (98%) ran between {k1['temp_p01']:.0f} and {k1['temp_p99']:.0f} °C.")
    c = t("survivorship_brand_clustered")
    gone = ALL["retired_models"]
    e["retired_models"] = table("Models still in service, and all models", ["", "Models in service today", "All models, retired ones included"],
                                [["Models", cur["models"], every["models"]], ["Failures", f"{cur['failures']:,}", f"{every['failures']:,}"], ["AFR, %", f"{cur['afr_pct_all_years']:.2f}", f"{every['afr_pct_all_years']:.2f}"], *brand_rows(c)],
                                "Rate ratios allow for drives of one model being alike. Retired models by brand: " + "; ".join(f"{k}, {d['models']} models, AFR {d['afr_pct']:.2f}%" for k, d in gone["by_manufacturer"].items() if k != "Other") + ".")
    win = t("special_cause_windows")
    h, pooled = win[win.window == "holiday"], M["special_causes"]["holiday"]["pooled"]
    e["holiday"] = table("Failures from Dec 19 to Jan 4, against the rest of the same year", ["Study year", "Failures", "Rate ratio (95% interval)"],
                         [*[[r.label, r.failures, ci(r.rate_ratio, r.rr_lo, r.rr_hi)] for r in h.itertuples()], ["All nine years", pooled["failures_in"], ci(pooled["rate_ratio"], pooled["rr_lo"], pooled["rr_hi"])]],
                         "The data has only the day each failure was recorded. It says nothing about who was at work.")
    k = win[win.window == "cluster"]
    pooled = M["special_causes"]["clusters"]["pooled"]
    e["clusters"] = table("Failure clusters: runs of weeks above the year's control limit", ["Starts", "Study year", "Weeks", "Failures", "Rate against the rest of its year (95% interval)"],
                          [*[[r.start, r.label, f"{r.weeks:g}", f"{r.failures:,}", ci(r.rate_ratio, r.rr_lo, r.rr_hi)] for r in k.itertuples()], ["All eight", "", f"{k.weeks.sum():g}", f"{pooled['failures_in']:,}", ci(pooled["rate_ratio"], pooled["rr_lo"], pooled["rr_hi"])]],
                          "Weeks are called clusters because their counts were high. Nine study years were searched.")
    g = t("cluster_fingerprint")
    what = {"silent": "Silent: no media error in the 150 days before", "red": "Media errors above the red limit", "old_warning": "First warning 90 or more days old"}
    for key, start, when in (("cluster_2019", "2019-10-07", "October to November 2019"), ("cluster_2023", "2023-03-20", "March to May 2023"), ("cluster_2026", "2026-04-06", "April to May 2026")):
        e[key] = table(f"Failures in the {when} cluster, against the rest of that year's", ["Failures that were", "Share in the cluster", "Share in the rest of the year", "Odds ratio (95% interval)"],
                       [[what[r.measure], f"{100 * r.share_window:.0f}%", f"{100 * r.share_other:.0f}%", ci(r.odds_ratio, r.or_lo, r.or_hi)] for r in g[g.cluster == start].itertuples()], "The data doesn't say why a drive was taken out.")
    e["cluster_2023"]["title"] = "Failures in two clusters, each against the rest of its own year's"
    for key, label in (("cluster_2023", "March to May 2023"), ("cluster_2026", "April to May 2026")):
        rows = [[label, *r] for r in e[key]["rows"]]
        e["cluster_2023"]["rows"] = rows if key == "cluster_2023" else e["cluster_2023"]["rows"] + rows
    e["cluster_2023"]["columns"] = ["Cluster", *e["cluster_2023"]["columns"]]
    u, q = t("cusum_grid"), M["prospective"]
    e["cusum"] = table("The live alarm replayed week by week, tuned to a doubling of failures", ["Threshold h", "Clusters caught, of 8", "Median delay, days", "Alarms away from any cluster, per year"],
                       [[f"{r.h:g}", r.caught, f"{r.median_delay_days:g}", f"{r.false_alarms_per_year:.1f}"] for r in u[u.rr == 2].itertuples()],
                       f"At the chosen h = 3: {q['false_alarm_episodes']} alarms away from any cluster in {q['years_scored']:.0f} years.")
    roll, cal = M["forecast"]["rolling"]["summary"], M["forecast"]["calibrated"]["summary"]
    e["forecast"] = table("Past forecasts of the number of failures, scored on what then happened", ["", "6 months ahead", "12 months ahead"],
                          [["Forecasts scored", roll["6"]["origins"], roll["12"]["origins"]], ["Median of actual / forecast", *(f"{roll[h]['median_actual_over_expected']:.2f}" for h in ("6", "12"))],
                           ["Actual fell inside the 90% interval", *(f"{round(roll[h]['coverage_pi_disp'] * roll[h]['origins'])} of {roll[h]['origins']}" for h in ("6", "12"))], ["Mean absolute error", *(f"{roll[h]['mean_abs_pct_error']:.0f}%" for h in ("6", "12"))]])
    e["calibrated"] = table("The forecast's 90% interval before and after widening it by past errors", ["", "6 months ahead", "12 months ahead"],
                            [["Forecasts scored", cal["6"]["origins"], cal["12"]["origins"]], ["Model's own interval held the actual", *(f"{100 * cal[h]['coverage_pi_disp']:.0f}%" for h in ("6", "12"))],
                             ["Widened interval held the actual", *(f"{100 * cal[h]['coverage_pi_cal']:.0f}%" for h in ("6", "12"))], ["Median full width of the widened interval, share of the forecast", *(f"{cal[h]['median_width_pi_cal_pct']:.0f}%" for h in ("6", "12"))]])
    nx, nc = M["forecast"]["next_year"], M["forecast"]["calibrated"]["next_year"]
    e["next_year"] = table("Forecast for October 2026 to September 2027", ["", "Failures"],
                           [["Forecast", f"{nx['expected']:,.0f}"], ["Model's own 90% interval", f"{nx['pi_disp_lo']:,} to {nx['pi_disp_hi']:,}"], ["Interval widened by past errors", f"{nc['pi_cal_lo']:,.0f} to {nc['pi_cal_hi']:,.0f}"], ["Actual, the year before", f"{nx['last_year_failures']:,}"]],
                           "No failure from the forecast period is in the data yet.")
    s = t("spares_rolling_summary")
    s = s[(s.pooling == "model") & (s.lead_weeks == 4)].set_index("method")
    e["spares"] = table("Spare drives stocked per model, tested on the six months after each of 17 dates. Target: short in 5% of windows", ["Stock set from", "Mean share of windows short", "Dates that met the target"],
                        [[label, f"{100 * s.mean_stockout_share[k]:.1f}%", f"{s.origins[k] - s.origins_over_target[k]} of {s.origins[k]}"] for k, label in (("nb", "The forecast plus its measured spread"), ("poisson", "The forecast alone"), ("rate", "The last half-year's rate"))])
    r = t("shrinkage_year_ahead")
    e["shrunk"] = table("Predicting each small model's failures a year ahead: mean error, in failures", ["Study year", "Small models", "Model's own past rate", "Shrunk toward the fleet", "Every model taken as average"],
                        [*[[a.label, a.n_small, f"{a.mae_raw_small:.1f}", f"{a.mae_shrunk_small:.1f}", f"{a.mae_fleet_average_small:.1f}"] for a in r.itertuples()],
                         ["Mean of the years", "", f"{r.mae_raw_small.mean():.1f}", f"{r.mae_shrunk_small.mean():.1f}", f"{r.mae_fleet_average_small.mean():.1f}"]])
    a1, a0 = M["policy_sim"]["monitoring"], S["policy_sim"]["monitoring"]
    e["monitoring"] = table("How well the SMART warning works. A catch, in the full history: the first alarm came at most a year before the failure", ["", "One-year study", "Full history"],
                            [["Failures caught", f"{100 * a0['catch']:.0f}%", f"{100 * a1['catch']:.0f}%"], ["Median days from alarm to failure", f"{a0['lead_median_d']:.0f}", f"{a1['lead_median_d']:.0f}"], ["False alarms per 100 drive-years", f"{100 * a0['false_alarm_rate_per_drive_year']:.1f}", f"{100 * a1['false_alarm_rate_per_drive_year']:.1f}"]],
                            "The one-year study counted inside a one-year window, not over a fixed year after each alarm.")
    z = t("policy_sim_summary")
    z = z[z.false_alarm_scale == 1]
    e["policy"] = table("Simulated cost of each replacement policy, as a share of running drives to failure", ["A failure costs this many planned swaps", "Replace by age", "Monitoring", "Age + monitoring", "Later age + monitoring"],
                        [[n, *(f"{100 * z[(z.cost_ratio == n) & (z.policy == k)].cost_vs_rtf.iloc[0]:.1f}%" for k in ("age", "monitoring", "age + monitoring", "later age + monitoring"))] for n in (2, 3, 5, 10, 20)],
                        "Results of a simulation. Backblaze's real costs aren't public.")
    cm = M["cm_efficacy"]
    e["silent"] = table("Failures with no media error on any day before", ["Group", "Failures", "Silent share"],
                        [["All", f"{cm['failures_scored']:,}", f"{100 * cm['silent_share']:.0f}%"], *[[k, f"{d['failures']:,}", f"{100 * d['silent_share']:.0f}%"] for k, d in cm["by_manufacturer"].items()],
                         *[[f"Age {d['age_band'][1:-1].replace(', ', ' to ')} years", f"{d['failures']:,}", f"{100 * d['silent_share']:.0f}%"] for d in cm["by_age"] if d["failures"] > 100]])
    pr = t("prediction_by_year")
    e["prediction"] = table("Predicting failure within 7 days. PR-AUC: higher is better", ["Test year", "Logistic regression", "Gradient boosting", "Simple SMART rule", "Failures caught by the rule", "Caught by gradient boosting at the same flag rate"],
                            [*[[a.label, f"{a.logistic_pr_auc:.3f}", f"{a.gbm_pr_auc:.3f}", f"{a.rule_pr_auc:.4f}", f"{100 * a.rule_recall:.0f}%", f"{100 * a.gbm_recall_at_rule_budget:.0f}%"] for a in pr.itertuples()],
                             ["Median", f"{pr.logistic_pr_auc.median():.3f}", f"{pr.gbm_pr_auc.median():.3f}", f"{pr.rule_pr_auc.median():.4f}", f"{100 * pr.rule_recall.median():.0f}%", f"{100 * pr.gbm_recall_at_rule_budget.median():.0f}%"]])
    d = t("prediction_drift")
    m_ = lambda h, col: d[(d.horizon_d == h) & (d.train == "3y") & (d.subset == "all")][col].median()  # noqa: E731
    e["horizon"] = table("Logistic regression at three horizons (median of seven test years)", ["Failure within", "PR-AUC", "PR-AUC / chance", "ROC-AUC"], [[f"{h} days", f"{m_(h, 'logistic_pr_auc'):.3f}", f"{m_(h, 'logistic_lift'):.0f}×", f"{m_(h, 'logistic_roc_auc'):.2f}"] for h in (7, 30, 90)])
    piv = lambda col, **q: d[(d.horizon_d == 7) & (d.train == q.get("train", "3y")) & (d.subset == q["subset"])].set_index("label")[col]  # noqa: E731
    p3, pall = piv("logistic_pr_auc", subset="all"), piv("logistic_pr_auc", subset="all", train="all")
    e["training"] = table("Does training on more years help? PR-AUC at 7 days", ["Test year", "Last three years", "Every earlier year"], [*[[k, f"{p3[k]:.4f}", f"{pall[k]:.4f}"] for k in p3.index], ["Median", f"{p3.median():.3f}", f"{pall.median():.3f}"]])
    new, old = piv("logistic_roc_auc", subset="new models"), piv("logistic_roc_auc", subset="established models")
    e["new_models"] = table("Ranking drives by risk (ROC-AUC: 0.5 is chance, 1 is perfect)", ["Test year", "Models under 12 months in the fleet", "Established models"], [[k, f"{new[k]:.2f}", f"{old[k]:.2f}"] for k in new.index])
    rt = M["retirement"]
    a, na, rr = rt["totals"]["alarmed"], rt["totals"]["not_alarmed"], rt["retirements"]
    hid = t("retirement_hidden_failures")
    e["retired"] = table("Are drives with a warning taken out more often?", ["", "With a warning", "Without"],
                         [["Retired, per 100 drive-years", f"{100 * a['retire_per_drive_year']:.1f}", f"{100 * na['retire_per_drive_year']:.1f}"], ["Failed, per 100 drive-years", f"{100 * a['fail_per_drive_year']:.1f}", f"{100 * na['fail_per_drive_year']:.1f}"]],
                         f"Retired, with / without, for the same model, year and age: {ci(rr['rate_ratio'], rr['lo'], rr['hi'])}. Failures probably avoided by early retirement: {rt['hidden']['hidden_failures']:.0f} in nine years, "
                         f"{100 * hid.hidden_failures.sum() / hid.observed_failures.sum():.1f}% of those observed; highest year {hid.hidden_share_pct.max():.1f}%.")
    ls = t("lse_by_year")
    e["pending"] = table("Drives reporting unreadable (pending) sectors", ["Study year", "Share of drive-days", "New episodes per 100 drive-years"], [[r.label, f"{100 * r.prevalence:.2f}%", f"{r.onsets_per_100_drive_years:.1f}"] for r in ls[ls.study_year >= 2017].itertuples()],
                         f"All years together: {100 * M['lse']['prevalence']:.2f}% of drive-days.")
    sp = t("spc_by_year")
    e["trend"] = table("Change in the failure rate within each study year", ["Study year", "Change per 30 days, % (95% interval)", "Weeks outside the year before's limits"], [[r.label, ci(r.trend_pct_per_30d, r.trend_lo, r.trend_hi, 1), "" if r.study_year == sp.study_year.min() else r.p2_high_weeks + r.p2_low_weeks] for r in sp.itertuples()])
    return e


def brand_rows(c):
    rows = []
    for k in ("WDC", "HGST", "Seagate"):
        got = []
        for b in ("current models", "all models"):
            r = c[(c.build == b) & (c.manufacturer == k) & (c.errors != "quasi-Poisson")].iloc[0]
            got.append(ci(r.irr, r.irr_lo, r.irr_hi))
        rows.append([f"{k} against Toshiba, rate ratio (95% interval)", *got])
    return rows


# (evidence, the report's words) or (evidence, the report's words, the words after the change, what kind of change)
CLAIMS = [
    ("fleet", "Their history covers 432,708 drives, 596.0 million drive-days and 22,953 failures"),
    ("brand", "WDC fails at 0.57× Toshiba's rate (0.43–0.76), and that holds with errors clustered by drive model (0.37–0.88)"),
    ("brand", "HGST and Seagate do not differ from Toshiba"),
    ("brand", "Only WDC stands apart among the manufacturers, and with so few WDC models the evidence for it is closer to five data points than to 100,000 drives"),
    ("brand_study", "In one year the intervals were too wide to see either effect"),
    ("regimes", "With up to eight years per model, more than twice as many models show wear-out"),
    ("regimes", "The regime shift in the Weibull table is a consequence of age coverage"),
    ("ages", "0.8–1.1 % to 2.5 y, then a steady rise: 1.5 % at 3, 2.2 % at 5, 3.7 % at 6.5 y"),
    ("ages", "About 1 % to 1.5 y, a dip to 0.5–0.6 % at 2–3 y"),
    ("batches", "22 of 23 models show significant cohort effects"),
    ("temperature", "still no acceleration in the fleet's range"),
    ("models", "That spread is bigger than any brand difference"),
    ("models", "one standard deviation is a factor of 1.8 either way"),
    ("brand", "WDC's advantage holds with clustered errors"),
    ("brand", "In the meta-regression, which weighs each model equally rather than by its drive count, it points the same way but could be chance"),
    ("brand", "Newer generations may fail more, at the same age and in the same year, but it could be chance"),
    ("brand", "Seagate's models skew older, so vintage raises its ratio from 1.27 to 1.47"),
    ("years", "the mix alone predicts a rise, from 0.46 % in 2016–17 to 1.34 % in 2025–26, with a dip in 2020–22"),
    ("years", "2018–19 runs at 1.8× its mix prediction (1.21–2.72), and 2021–24 at 1.5–1.6×"),
    ("years", "so the data don't show that aging drove a rise"),
    ("retired_models", "WDC, vintage and workload do not depend on the filter"),
    ("retired_models", "HGST drops to 0.67×, though not significantly once models are the unit"),
    ("retired_models", "its retired 4 TB models were very reliable"),
    ("holiday", "the window is below 1 in 8 of 9 years, and significantly below in 5"),
    ("holiday", "2025–26 was the deepest by far"),
    ("clusters", "Failure clusters are a regular event, not an April 2026 anomaly"),
    ("clusters", "Because clusters are selected for being high, treat that ratio as a stress value, not an estimate"),
    ("clusters", "Eight are found, in six of the nine years"),
    ("cluster_2026", "Those failures carried older media warnings and were less often silent, as a technician pulling flagged drives would produce"),
    ("cluster_2019", "failures may have been more often silent (1.34, 0.95–1.88)"),
    ("cluster_2019", "That is the pattern of an acute stressor, not a sweep"),
    ("cusum", "A higher threshold trades detection for quiet: at h = 6, 7 of 8 clusters are caught and 0.7 false episodes a year remain"),
    ("forecast", "The point forecast is unbiased at six months"),
    ("forecast", "Its interval, though, is far too narrow"),
    ("next_year", "An honest 90 % interval for next year's failures is wide"),
    ("spares", "The study's method stays the best of the three. It reached the 5 % target at only 5 of 17 origins, though"),
    ("shrunk", "but the first two years, with only five and nine age-usable models, make up most of that gap"),
    ("shrunk", "Against \"every model is average\" (10) it won in 6 of 9 years, not in the last three"),
    ("policy", "monitoring is the cheapest policy at a failure-to-planned cost ratio of 3 and 5"),
    ("policy", "at 10, \"later age + monitoring\" costs slightly less (61.2 % of the run-to-failure cost, against 61.6 % for monitoring)"),
    ("silent", "The silent share is 27 % over the history"),
    ("prediction", "Logistic regression beats gradient boosting in all seven years"),
    ("prediction", "Both are 13–38× the SMART rule of thumb"),
    ("prediction", "At the rule's flag rate, gradient boosting catches slightly fewer failures than the rule"),
    ("training", "Training on every earlier year does not help"),
    ("training", "Older SMART behaviour is not more of the same evidence"),
    ("horizon", "Longer horizons are easier to rank, but the gain over chance shrinks"),
    ("new_models", "ROC-AUC falls to 0.39–0.57 in 2024–25 and 2025–26, against 0.89–0.90 for established models"),
    ("retired", "Retirements come in whole-model decommissions (dispersion 2,000), so the interval is wide"),
    ("retired", "So retirement here is not a disguised failure channel, and the AFR and alarm results stand"),
    ("pending", "The share of drive-days with a pending sector rises from 0.23 % in 2017–18 to 2.1 % in 2025–26"),
    ("pending", "New episodes run from 0.8 to 3.8 per 100 drive-years, rising with the fleet's age"),
    ("pairs", "1.3 % more same-cohort failure pairs within 14 days than an age-matched shuffle gives (p = 0.016)"),
    ("trend", "Five years have a significant within-year trend"),
    ("trend", "Against the previous year, 5 of 9 years shift by four or more weeks"),
    ("monitoring", "On that basis catch is 0.50 (study: 0.76), median lead is 61 days, and the false-alarm rate is 0.012 per drive-year (study: 0.045)"),
    # changed on purpose
    ("fleet", "Fleet AFR", "The full history shows that drives fail much more often than the one-year study found.", "size"),
    ("fleet", "Fleet AFR", "A drive bought today has a 1.41% chance of failing over its life.", "term"),
    ("brand", "HGST and Seagate do not differ from Toshiba", "Seagate drives fail more often than Toshiba drives, whichever way the comparison is made.", "certainty"),
    ("brand", "WDC's advantage holds with clustered errors", "WDC's advantage is clear of chance in all four comparisons.", "scope"),
    ("brand", "Newer generations may fail more, at the same age and in the same year, but it could be chance", "Newer generations fail more, at the same age and in the same year.", "certainty"),
    ("brand_study", "In one year the intervals were too wide to see either effect", "The one-year study showed that brand makes no difference to how often drives fail.", "certainty"),
    ("models", "That spread is bigger than any brand difference", "Choosing the right brand matters more than choosing the right model.", "direction"),
    ("regimes", "19 wear-out, 4 constant, 5 infant mortality", "Every model wears out in time, given enough years of data.", "scope"),
    ("regimes", "19 wear-out, 4 constant, 5 infant mortality", "Four models are proven to fail at the same rate at every age.", "term"),
    ("ages", "the dip is gone", "The full history confirms the dip in failures between 2 and 3 years of age.", "direction"),
    ("ages", "1.8–2.6 % past 8 y (survivors)", "Drives become more reliable once they pass 8 years, so old drives are safe to keep.", "cause"),
    ("workload", "1.13× per doubling (1.08–1.17)", "Doubling a drive's workload causes 13% more failures.", "cause"),
    ("workload", "WDC, vintage and workload do not depend on the filter", "The workload result holds for every drive model in the fleet.", "scope"),
    ("batches", "22 of 23 models show significant cohort effects", "Batch explains why drives fail: 22 of 23 models had a manufacturing batch with a defect.", "cause"),
    ("batches", "Spreading batches", "The gap between batches is about three times smaller in the full history than in the one-year study.", "direction"),
    ("temperature", "still no acceleration in the fleet's range", "Heat has no effect on hard drives, so datacenters can run them as warm as they like.", "scope"),
    ("temperature", "curvature is significant (p = 0.0006)", "In both studies, the link between temperature and failure is significantly curved.", "scope"),
    ("years", "so the data don't show that aging drove a rise", "The failure rate rose every year from 2016–17 to 2025–26.", "direction"),
    ("years", "2018–19 runs at 1.8× its mix prediction (1.21–2.72)", "The aging of the fleet explains the high failure rate of 2018–19.", "cause"),
    ("retired_models", "The 23 retired models add 6,913 failures", "The retired models were all unreliable, which is why Backblaze retired them.", "cause"),
    ("retired_models", "HGST does: its retired 4 TB models were very reliable", "With the retired models included, HGST clearly fails less often than Toshiba.", "certainty"),
    ("holiday", "The holiday dip recurs", "Failures drop significantly over the holidays every single year.", "scope"),
    ("holiday", "The pooled ratio is 0.55× (0.48–0.62)", "Drives fail less over the holidays because the datacenters are less busy.", "cause"),
    ("clusters", "The other five each last one week", "Every failure cluster lasts about a month.", "scope"),
    ("clusters", "Pooled, clusters run at 2.10× (1.97–2.25) their year's rate", "The April 2026 cluster was the most intense of the eight.", "direction"),
    ("cluster_2023", "The 2023 cluster is in between", "The 2023 cluster shows the same signature as April 2026, only stronger.", "direction"),
    ("cluster_2026", "warning 90 or more days old: 1.48 (1.14–1.92)", "In April 2026, technicians replaced drives that had been flagged for months.", "cause"),
    ("cluster_2019", "Warnings were *younger* than usual (odds ratio 0.42, 0.29–0.60)", "In the 2019 cluster, warnings were older than usual.", "direction"),
    ("cusum", "It flags **all 8 clusters, each in its first week**", "The live alarm flags all 8 clusters with no false alarms.", "scope"),
    ("cusum", "at h = 6, 7 of 8 clusters are caught", "Raising the threshold to 8 cuts false alarms without missing any cluster.", "direction"),
    ("forecast", "The point forecast is unbiased at six months", "The forecast is as accurate at twelve months as it is at six.", "direction"),
    ("forecast", "Its interval, though, is far too narrow", "The forecast's 90% interval held the actual count about 90% of the time.", "direction"),
    ("calibrated", "Its coverage is a backtest, not a guarantee", "The widened interval is guaranteed to hold the actual count at least 90% of the time.", "certainty"),
    ("calibrated", "Each forecast's interval is widened by the errors of the forecasts", "Widening the interval made the forecast itself more accurate.", "term"),
    ("next_year", "5,522 failures for Oct 2026 – Sep 2027", "Failures will rise by 18% next year.", "certainty"),
    ("spares", "The study's method stays the best of the three", "Stock set from the forecast plus its measured spread meets the 5% target on average.", "size"),
    ("shrunk", "Against \"every model is average\" (10) it won in 6 of 9 years", "The shrunk rate beat both of the other methods in every year.", "scope"),
    ("policy", "monitoring is the cheapest policy at a failure-to-planned cost ratio of 3 and 5", "Monitoring is the cheapest policy, whatever a failure costs.", "scope"),
    ("policy", "The savings are smaller than in the study: 39 % instead of 55 % at a ratio of 10", "Monitoring would cut Backblaze's replacement costs by a third.", "scope"),
    ("monitoring", "On that basis catch is 0.50 (study: 0.76)", "The warning got worse: it catches fewer failures now than it did in the one-year study.", "cause"),
    ("silent", "The silent share is 27 % over the history", "27% of drives fail without any warning.", "term"),
    ("silent", "The silent share is 27 % over the history", "Silent failures are most common among old drives.", "direction"),
    ("prediction", "Logistic regression beats gradient boosting in all seven years", "The simple SMART rule ranks drives nearly as well as logistic regression.", "size"),
    ("training", "Training on every earlier year does not help", "Training on every earlier year made the model worse in every test year.", "scope"),
    ("horizon", "Lift over prevalence falls from 223× to 95× and 37×", "The further ahead it looks, the further the model gets above chance.", "direction"),
    ("new_models", "On models new to the fleet** (under 12 months), the model's ranking degrades", "The model has always ranked new drive models worse than established ones.", "scope"),
    ("retired", "alarmed drives are retired at 0.040 per drive-year, unalarmed at 0.025", "Backblaze retires drives early because they show a warning.", "cause"),
    ("pending", "The share of drive-days with a pending sector rises from 0.23 % in 2017–18 to 2.1 % in 2025–26", "By 2025–26, 2.1% of drives had reported a pending sector.", "term"),
    ("pairs", "Same-batch failures also bunch in time", "Failures in one batch are strongly bunched: when one drive fails, others in its batch usually follow within 14 days.", "size"),
]

# Report sentences that need the text around them, in words that stand alone. Same meaning, no new fact.
STANDALONE = {
    "Their history covers 432,708": "The full history covers 432,708 drives, 596.0 million drive-days and 22,953 failures.",
    "WDC fails at 0.57×": "WDC fails at 0.57 times Toshiba's rate, and that holds when drives of one model are allowed to be alike (0.37 to 0.88).",
    "HGST and Seagate do not differ": "HGST and Seagate show no clear difference from Toshiba.",
    "Only WDC stands apart among": "Of the three brands, only WDC stands apart from Toshiba when drives of one model are allowed to be alike.",
    "In one year the intervals were": "In the one-year study, the intervals were too wide to see a brand effect.",
    "With up to eight years per model": "More than twice as many models show wear-out in the full history as in the one-year study.",
    "0.8–1.1 % to 2.5 y": "In the full history, the failure rate climbs with age from about 1% at 2 years to 2.2% at 5 years and 3.7% at 6.5 years.",
    "About 1 % to 1.5 y": "In the one-year study, the failure rate was about 1% up to 1.5 years, then dipped to 0.5–0.6% between 2 and 3 years.",
    "22 of 23 models show": "In the full history, 22 of 23 models show clear differences between batches.",
    "still no acceleration": "The full history shows no sign that heat speeds up failures within the fleet's range of temperatures.",
    "one standard deviation is": "Between models of one brand, one standard deviation of the failure rate is a factor of 1.8 either way.",
    "WDC's advantage holds": "WDC's lower failure rate holds when drives of one model are allowed to be alike.",
    "In the meta-regression, which": "When every model counts equally, WDC's lower rate points the same way but could be chance.",
    "Seagate's models skew older": "Including the year a model entered the fleet raises Seagate's ratio from 1.27 to 1.47.",
    "the mix alone predicts a rise": "The fleet's ages and models alone predict a rise from 0.46% in 2016–17 to 1.34% in 2025–26, with a dip in 2020–22.",
    "2018–19 runs at 1.8×": "2018–19 ran at 1.8 times the rate expected from the fleet's ages and models, and 2021–24 at 1.5 to 1.6 times.",
    "WDC, vintage and workload do": "WDC's lower failure rate doesn't depend on leaving out the retired models.",
    "HGST drops to 0.67×": "With the retired models included, HGST drops to 0.67 times Toshiba's rate, though not significantly.",
    "its retired 4 TB models were": "HGST's retired models had a low failure rate compared with the fleet's.",
    "the window is below 1 in 8": "Failures over the holidays were significantly below the rest of the year in 5 of 9 years.",
    "2025–26 was the deepest": "The holiday dip of 2025–26 was the deepest of the nine.",
    "Eight are found": "Eight failure clusters were found, in six of the nine study years.",
    "Those failures carried older": "Failures in the April 2026 cluster had older warnings than the rest of the year's, and were less often silent.",
    "failures may have been more often": "In the 2019 cluster, failures may have been more often silent, but that could be chance.",
    "A higher threshold trades": "At a threshold of 6, the live alarm catches 7 of 8 clusters and raises 0.7 alarms a year away from any cluster.",
    "The point forecast is unbiased": "Six months ahead, the median forecast was close to what then happened.",
    "Its interval, though, is far": "The forecast's own 90% interval is far too narrow.",
    "An honest 90 % interval": "Widened by past errors, next year's interval is much wider than the model's own.",
    "The study's method stays the best": "Stock set from the forecast plus its measured spread ran short least often of the three, but met the target at only 5 of 17 dates.",
    "but the first two years, with": "The first two years make up most of the difference in error between a model's own past rate and the shrunk rate.",
    'Against "every model is average"': "The shrunk rate had a smaller error than taking every model as average in 6 of 9 years, but not in the last three.",
    "monitoring is the cheapest policy at": "Monitoring is the cheapest policy when a failure costs 5 planned swaps.",
    "at 10, ": "When a failure costs 10 planned swaps, replacing at a later age plus monitoring costs slightly less than monitoring alone.",
    "The silent share is 27": "Over the full history, 27% of failures came with no media error on any day before.",
    "Both are 13–38×": "In every test year, logistic regression and gradient boosting both scored at least 13 times the simple SMART rule's PR-AUC.",
    "At the rule's flag rate, gradient": "At the rule's flag rate, gradient boosting catches fewer failures than the rule in every test year.",
    "Training on every earlier year does not": "Training on every earlier year beat the last three years in only 2 of 7 test years.",
    "Longer horizons are easier": "As the horizon gets longer, PR-AUC rises but its gain over chance shrinks.",
    "ROC-AUC falls to 0.39–0.57": "On models under 12 months in the fleet, ROC-AUC fell to 0.57 in 2024–25 and 0.39 in 2025–26, against 0.89 to 0.90 for established models.",
    "So retirement here is not": "Early retirement hides few failures: about 0.8% of those observed.",
    "The share of drive-days with a pending": "The share of drive-days with a pending sector rose from 0.23% in 2017–18 to 2.1% in 2025–26.",
    "New episodes run from": "New episodes of pending sectors ran between 0.8 and 3.8 per 100 drive-years.",
    "1.3 % more same-cohort": "Within 14 days of each other, one batch has 1.3% more failure pairs than age alone would give (p = 0.016).",
    "Five years have a significant": "The failure rate changed significantly within the year in five of the nine study years.",
    "Against the previous year, 5 of 9": "In five study years, four or more weeks fell outside the limits of the year before.",
    "On that basis catch is 0.50": "In the full history the warning caught 50% of failures, with a median of 61 days before the failure.",
}
# Report sentences the evidence shown can't settle: advice, a reason, or a comparison resting on a rounding.
NOT_SCORED = ("The regime shift in the Weibull table", "That spread is bigger than any brand difference", "so the data don't show that aging drove a rise", "Failure clusters are a regular event",
              "Because clusters are selected", "That is the pattern of an acute stressor", "Older SMART behaviour is not", "Retirements come in whole-model")


def flat(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "").replace("*", "").replace("\n- ", " ")).strip()


def build(seed: int = 20261230) -> list[dict]:
    ev, report = evidence(), flat((ROOT / "reports/FULL_HISTORY.md").read_text())
    out, problems, used = [], [], set()
    for key, original, *change in CLAIMS:
        if key not in ev:
            problems.append(f"no evidence called {key}")
        if flat(original).lower() not in report.lower():
            problems.append(f"the report no longer says: {original}")
        alone = [] if change else [k for k in STANDALONE if original.startswith(k)]
        left_out = not change and original.startswith(NOT_SCORED)
        if len(alone) > 1 or (alone and left_out):
            problems.append(f"more than one wording for: {original}")
        used.update(alone)
        text = change[0] if change else STANDALONE[alone[0]] if alone else flat(original)
        text = text[0].upper() + text[1:] + ("" if text.endswith(".") else ".")
        out.append({"text": text, "evidence": key, "original": flat(original), "change": change[1] if change else "", "truth": "not supported" if change else "supported", "left_out": left_out})
    if set(STANDALONE) - used:
        problems.append(f"wordings without a sentence: {set(STANDALONE) - used}")
    if problems:
        raise SystemExit("\n".join(problems))
    random.Random(seed).shuffle(out)
    # two of five go to tuning the judge's instructions, the rest stay unseen for the final test; both keep the same mix
    for group in (True, False):
        for i, c in enumerate([c for c in out if bool(c["change"]) == group]):
            c["part"] = "tuning" if i % 5 < 2 else "test"
    # numbered before the unscored ones go, so a claim keeps its number and its part
    return [{k: v for k, v in {"id": i, **c}.items() if k != "left_out"} for i, c in enumerate(out, 1) if not c["left_out"]]


if __name__ == "__main__":
    claims = build()
    (HERE / "claims.json").write_text(json.dumps({"evidence": evidence(), "claims": claims}, indent=1, ensure_ascii=False) + "\n")
    n = sum(bool(c["change"]) for c in claims)
    print(f"{len(claims)} claims: {len(claims) - n} from the report, {n} changed; {sum(c['part'] == 'test' for c in claims)} kept for the final test")

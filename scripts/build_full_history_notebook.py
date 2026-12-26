"""Generate notebooks/full_history.ipynb, the full-history companion to reports/FULL_HISTORY.md, then execute it:

    python scripts/build_full_history_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/full_history.ipynb

The heavy steps run in scripts/run_all.py. The notebook re-derives the calendar-time results live from
data/processed (AFR by study year, the per-year charts, the holiday window, the detected clusters) and reads
the backtests and condition-monitoring results from reports/.
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Full history: Backblaze Drive Stats 2015 – Sep 2026, for the models reporting in Q3 2026

The one-year study (tag `study-2025-26`) covers Oct 2025 – Sep 2026. This notebook covers the same analysis over the whole
history of the 80 models in the Q3 2026 file (49 data-drive models). Years run Oct–Sep and the test years are
2017–18 to 2025–26. `reports/FULL_HISTORY.md` is the written summary; `docs/full-history-plan.md` the design."""),
code("""import json, subprocess
import numpy as np, pandas as pd
from IPython.display import Image, display
from bbrel import spc, timeline
pd.set_option("display.precision", 3); pd.set_option("display.width", 160)

M = json.load(open("../reports/metrics.json"))
S = json.loads(subprocess.run(["git", "show", "study-2025-26:reports/metrics.json"], capture_output=True, text=True).stdout)
T = lambda name: pd.read_csv(f"../reports/tables/{name}.csv")
fig = lambda name: display(Image(f"../reports/figures/{name}.png", width=950))
daily = pd.read_parquet("../data/processed/daily_counts.parquet")
YEARS = [o.year for o in timeline.origins(daily.date.max())]
{"years": [timeline.label(y) for y in YEARS], "fleet": M["fleet"], "one_year_study_fleet": S["fleet"]}"""),
md("""## 1. Failure rate by study year

Computed live from the daily counts. The early years are small: they count toward life models but are never
test years."""),
code("""d = daily.assign(study_year=timeline.study_year(daily.date).to_numpy())
g = d.groupby("study_year").agg(drive_days=("drives", "sum"), failures=("failures", "sum")).reset_index()
g["label"] = g.study_year.map(timeline.label)
g["afr_pct"] = 100 * g.failures / (g.drive_days / 365)
assert np.allclose(g.afr_pct, T("afr_by_study_year").afr_pct)   # same as run_all's table
g"""),
md("""## 2. Age-adjusted comparisons: manufacturer, with a study-year term

Exposure is split by study year and age band (Lexis), so a drive's years count where they happened. The
sensitivity model adds datacenter, which is reported only from 2023-07-01."""),
code("""irr = T("glm_incidence_rate_ratios")
display(irr[irr.term.str.contains("manufacturer")][["term", "irr", "irr_lo", "irr_hi", "p_value"]])
display(pd.DataFrame({"full history": {k: v["irr"] for k, v in M["glm_manufacturer_irr"].items()},
                      "from 2023-07, + datacenter": {k: v["irr"] for k, v in M["glm_datacenter"]["manufacturer_irr"].items()},
                      "one-year study": {k: v["irr"] for k, v in S["glm_manufacturer_irr"].items()}}))
fig("08_glm_rate_ratios")"""),
md("""## 3. Hazard by age and Weibull regimes

Up to eight years of age per model instead of one year of each drive's life."""),
code("""fig("02_bathtub_hazard_by_age")
pd.DataFrame({"full history": M["weibull_regimes"], "one-year study": S["weibull_regimes"]}).fillna(0).astype(int)"""),
md("""## 4. Control charts within each study year

Each year's chart uses its own centre and Laney σz, so 2025–26 is exactly the one-year study's chart. The Phase II
columns check each year against the previous year's limits."""),
code("""wk = spc.yearly_charts(daily, YEARS, weekly=True)
summary = wk.groupby("study_year").agg(weeks=("date", "size"), centre=("center", "first"), sigma_z=("sigma_z", "first"),
                                       above=("rule1_laney", "sum"), shifted_up=("high_p2", "sum"),
                                       shifted_down=("low_p2", "sum"))
summary.index = summary.index.map(timeline.label)
summary"""),
code("""fig("09_u_chart_daily_failures")
T("spc_by_year")[["label", "center_per_10k", "sigma_z", "rule1_laney_days", "p2_high_weeks", "p2_low_weeks",
                  "trend_pct_per_30d", "trend_p", "weekday_p"]]"""),
md("""## 5. Special causes: the holiday window in every year, and detected clusters

Clusters are runs of weeks above the year's own weekly Laney limit (one quiet week allowed). Both are tested
against the rest of their own year."""),
code("""clusters = spc.detect_clusters(wk)
cl = spc.windows_in_year(daily, clusters)
display(cl[["study_year", "start", "end", "weeks", "failures", "rate_ratio", "rr_lo", "rr_hi"]])
hol, pooled = spc.recurring_window(daily, YEARS)
display(hol[["study_year", "start", "failures", "rate_ratio", "rr_lo", "rr_hi"]])
{"holiday pooled": {k: round(pooled[k], 3) for k in ("rate_ratio", "rr_lo", "rr_hi", "heterogeneity_p")},
 "clusters pooled": {k: round(v, 3) for k, v in spc.pooled_windows(daily, YEARS, clusters).items()
                     if k in ("rate_ratio", "rr_lo", "rr_hi")}}"""),
code("""fig("12_special_causes")
fig("16_april_cluster_tests")
T("cluster_fingerprint")[["cluster", "measure", "share_window", "share_other", "odds_ratio", "or_lo", "or_hi", "p_value"]]"""),
md("""## 6. Backtests at every origin

Failure forecasts frozen before every Apr 1 and Oct 1 from 2018 and scored on the fleet in service at the
freeze; spares stocked at each 6-month origin; shrunk model ratios fit on the years before each study year."""),
code("""display(T("forecast_rolling_backtest")[["origin", "horizon_months", "expected", "pi_disp_lo", "pi_disp_hi", "actual",
                                         "actual_over_expected", "inside_pi_disp"]])
M["forecast"]["rolling"]["summary"]"""),
code("""s = T("spares_rolling_summary")
display(s[s.lead_weeks == 4])
display(T("shrinkage_year_ahead"))
fig("39_rolling_backtests")"""),
md("""## 7. Condition monitoring and prediction, year by year

Alarm limits set from the years before each test year; catches and false alarms linked within a one-year
follow-up; the 7-day predictor trained on the three years before each test year."""),
code("""display(T("smart_alarm_scores_by_year"))
cm = M["cm_efficacy"]
{"catch": cm["catch"], "silent_share": cm["silent_share"], "policy_sim_monitoring": M["policy_sim"]["monitoring"],
 "one_year_study_policy_sim_monitoring": S["policy_sim"]["monitoring"]}"""),
code("""display(T("prediction_by_year")[["label", "test_pos", "prevalence", "gbm_pr_auc", "logistic_pr_auc", "rule_pr_auc",
                                  "gbm_recall_at_rule_budget", "rule_recall", "drive_share_caught_at_0.5pct"]])
fig("40_prediction_by_year")"""),
md("""## 8. Workload, batches, temperature

The workload landmark is stacked over the nine yearly origins; batch heterogeneity uses install cohorts;
the Arrhenius fit uses drives with a datacenter (in service from 2023-07)."""),
code("""{"workload_rr_per_doubling": M["warranty"]["workload"]["trend"],
 "one_year_study": S["warranty"]["workload"]["trend"],
 "batch_tau2": {"full history": M["batches"]["install cohort"]["tau2_pooled"],
                "one-year study": S["batches"]["install cohort"]["tau2_pooled"]},
 "activation_energy_ev": {k: M["temperature_arrhenius"][k] for k in ("ea_ev", "ea_lo", "ea_hi", "drives")}}"""),
md("""## 9. Brand at the level of drive models; age, year and model mix

Drives of one model share a design, so a brand comparison has about as many independent units as models. The
GLM's ratios are shown with errors clustered by model, then a random-effects meta-regression of the per-model
rates, with and without the model's vintage."""),
code("""display(T("brand_clustered_by_model"))
display(T("brand_meta_regression"))
display(T("afr_year_decomposition")[["label", "drive_years", "failures", "afr_pct", "afr_from_age_and_model_mix_pct",
                                     "year_effect", "year_effect_lo", "year_effect_hi"]])
fig("41_model_level_and_years")"""),
md("""## 10. Calibrated forecast intervals and real-time cluster detection"""),
code("""display(T("forecast_rolling_calibrated")[["origin", "horizon_months", "expected", "pi_disp_lo", "pi_disp_hi",
                                          "pi_cal_lo", "pi_cal_hi", "actual", "n_prior"]])
{"coverage": M["forecast"]["calibrated"]["summary"], "next_year": M["forecast"]["calibrated"]["next_year"]}"""),
code("""fig("42_calibrated_forecast")
display(T("cusum_clusters"))
{k: M["prospective"][k] for k in ("rr", "h", "caught", "caught_before_end", "median_delay_days",
                                  "false_alarm_episodes", "false_alarms_per_year")}"""),
code("""fig("43_prospective_cusum")"""),
md("""## 11. Retirement, drift, survivorship, pending sectors by year"""),
code("""R = M["retirement"]
display(T("retirement_hidden_failures"))
{"retirement_rate_ratio_alarmed": R["retirements"], "hidden": R["hidden"]}"""),
code("""display(T("prediction_drift"))
M["prediction"]["drift"]"""),
code("""import pathlib
if pathlib.Path("../reports/survivorship.json").exists():
    display(T("survivorship_brand_clustered"))
    display(T("survivorship_retired_models").head(12))
display(T("lse_by_year"))"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path("notebooks/full_history.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")

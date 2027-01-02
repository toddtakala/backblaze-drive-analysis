"""Generate notebooks/reliability_analysis.ipynb (narrative + live code), then execute it with
`jupyter nbconvert --to notebook --execute --inplace notebooks/reliability_analysis.ipynb`.

Heavy steps (ingest, feature build, model training) run in scripts/run_all.py; the notebook
re-derives the core reliability results live from data/processed and shows the saved figures.
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Hard-drive reliability engineering on 125 million drive-days
**Backblaze Drive Stats, Oct 2025 – Sep 2026 (four quarters, 365 days) · 378,409 data HDDs · 4,670 failures**

This notebook treats the Backblaze fleet the way a reliability engineer would treat a field-return
dataset: quantify failure rates with honest uncertainty, model life distributions correctly for
*censored and truncated* data, translate them into maintenance decisions, monitor the process with
SPC and investigate its special causes, and finally test whether SMART telemetry can warn of failures
before they happen.

| Section | CRE Body of Knowledge area |
|---|---|
| 1. Data quality & scope | Data collection and use |
| 2. AFR with exact confidence bounds, MTBF demonstration | Reliability metrics, demonstration testing |
| 3. Age-adjusted comparisons (quasi-Poisson GLM) | Statistical inference, hypothesis testing |
| 4. Hazard by age, IDEMA R2-98 periods, Kaplan–Meier | Life distributions, bathtub curve, non-parametric estimation |
| 5. Weibull MLE for left-truncated, right-censored data; B10 life; two failure modes (GLFP) | Parametric life data analysis, censoring, competing failure modes |
| 6. Optimal replacement interval | Maintainability, preventive maintenance optimization |
| 7. Laney u′-chart, special-cause investigation | Statistical process control, root cause analysis |
| 8. 7-day failure prediction from SMART | Predictive maintenance / condition monitoring |
| 9. Forecasting next year's failures, with a backtest | Field-data prediction, spares and maintenance planning |
| 10. SMART alarm limits, a recommended monitoring policy, and the P-F interval | Condition monitoring, RCM task selection |
| 11. Temperature acceleration (Arrhenius, U-shape check) | Physics of failure, accelerated-life models |
| 12. Batch effects | Root cause analysis, supplier quality |
| 13. Redundancy and data-loss risk | System reliability, redundancy, Markov models |
| 14. Datasheet rating vs field | Reliability specification and demonstration |
| 15. The pipeline as an ISO 13374 condition-monitoring chain | Condition-based maintenance |
| 16. Warranty: who pays, claims per drive, workload | Warranty analysis, reliability economics |
| 17. Scheduled replacement and condition monitoring, simulated together | Maintenance policy evaluation, Monte Carlo |

Reproduce: `python -m bbrel.ingest && python -m bbrel.prep && python scripts/run_all.py`."""),
code("""import json, numpy as np, pandas as pd
from IPython.display import Image, display
from bbrel import afr
from bbrel.weibull import fit_weibull_ltrc, retruncate
pd.set_option("display.precision", 3); pd.set_option("display.width", 160)

drives = pd.read_parquet("../data/processed/drives.parquet")
drives["event"] = drives.event.astype(bool)
M = json.load(open("../reports/metrics.json"))
fig = lambda name: display(Image(f"../reports/figures/{name}.png", width=900))
drives.head(3)"""),
md("""## 1. Data quality & scope

Raw data: four quarters of daily CSVs (365 files, 46 GB, 197 columns). `bbrel.ingest` reads every `data/data_Q*`
folder in one DuckDB pass and projects 16 columns with explicit types into one 1.5 GB Parquet file. `bbrel.prep` collapses it to **one row per drive** in left-truncated /
right-censored form: age at first appearance (`entry_age_d`), age at failure or last observation (`exit_age_d`),
and a failure flag.

Decisions that matter, each found by inspecting the data rather than assumed:

* **Scope = data HDDs ≥ 4 TB**, as in Backblaze's own reports. Boot drives had no failures and would only dilute rates.
* **Drive age = SMART 9 (power-on hours)**, validated: median POH growth / calendar time = 1.00 for every large model.
* **Counter resets.** 14,940 drives had their power-on-hour counter drop during the year (11,971 ST8000NM0055,
  2,061 ST8000DM002, 870 ST10000NM0086). Used naively they would look like brand-new drives failing, inventing
  infant mortality. Models with > 1 % reset drives are excluded from age-based methods (but kept in AFR); a longer
  window catches more resets, so five models are excluded here, against two in a single quarter.
* **Retirements are censoring, not failures.** 7,674 drives left the data before the end of the year without a
  failure flag, mostly in migration batches (1,968 ST8000DM002 in one January week, 764 HUH728080ALE600 in March).
  They contribute exposure up to their last day and are right-censored there.
* **Naming variants.** `WDC WUH721816ALE6L4` and `WUH721816ALE6L4` are the same model; vendor prefixes are stripped."""),
code("""f = M["fleet"]
print(f"{f['drives']:,} drives, {f['drive_days']:,} drive-days, {f['failures']:,} failures, {f['models']} models, {f['dates'][0]} to {f['dates'][1]}")
print(f"age-based analyses use {f['age_ok_drives']:,} drives / {f['age_ok_failures']:,} failures with trustworthy ages")"""),
md("""## 2. Annualized failure rate with exact confidence bounds

AFR = failures / drive-years × 100. A point estimate alone is misleading for small models, so every AFR
carries an **exact (Garwood) chi-square Poisson interval**, and a **90 % one-sided demonstrated MTBF**, the
number a reliability demonstration test reports: *"with 90 % confidence, MTBF ≥ X hours"*."""),
code("""by_mfr = afr.afr_table(drives, "manufacturer")
by_mfr[["manufacturer","drives","failures","median_age_y","afr_pct","afr_lo","afr_hi","mtbf_lcb90_h","afr_ucb90_pct"]]"""),
code("""fig("01_afr_by_model")"""),
md("""**Reading it.** Fleet AFR is **1.36 % (95 % CI 1.32–1.40 %)**. Raw manufacturer AFRs differ by 4.6× (WDC 0.71 %
vs HGST 3.28 %), and every pairwise difference is significant after Bonferroni correction (exact conditional
rate-ratio test). But raw comparisons are confounded: the median HGST drive is 6.1 years old, the median WDC
drive 2.4. Section 3 adjusts for that.

Model-level standouts: **WUH722222ALE6L4 (22 TB)** demonstrates AFR < 0.40 % at 90 % confidence across 50,573 drives;
**ST24000NM002H (24 TB)** runs at 3.8 % at a median age of only 1.3 years."""),
md("""## 3. Is it the manufacturer, or just age? (quasi-Poisson GLM)

`failures ~ manufacturer + capacity band + age band + datacenter + offset(log drive-years)`. Standard errors are
scaled by the Pearson χ²/df (quasi-Poisson)."""),
code("""irr = pd.read_csv("../reports/tables/glm_incidence_rate_ratios.csv")
print(M["glm"]); irr[irr.term.str.contains("manufacturer")]"""),
code("""fig("08_glm_rate_ratios")"""),
md("""**After adjustment, no manufacturer differs significantly from Toshiba**: Seagate 1.36× (95 % CI 0.74–2.49),
HGST 1.65× (0.68–4.01), WDC 0.84× (0.45–1.58). The raw 4.6× gap is mostly age and model mix.

The Pearson dispersion of 38 is the real message: within one manufacturer × capacity × age × datacenter cell,
individual models differ far more than manufacturers do. Seagate alone ranges from 0.19 % (ST12000NM000J) to
5.3 % (ST10000NM0086). For purchasing, **the model is the unit of decision, not the brand.**

A single quarter (Q3 2026) had suggested Seagate at 2.0× Toshiba (CI 1.2–3.4). With four times the data that
effect is no longer distinguishable from 1: a reminder that one significant quarter is not a finding."""),
md("""## 4. The bathtub curve, measured

Age-specific AFR splits each drive's observed exposure exactly across half-year age bands (a drive observed from
age 3.9 to 4.15 y contributes to two bands). This is an empirical hazard function."""),
code("""fig("02_bathtub_hazard_by_age")"""),
md("""The fleet curve has the textbook shape: an early-life plateau near **1.0 % for the first 1.5 years**, a
**useful-life floor of about 0.5 % at 2–3 years**, a slow rise through year 6, and a wear-out wall past 6.5 years at
**about 4.5 %**. The manufacturer panel shows the early hump is mostly Seagate, specifically the young
ST24000NM002H fleet.

### The drive industry's own reporting periods (IDEMA R2-98)

IDEMA R2-98, *Specification of Hard Disk Drive Reliability*, replaced the single MTBF figure with failure rates for
four periods: 0–3 months, 3–6 months, 6–12 months, and 1–5 years. The reason is the shape above: one MTBF averages
infant mortality, useful life and wear-out into a number that describes none of them. The table below uses the same
exact-exposure split, for the fleet, each manufacturer, and the five models with at least 1,000 drive-years in their
first year. Drives older than 5 years are past the standard's range and are shown separately."""),
code("""idema = pd.read_csv("../reports/tables/afr_idema_periods.csv")
idema.pivot_table(index=["group", "name"], columns="period", values="afr_pct", sort=False).round(2)"""),
md("""* **Fleet: modest infant mortality.** AFR is **1.25 % in the first 3 months** against 0.98 % for months 3–12
  (rate ratio 1.28, exact test p = 0.019), then 0.92 % for years 1–5 and **2.09 % past 5 years**.
* **Toshiba and WDC show it clearly** (0–3 months vs 3–12 months: 1.79×, p = 0.001; 1.71×, p = 0.012). Seagate does
  not: its rate is about 2.7 % in both periods.
* **ST24000NM002H runs the wrong way**: 1.1 % at 0–3 months, 1.6 % at 3–6, 3.4 % at 6–12 and 5.3 % after a year.
  That is early wear-out, not infant mortality, and a single MTBF would hide it.
* Drives that fail before they enter the data, such as in burn-in, are not seen, so the 0–3 month rates are, if
  anything, understated.

Kaplan–Meier needs care here: a drive that enters the data at age 5 was only observable because it survived to 5.
The product-limit estimator below uses the **left-truncated risk set** (entry < t ≤ exit) and starts where enough
drives are at risk; lifelines' estimator collapses to S = 0 on this data because of tiny early risk sets."""),
code("""fig("03_kaplan_meier_by_manufacturer")"""),
md("""## 5. Weibull life-data analysis for left-truncated, right-censored data

For each model the log-likelihood is

$$\\ell = \\sum_i \\delta_i \\log f(x_i) + (1-\\delta_i)\\log S(x_i) - \\log S(e_i)$$

where the last term corrects for left truncation. Ignoring it biases the fit toward long lives; ignoring
censoring biases it toward short lives. `tests/test_weibull.py` shows the estimator recovers known parameters from
simulated snapshot data, matches the `reliability` package to 0.1 % on censored data, and that ignoring truncation
is measurably biased.

Safeguards, each visible in the results table:
* **Profile-likelihood intervals for β.** The bathtub regime is decided by a likelihood-ratio test of β = 1, and β's
  interval is the profile-likelihood interval that inverts the same test, so the two always agree. A Fisher-matrix
  (Wald) interval assumes a quadratic likelihood; with a narrow age window it can be badly wrong. ST14000NM0138 is the
  example: all 1,263 drives entered between ages 4.8 and 4.9, so β = 4.4 is barely better supported than β = 1
  (LR p = 0.13). A Wald interval wrongly excluded 1 and labelled it wear-out; the profile interval [0.14, 9.0] does not.
  η and B-lives keep Fisher-matrix bounds via the delta method.
* **Risk-set re-truncation.** A lone young replacement drive among 6-year-old peers sits in a risk set of about 1.
  If it fails, the MLE reads that as an enormous early hazard and β collapses toward 0. Each fit is conditioned on
  survival to a₀, the youngest age where ≥ max(100, 1 % of drives) are at risk: exact conditional likelihood.
* **Identifiability.** A model that spans too narrow an age window to estimate a shape is flagged, not reported with
  false precision (one model here)."""),
code("""g = drives[drives.age_ok & (drives.model == "ST24000NM002H")]
e, x, d, a0, dropped = retruncate(g.entry_age_d/365.25, g.exit_age_d/365.25, g.event)
fit = fit_weibull_ltrc(e, x, d)
b10 = fit.b_life(0.10)
print(f"ST24000NM002H: beta = {fit.beta:.2f} [{fit.beta_lo:.2f}, {fit.beta_hi:.2f}], eta = {fit.eta:.1f} y, "
      f"B10 = {b10[0]:.2f} y [{b10[1]:.2f}, {b10[2]:.2f}], LR p(beta=1) = {fit.lr_p_exponential:.1e}")"""),
code("""wb = pd.read_csv("../reports/tables/weibull_by_model.csv")
wb[["model","n","failures","afr_pct","beta","beta_lo","beta_hi","lr_p_exponential","regime","b10","b10_lo","b10_hi","age_max_y"]]"""),
code("""fig("04_weibull_shape_by_model"); fig("06_weibull_probability_plots"); fig("05_b10_life_by_model")"""),
md("""**Findings.** Of 20 models with ≥ 20 failures, **eight show statistically significant wear-out** (LR test of β = 1),
three show **infant mortality**, eight are consistent with a constant hazard, and one is not identifiable.

* **MG07ACA14TA** (Toshiba 14 TB), β = 6.6 [5.9, 7.3]: a sharp wear-out wall; B10 = 8.1 y [7.9, 8.2].
* **ST24000NM002H** (Seagate 24 TB), β = 1.9 [1.6, 2.1]: **B10 of only 2.3 y** [2.1, 2.4] in a fleet whose oldest
  drive is 1.8 y old.
* Seagate's 12–14 TB generation (ST12000NM0008, ST12000NM001G, ST14000NM001G), Toshiba MG08ACA16TA, WDC
  WUH721816ALE6L4 and HGST HUH721212ALN604 have β between 1.7 and 2.9.
* **ST16000NM001G, MG11ACA24TE and WUH722222ALE6L4** have β < 1: survivors get *more* reliable with age, the
  signature of early-life defects being weeded out. For two of them a single Weibull turns out to be the wrong
  model (next subsection).

**Sensitivity to the April 2026 failure cluster (Section 7).** If those removals were proactive rather than
failures, they would inflate wear-out in old models. Re-fitting with April-window removals treated as censored,
**seven of the eight wear-out models stay significant**; only ST14000NM001G (β 2.9 → 2.6) loses significance."""),
code("""wb[["model","regime","beta","campaign_failures","beta_ex_campaign","beta_ex_campaign_lo","beta_ex_campaign_hi","regime_ex_campaign"]]"""),
md("""### Two failure modes in one model (GLFP)

A β below 1 can mean the whole population improves with age, or it can mean a small defective subpopulation fails
early while everyone else wears out normally. One Weibull cannot tell these apart. Meeker, Escobar and Pascual
(§23.1) analyze a Backblaze drive model with the **generalized limited failure population** model: a proportion p
of drives is defective and can fail early (Weibull F₁), every drive can wear out (Weibull F₂), and a drive fails at
the first of the two, G(t) = 1 − [1 − p F₁(t)][1 − F₂(t)]. The likelihood is their eq. 23.1, with left truncation
and right censoring. The book estimates it by Bayes with weak priors; here it is maximum likelihood with
multiple starts and Wald intervals.

The infant mode is only identifiable if the drives are observed young, so the model is fitted only to models with
at least 500 drive-years under 1 year of age and 50 failures. Four qualify."""),
code("""fig("18_glfp_two_failure_modes")
pd.read_csv("../reports/tables/glfp_by_model.csv")[["model", "verdict", "p_defective", "p_lo", "p_hi",
    "infant_median_d", "beta2", "beta2_lo", "beta2_hi", "wearout_b20_y", "wearout_extrapolated", "weibull_beta", "delta_aic"]]"""),
md("""* **ST16000NM001G is not an infant-mortality model.** One Weibull gives β = 0.46 and a B10 of 43 years. The GLFP
  fit, better by 81 AIC points, finds **3.7 % defective drives (95 % CI 2.7–5.1 %)** failing with a median of
  130 days, plus a genuine **wear-out mode with β = 4.4 (3.1–6.3)**. Its wear-out B20 of about 10 years lies beyond
  the oldest drive (7.0 years), so that part is an extrapolation, but the shape is clear in the plot's upturn.
* **WUH722222ALE6L4** has about **1 % defective** (0.4–2.6 %) and a wear-out mode (β = 7.2, wide interval) that is
  projected beyond its observed ages: worth refitting as the fleet ages.
* **MG10ACA20TE** prefers two modes (ΔAIC 25) but its infant-mode median sits on the 2-year bound, so it is
  reported as not identifiable.
* **ST24000NM002H** gains nothing from a second mode (ΔAIC −6): its early rise is one wear-out process, consistent
  with the IDEMA periods in Section 4.

The practical point: a single-Weibull β < 1 put ST16000NM001G in the "run to failure" group in Section 6. The
two-mode fit says its non-defective drives do wear out; the replacement analysis should be revisited for it as the
fleet ages."""),
md("""## 6. Recommended replacement interval

Under wear-out, replacing a drive before it fails can be cheaper than waiting. With planned replacement cost
Cp and unplanned failure cost Cf, the long-run cost rate of replacing at age T is

$$C(T) = \\frac{C_p R(T) + C_f\\,[1-R(T)]}{\\int_0^T R(t)\\,dt}$$

A finite optimum exists only when β > 1, so the policy is computed **only for the wear-out models**; everything else
is "run to failure, monitor AFR". The base case assumes Cf/Cp = 10 (an unplanned failure costs rebuild I/O, an
unscheduled technician visit and a window of reduced redundancy), with a sensitivity sweep."""),
code("""fig("07_age_replacement_cost_curve")
pol = pd.read_csv("../reports/tables/replacement_policy.csv")
pol[pol.regime.str.startswith("wear")][["model","beta","b10_y","t_star_cr3_y","t_star_cr10_y","t_star_cr20_y",
    "savings_cr10_pct","fleet_age_p90_y","age_max_observed_y","recommendation"]]"""),
md("""Recommendations split by whether the optimum lies inside the ages actually observed:

| Model | Replace at (Cf/Cp = 10) | Oldest 10 % of fleet | Oldest observed | Action |
|---|---|---|---|---|
| MG07ACA14TA | **6.3 y** | 6.7 y | 8.0 y | Oldest cohort is overdue: replace now |
| ST12000NM0008 | **6.3 y** | 6.9 y | 7.0 y | Overdue: replace now |
| HUH721212ALN604 | **6.3 y** | 7.9 y | 8.2 y | Overdue: replace now |
| ST24000NM002H | **2.6 y** | 1.8 y | 1.8 y | Due in about 9 months; slight extrapolation |
| ST14000NM001G, ST12000NM001G, MG08ACA16TA, WUH721816ALE6L4 | 7.4–10.8 y | 4.1–6.4 y | 4.6–6.7 y | Optimum lies beyond observed ages; revisit with next year's data |

*Caveats a reviewer should hear:* intervals beyond the oldest observed drive are extrapolations of the fitted
Weibull, not observations. Backblaze's erasure-coded storage makes individual failures cheap, so for them a high
Cf/Cp is less plausible, which pushes the optimum later (the Cf/Cp = 3 column). The cost model is an input, not a
finding."""),
md("""## 7. Statistical process control and special causes

Daily failures per 10,000 drive-days on a u-chart. The data are over-dispersed (pods and batches fail together),
so classic Poisson limits are too tight. The **Laney u′-chart** widens the limits by the observed between-day
variation (σz = 1.42). Even so, **13 days are out of control** over the year, against none in a single quarter.
A process that looks stable for three months is not necessarily stable for twelve."""),
code("""fig("09_u_chart_daily_failures"); {k: v for k, v in M["spc"].items() if k != "rule1_dates"}"""),
md("""### Investigating the signals

Three tests separate operational causes from physical ones:

1. **Day of week.** A drive's physical failure does not know what day it is. Yet the failure rate on Tuesdays is
   **1.82× the rate on Sundays** (quasi-Poisson F-test, p = 2 × 10⁻⁷). The recorded failure date is the date a
   technician acted, so it follows the staffing schedule.
2. **Weekly chart.** Aggregating to Monday–Sunday weeks removes the weekday cycle. The weekly Laney chart flags
   exactly **five weeks**: the two weeks around the year-end holidays (low) and three weeks in April 2026 (high).
3. **Window tests** (quasi-Poisson GLM on daily counts with weekday terms, so neither overdispersion nor the weekday
   cycle can masquerade as a window effect):
   * **Holiday shutdown, Dec 19 – Jan 4:** failure rate **0.17× normal (95 % CI 0.10–0.30)**, 37 failures in 17 days,
     about a fifth of the normal rate. January shows no catch-up.
   * **April cluster, Apr 7 – May 3:** failure rate **2.09× normal (1.82–2.40)**, about 353 excess failures."""),
code("""fig("12_special_causes")
pd.read_csv("../reports/tables/special_cause_windows.csv")"""),
code("""pd.read_csv("../reports/tables/campaign_by_model.csv").head(10)"""),
code("""fig("16_april_cluster_tests")
display(pd.read_csv("../reports/tables/april_fingerprint.csv"))
pd.read_csv("../reports/tables/migration_event_study.csv")"""),
md("""**The evidence favors a sweep.** Within drive model, April failures were less often silent (13% vs 22%, odds
ratio 0.72, 95 % CI 0.54–0.96) and, when warned, more often had a warning at least 90 days old (odds ratio 1.38,
1.05–1.82). Retirement batches had no detectable effect on their datacenter's failure rate in any week from two
before to two after (every interval spans 1), and phx1, with no April retirements, spiked about as much as sac0.
This is still observational: only maintenance records can confirm a sweep. But it changes the default reading of
the cluster from "unexplained" to "probably a maintenance action", which is what the sensitivity fit in Section 5
assumed."""),
md("""**What the April cluster is, and isn't.**

* **Fleet-wide, not local.** Four of five datacenters ran significantly above their own rate (sac2 2.6×, sac0 2.3×,
  phx1 2.0×, ams5 1.7×; iad1 1.2×, not significant). A power, cooling or vibration event would hit one site.
* **Concentrated in old models from every manufacturer.** 13 of 25 testable models ran significantly above their
  own rate for the rest of the year: HGST HUH721212ALN604 (3.0×) and HUH721212ALE604 (3.2×), Seagate ST8000NM0055
  (3.6×) and ST12000NM0008 (1.6×), Toshiba MG07ACA14TA (2.4×) and MG08ACA16TA (1.8×).
* **Not the models being retired.** The migration batches around it (ST8000DM002, HUH728080ALE600) left the data
  as non-failures.

Backblaze counts drives removed for predicted failure as failures, so a proactive replacement sweep of aging
models would look like this. So would a common stressor, such as the heavy reads of a data migration surfacing
latent sector errors. The two explanations predict different evidence, which makes them testable:

* **A sweep removes drives with known, long-standing media errors.** April failures should be *less* often silent
  and carry *older* warnings than failures at other times.
* **Migration stress causes acute failures**, so more silent or freshly warned failures, concentrated where and when
  drives were being migrated.

The fingerprint test compares April failures with failures from March onward (so every failure has the same
150-day SMART look-back), within drive model. The event study regresses each datacenter's weekly failures on the
share of its drives retired from two weeks before to two weeks after, with datacenter and week fixed effects.

**Consequences for the rest of the analysis.** Daily failure counts are a maintenance-action process with
weekday, holiday and campaign effects layered on the physics. Trend tests and GLMs use quasi-Poisson errors and
weekday terms; SPC for this fleet should run on weekly totals. A quasi-Poisson trend test over the full year finds
no significant drift in the underlying rate (+1.0 % per 30 days, 95 % CI −0.6 % to +2.7 %)."""),
md("""## 8. Predicting failure 7 days ahead from SMART

* **Label:** the drive fails within the next 7 days (prevalence 0.020 % of drive-days).
* **Leak-proof split:** train on rows up to Jun 23 2026 (labels known by Jun 30), test on Jul 1 – Sep 24 2026.
  Each drive fails once, so no failure contributes positives to both sides.
* **Model selection on time, too:** the number of boosting iterations is chosen on the last four weeks of the
  training window (May 27 – Jun 23, fit on rows up to May 19, same label gap), then the model is refit on the
  whole training window. A random validation fraction would put the same drives and adjacent days on both sides;
  it stopped boosting after 30 iterations, while the time-based window chose 265.
* **Imbalance:** all positives, hash-sampled negatives (1 % train / 2.5 % test) with inverse weights carried into
  training *and* metrics, so precision reflects the true fleet base rate.
* **Features:** 10 SMART raw counters plus 7-day deltas, capacity and manufacturer.
* **Baselines:** Backblaze's rule of thumb (any of SMART 5/187/188/197/198 > 0) and L2 logistic regression."""),
code("""p = M["prediction"]
pd.DataFrame({k: {"PR-AUC": p[k]["pr_auc"], "ROC-AUC": p[k]["roc_auc"]} for k in ["gbm","logistic","rule"]}).T"""),
code("""print("bootstrap 95% CI (resampling drives):", p["bootstrap"])
print("rule:", {k: round(v, 4) for k, v in p["rule"].items()})
print("GBM at the rule's flag budget:", p["gbm_at_rule_budget"])
print("drive level:", p["drive_level"])"""),
code("""fig("10_precision_recall"); fig("11_feature_importance")"""),
md("""**Findings, stated plainly.**

* On a full held-out quarter (1,147 failing drives), both learned models rank failing drives **about 180–200× better
  than chance**: PR-AUC 0.034 [0.029, 0.042] for gradient boosting and 0.039 [0.031, 0.055] for logistic regression,
  against a 0.00020 base rate, and 26–30× the SMART rule of thumb. ROC-AUC 0.90 for gradient boosting.
* **The two models are statistically tied** (drive-clustered bootstrap CI of the difference −0.019 to +0.003). On
  one quarter of Q3 data alone, logistic regression had looked significantly better: another single-window result
  that did not survive more data.
* The feature table is written in a fixed row order. Tree binning subsamples rows, and re-reading the raw CSVs in a
  different order had moved gradient boosting's PR-AUC from 0.041 to 0.036: a reminder that a third decimal place
  of PR-AUC is not a finding.
* At the rule's own alert budget (8.8 % of drive-days flagged), gradient boosting catches 82 % of failure-week
  drive-days against the rule's 75 %.
* At a threshold that flags 0.5 % of healthy drive-days, **58 % of failing drives were flagged at least a day early**
  (574 of 986 with lead time).
* The model relies on **7-day growth** in command timeouts, uncorrectable errors, pending and reallocated sectors as
  much as on their levels: the *change* is the warning sign.
* Precision stays low in absolute terms. At a 1-in-5,000 base rate this is a triage ranking for proactive data
  evacuation, not an alarm to act on blindly. And because "failure" includes proactive removals (Section 7), part of
  what the model learns is Backblaze's own replacement policy."""),
md("""## 9. Forecasting next year's failures

Spares, technician hours and rebuild bandwidth are planned from a forecast. Meeker, Escobar & Pascual (ch. 15)
give the method for a fleet with staggered entry: at the freeze date each surviving drive has age aᵢ, its chance
of failing in the next Δ is ρᵢ = 1 − R(aᵢ+Δ)/R(aᵢ), and the total is a sum of Bernoulli(ρᵢ). Parameter
uncertainty is carried by drawing the life-model parameters from their sampling distribution. Each drive model gets
a Weibull life model if its shape is significantly different from 1, otherwise a constant rate.

**Backtest first.** Fit on October–March only, forecast April–September, compare with what happened. Two versions:
*ex-ante* freezes the fleet on March 31, which is all a planner would have; *exposure-conditional* uses the drives
actually in service afterwards, which isolates life-model error from fleet changes."""),
code("""b = M["forecast"]["backtest"]
pd.DataFrame({k: b[k] for k in ["ex_ante", "conditional"]}).T[["expected", "pi_lo", "pi_hi", "pi_disp_lo", "pi_disp_hi", "coverage_pi", "coverage_pi_disp"]]"""),
code("""print("actual:", b["actual"], " actual minus the April excess:", round(b["actual_ex_april_excess"]))
fig("13_forecast_backtest")"""),
md("""**Reading the backtest.**

* The forecast (2,374 ex-ante) fell short of the 2,696 actual failures, and outside the textbook 90 % interval. The
  shortfall (~320) is about the size of the April cluster's ~353 excess failures: without them the actual (~2,343)
  sits close to the forecast. The life models held up; the special cause was not forecastable.
* **The textbook interval is too narrow.** It assumes drives fail independently, and only 75 % of per-model intervals
  held. Failures cluster (pods, batches, maintenance sweeps), so I added a dispersion-calibrated interval
  (quasi-Poisson, with dispersion estimated from the October–March weeks only). It contains the fleet total and lifts
  per-model coverage to 81–85 %. Still short of 90 %, and reported as such.
* The six-month fit already found 7 wear-out models (the full year finds 8), enough to project aging.

**Next year.** The same method, fit on the full year, with the fleet frozen on September 30 2026:"""),
code("""n = M["forecast"]["next_year"]
print(f"next 12 months: {n['expected']:.0f} failures (90% PI {n['pi_disp_lo']}-{n['pi_disp_hi']}), vs {n['last_year_failures']} last year")
print(f"with the April 2026 removals censored: {n['ex_april']['expected']:.0f} ({n['ex_april']['pi_disp_lo']}-{n['ex_april']['pi_disp_hi']})")
fig("14_forecast_next_year")
pd.read_csv("../reports/tables/forecast_next_year.csv").head(10)[["model", "life_model", "beta", "drives", "expected", "pi_disp_lo", "pi_disp_hi", "failures_last_year"]]"""),
md("""If nothing is replaced, failures rise about 30 % to **~6,040 (90 % PI 5,470–6,640)**, or ~5,120 if the April
2026 removals were a one-off sweep. The rise is aging: Toshiba MG07ACA14TA alone goes from 422 failures to ~990
(β = 6.6), and Seagate ST24000NM002H from 334 to ~640. That is the cost of not acting on Section 6: the three
overdue models and ST24000NM002H account for most of the increase.

## 10. SMART alarm limits and the P-F interval

**P-F interval.** In RCM terms, P is the first detectable sign of a failure and F the functional failure; a
condition-monitoring task only works if the P-F interval is longer than the inspection interval. Here P is the first
media error (SMART 5 reallocated + 197 pending + 198 offline-uncorrectable sectors, the counters every manufacturer
reports) on a drive that entered the data with none, and the time to failure is estimated with the product-limit
estimator, censoring drives still running.

**What the SMART standard does and does not give.** The SMART specification (SFF-8035i, carried into the ATA
command set) defines, for each attribute, a raw count, a normalized value and a manufacturer threshold. The drive
raises its own "threshold exceeded" alarm when a pre-failure attribute's normalized value falls to its threshold.
The thresholds live in drive firmware and are set conservatively, and Drive Stats does not record them, so the
drive's own alarm cannot be scored here. The standard leaves the analysis to the host.

**Alarm limits.** So I set host-side limits on the raw counts, from the fleet's own readings: YELLOW at the 90th
percentile and RED at the 98th, per drive model, then validated them against the failure history. I scored each
limit by flag rate, 30-day precision and recall, and compared per-model limits with one fleet-wide limit."""),
code("""fig("15_pf_interval_alarm_limits")
display(pd.read_csv("../reports/tables/smart_alarm_scores.csv")[["level", "limits", "flag_rate", "precision_30d", "lift", "recall_30d", "median_lead_days"]])
pd.read_csv("../reports/tables/silent_failures.csv")"""),
md("""**Findings.**

* **The 90th percentile is zero for 14 of 20 models**, so YELLOW means "any media error". The 98th percentile varies
  from 0 to 4,992 sectors by model, which is why the limits are set per model.
* **Per-model limits beat a fleet-wide limit**: RED flags 1.6 % of drive-days against 1.8 % and catches nearly as many
  failures (59 % vs 60 %), with higher precision (2.8 % vs 2.4 %, 30× the base rate). YELLOW catches 74 % of failures
  1–30 days ahead with a median lead of 140 days.
* **A first media error is an early but weak signal**: 3.4 % of drives fail within 30 days of it, 7.4 % within 90 and
  12 % within 180. Most drives carry a few remapped sectors for a long time.
* **The P-F interval can be short.** Among drives that failed after a clean onset, the 10th percentile was 5 days
  and 12 % failed within a week. RCM practice sets the inspection interval at no more than half the P-F
  interval, which would call for polling every 2–3 days; Section 17 measures what polling less often actually costs
  (little, because alarms persist).
* **24 % of failures never warn** (no media error at any time before failure): 30 % for Toshiba, 28 % for Seagate,
  22 % for WDC, 10 % for HGST. For those failure modes, condition monitoring is not an applicable RCM task. Over the
  full history they don't become more common with age either, so redundancy is the defence.

### Scoring a recommended monitoring policy

The *Hard Disk Drives* reference in the project library (§4) recommends a tiered policy: pending or
offline-uncorrectable sectors > 0 and reported-uncorrectable > 0 are **high**; reallocation **growth** between polls
is **medium**, and "growth rate matters more than the level"; CRC errors point to a cable, not the drive;
temperature more than 5 °C above peers, and load cycles past 80 % of their rating, are **medium**. Each rule is
scored below on the same 20 models and the same 30-day outcome as the percentile limits. Growth means the
reallocated count rose within the last 7 days. The policy's critical tier (the drive's own SMART status) can't be
scored: Drive Stats doesn't record it."""),
code("""fig("19_monitoring_policy_scores")
pd.read_csv("../reports/tables/smart_policy_scores.csv")[["rule", "tier", "flag_rate", "precision_30d", "lift", "recall_30d", "median_lead_days"]]"""),
md("""* **Growth beats level, as the reference says.** A reallocated count that rose in the last week flags 0.5 % of
  drive-days at **51× the base rate** (4.7 % fail within 30 days) and catches 47 % of failures; a count above zero
  flags ten times as many days at 11×.
* **The policy beats the YELLOW percentile limit on every measure:** high tier + growth catches **76 %** of
  failures 1–30 days ahead while flagging 3.4 % of drive-days at 19×; YELLOW catches 74 % while flagging 4.8 % at 14×.
  RED remains the low-burden option (1.6 % of days, 59 % caught, 30×).
* **The CRC rule behaves as a cable check should:** it flags 0.05 % of days and precedes 0.5 % of failures.
* **"5 °C above peers" is noise here:** it flags 10 % of drive-days at 1.2×. **Above 50 °C** is rare (0.05 % of days)
  and precedes 0.7 % of failures. **Load cycles past 80 % of a 600,000 rating** preceded only 5 failures: too rare to
  judge.

## 11. Temperature acceleration

Reliability-physics models treat temperature as the classic accelerating stress, usually through the Arrhenius
relationship with an assumed activation energy (0.7 eV is a common default). Raw AFR does rise in the hottest band
(2.4 % above 45 °C against 1.1–1.5 % elsewhere), but the hottest drives are concentrated in a few models, some of
them high-failure ones (MG08ACA16TEY, WUH721816ALE6L0, ST8000NM0055), and in particular datacenters. The model
below estimates the activation energy **within drive model, datacenter and age band**, using each drive's mean
temperature."""),
code("""fig("17_temperature_arrhenius")
display(pd.read_csv("../reports/tables/temperature_adjusted.csv"))
{k: round(v, 3) if isinstance(v, float) else v for k, v in M["temperature_arrhenius"].items()}"""),
md("""**No temperature acceleration is detectable in this fleet's operating range (22–45 °C).** The activation energy
is −0.02 eV (95 % CI −0.29 to +0.26), and even the upper bound means at most a 1.37× higher failure rate at 40 °C
than at 30 °C, where an assumed 0.7 eV would predict 2.35×. The hottest band's excess shrinks to 1.9× and is not
significant (p = 0.21) once model, datacenter and age are accounted for. Meeker et al. (§19.1.3) warn that an assumed activation
energy makes intervals look far more certain than they are; here the field data rule out the usual default.
Caveat: temperature varies only across drive positions, not by design, so this is an observational association
within the 22–45 °C range, not a statement about higher temperatures.

**Too cold as well as too hot?** Field studies have reported higher failure rates at both ends of the range. A
quadratic term in temperature, under the same adjustment, finds no curvature (p = 0.84), and the coldest band
(below 25 °C, 124 failures) runs at 0.77× the 30–35 °C rate (CI 0.30–1.94). In this fleet's range neither end is
measurably worse."""),
md("""## 12. Do drives from one batch fail together?

The *Hard Disk Drives* reference warns that drives from one batch tend to fail close together. Drive Stats has no
batch field, so two proxies are used: the **install cohort** (model + datacenter + estimated install month, from
the first day seen minus power-on age), and the **serial-number prefix**, with the prefix length chosen per model
so groups have a median of 100 or more drives. Serial encodings are undocumented, so it's a check, not the main test.

Two questions, two tests:
* **Rate:** after age, does the failure rate differ between batches? Each cohort's expected failures come from its
  model's age-specific rates; the Pearson statistic tests for extra-Poisson variation, and τ² is the variance of a
  cohort's relative risk.
* **Timing:** do a batch's failures arrive close together? Count same-cohort failure pairs within 14 days, against
  shuffles of failure dates among failed drives of the same model, datacenter and 1-year age band. Shared age alone
  makes a batch fail at similar times under wear-out; shuffling within age bands removes that."""),
code("""fig("20_batch_effects")
display(pd.read_csv("../reports/tables/batch_timing.csv"))
{k: v for k, v in M["batches"].items() if k != "min_cohort_drives"}"""),
md("""* **Batches differ in how many fail.** Install cohorts differ beyond chance in 16 of 18 models, serial-prefix
  groups in 9 of 10, and the two proxies agree on the size: **τ² ≈ 0.16–0.17**, a batch-to-batch spread of about
  ±40 % around the model's rate. The serial test doesn't include the datacenter, so this is not just environment,
  and it survives treating the April removals as censored (15 of 18 and 9 of 10).
* **They don't fail together in time.** Same-cohort failure pairs within 14 days run 1.03× the age-matched shuffles
  by install cohort (p = 0.02) and 0.99× by serial prefix (p = 0.89). The clustering is in the *rate*, not in bursts.
* For operations this means a bad batch shows up as a persistently high rate, which per-model SPC and cohort-level
  AFR tracking can catch, rather than as a sudden wave. It also feeds the next section: a group built from one batch
  shares that batch's rate."""),
md("""## 13. Redundancy and data-loss risk

Backblaze stores data in Vaults: erasure-coded groups of 17 data + 3 parity drives. A group loses data when a 4th
drive fails before the first three are rebuilt. This is a continuous-time Markov model on the number of failed
drives, with the failure rate measured here and the rebuild time swept from 1 to 14 days (neither the data nor the
books give it). The loss rate uses the birth-death product form, which stays accurate at 10⁻¹⁵, and is cross-checked
against the matrix exponential of the generator. Correlation comes from the data:
* **one batch per group:** every drive shares a gamma frailty with the τ² measured in Section 12;
* **a cluster:** the rate runs at 2.09× for 4 weeks, as in April 2026.

16+4 and an 8+2 (RAID-6-style) group are shown for comparison."""),
code("""fig("21_redundancy_loss_probability")
r = pd.read_csv("../reports/tables/redundancy_loss_probability.csv")
r[(r.rate == "fleet") & r.rebuild_days.isin([1, 7, 14])][["layout", "rebuild_days", "independent", "same_batch", "same_batch_cluster", "same_batch_cluster_x"]]"""),
code("""pd.read_csv("../reports/tables/redundancy_ure.csv")"""),
md("""* **17+3 at the fleet's 1.36 % AFR and a 7-day rebuild: about 5 × 10⁻⁹ per group-year** if failures were
  independent. Building a group from one batch multiplies that by 2.3, and adding an April-style cluster by 5.4
  (2.5 × 10⁻⁸). Across the fleet's ~18,900 groups that is still about one loss event per 2,000 years.
* **Correlation hurts more as parity rises:** ×15 for 16+4 against ×2.5 for 8+2, because a loss needs more
  simultaneous failures and the shared frailty multiplies each of them. Independence assumptions overstate the
  benefit of extra parity.
* **Rebuild time is the strongest lever an operator controls day to day:** going from 14 days to 1 cuts 17+3 risk by
  about 2,600×. Section 20 ranks it against AFR, batches and clusters.
* **Unreadable sectors dominate whole-group loss.** With all parity consumed, a rebuild reads every surviving drive
  in full; at the 10⁻¹⁵ datasheet limit, reading 8 × 20 TB has a 72 % chance of at least one unrecoverable error.
  For 8+2 with a 7-day rebuild, that makes stripe-level loss about 700× more frequent than whole-group loss
  (2.3 × 10⁻⁴ against 3.3 × 10⁻⁷ per group-year). The datasheet error rate is a limit, not a measurement, so this is
  an upper bound; it is why scrubs and a third parity drive matter."""),
md("""## 14. Datasheet rating vs field

Datasheet MTBF is a population failure rate under rated conditions: 2.5 million hours is an AFR of 0.35 %
(AFR = 1 − exp(−8,760 / MTBF)). Each of the 19 models with at least a million drive-days and a datasheet I could
verify is compared with its field AFR below; ST8000DM002, a desktop drive, is left out because no Seagate document
stating its MTBF was found. Sources are listed in `src/bbrel/specs.py`."""),
code("""fig("22_datasheet_vs_field")
pd.read_csv("../reports/tables/datasheet_vs_field.csv")[["model", "family", "median_age_y", "afr_pct", "datasheet_afr_pct", "field_to_datasheet", "ratio_lo", "ratio_hi"]]"""),
md("""* **18 of 19 models fail more often than their datasheet says**; only WUH722222ALE6L4 meets it (1.03×). The
  median model runs at **3.0×** its rating and the fleet as a whole at 1.31 % against 0.35 % (3.7×). The worst,
  HUH721212ALN604 at 7.5 years, runs at 13.5×.
* **Age explains part of it, not all.** The datasheet figure assumes the useful-life period of a 5-year design life;
  several of the worst models are past it. But even MG10ACA20TE at 1.3 years runs at 2.6×.
* Backblaze's "failure" includes proactive removals, and datasheet ratings assume workload and temperature limits,
  so a ratio above 1 is the expected direction. Its size, and the spread across models, is the useful part: the
  datasheet is a design target, not a planning number. Field AFR from data like these is."""),
md("""## 15. The pipeline as an ISO 13374 condition-monitoring chain

ISO 13374 (MIMOSA OSA-CBM) describes condition-based maintenance as a chain of processing blocks. This project
covers each one:

| ISO 13374 block | In this project |
|---|---|
| Data acquisition | Daily SMART snapshots for 378,409 drives (`ingest.py`) |
| Data manipulation | Drive-level exposure, power-on age, left truncation, reset detection (`prep.py`); 7-day growth and peer deltas (`alarms.py`) |
| State detection | Per-model percentile limits and the scored rule-based policy (Section 10) |
| Health assessment | 7-day failure-probability model (Section 8) |
| Prognostic assessment | Per-model Weibull and two-mode (GLFP) life models, B10, conditional reliability (Section 5); next-year failure forecast (Section 9) |
| Advisory generation | Replacement ages (Section 6), spares forecast (Section 9), redundancy and rebuild-time guidance (Section 13) |

As with oil or vibration analysis, the strongest signal is a change from a drive's own baseline and from its
same-model peers (reallocation growth, per-model limits), not one absolute limit."""),
md("""## 16. Warranty: who pays, claims per drive, and workload

Enterprise drives here carry a **5-year limited warranty from the vendor's ship date**, conditioned on a **550 TB/yr
workload** (Seagate's OEM and cloud-provider statement, Toshiba MG and WD Ultrastar datasheets); ST8000DM002 is a desktop
drive with a 2-year warranty and a 55 TB/yr limit. Drive Stats has no ship date, so the warranty clock runs from
power-on age, with 3- and 6-month shipping lags as sensitivity. Drive Stats is also a snapshot of drives in service:
drives that leave without failing (about 7,700 this year, 6,594 of them more than a week before the end,
mostly in retirement campaigns) are censored, and next year's
split is shown with and without retirements at this year's rate."""),
code("""fig("23_warranty")
w = M["warranty"]
pd.DataFrame({lag: {"failures in warranty": v["failures_in"], "failures past warranty": v["failures_out"],
                    "share of failures past": v["share_failures_out"], "share of exposure past": v["share_exposure_out"],
                    "rate ratio after expiry (within model)": v["rr_out_in_within_model"]}
              for lag, v in w["coverage"].items()}).rename(columns=lambda c: f"lag {c} y")"""),
code("""pd.DataFrame({k: {part: v[part]["expected"] for part in ("in", "out", "unknown")} for k, v in w["next_year"].items()}).round(0)"""),
md("""* **This year**, 46 % of failures came from drives past warranty, which were 28 % of the exposure. Comparing each
  model with itself, drives fail **1.54× as often after expiry** (CI 1.47–1.61); with a 6-month lag the share past
  warranty rises to 56 %.
* **Next year**, of ~6,040 forecast failures, ~2,240 fall in warranty, **~3,260 past it**, and ~540 in 8–12 TB models
  launched in 2016–17 whose power-on counters can't be trusted (almost certainly past warranty too). 34,400 drives
  lose coverage during the year. At Backblaze's ~$14/TB, the past-warranty and unknown-age failures are ~48,000 TB of
  drives, about $670,000 before labour.
* **That bill is a retirement decision**: MG07ACA14TA (~1,000), ST12000NM0008 (~630) and HUH721212ALN604 (~450) carry
  most of it, the three models Section 6 finds overdue. Retiring at this year's steady rate removes only ~40 failures;
  Backblaze retires in campaigns."""),
code("""cl = pd.read_csv("../reports/tables/warranty_claims_per_drive.csv")
print("fleet claims per drive over 5 y:", {k: round(v, 4) for k, v in w["claims"]["fleet_h5"].items() if isinstance(v, float)},
      "| datasheet:", round(w["claims"]["datasheet_h5"], 4), "| reserve for 10,000 drives:", w["claims"]["reserve_pi"])
cl[["model", "h_w", "h_w_lo", "h_w_hi", "complete", "years_observed", "datasheet_claims", "field_to_datasheet", "first_year_share"]]"""),
md("""* **The manufacturer's side.** Summing the observed hazard over ages 0–5, the fleet makes **4.8 claims per 100
  drives** (4.6–5.0) over the warranty, 2.7× the 1.75 the datasheet AFR implies; 13 of 18 models are significantly
  above it. For a constant rate the renewal function M(W) is exactly λW; at these small values it is close to the summed
  hazard, and the renewal function is reported as a cross-check where the life model covers early life. A vendor
  shipping 10,000 drives with this field profile should reserve for 423–536 claims (90 % PI), not 175.
* Three quarters of ST16000NM001G's claims come in its first year: its 3.7 % defective subpopulation (Section 5).
* Only four models are observed at every age 0–5; the others fill missing years at their observed mean and are drawn
  hollow. For ST24000NM002H, whose hazard is rising, that understates the claims."""),
code("""pd.read_csv("../reports/tables/warranty_retirement_credit.csv").round(3)"""),
md("""* **Warranty credit and retirement age.** A claim returns roughly one drive, about 8 % of a failure's cost at
  Cf/Cp = 10. With that credit the cost-optimal retirement age moves by at most 0.3 years and the long-run cost falls
  0.3–4.8 %. Only when failures are cheap does warranty timing decide: ST24000NM002H at Cf/Cp = 3 moves to exactly
  5.0 years, retire at expiry."""),
code("""fig("24_workload_vs_rating")
print(w["workload"]["trend"]); print(w["workload"]["desktop"])
pd.read_csv("../reports/tables/workload_failure.csv").round(3)"""),
md("""* **Workload, the second warranty dimension.** SMART 241/242 give annualized TB read and written for 15 models; three
  SAS models with impossible tails are excluded as having different counter units. No enterprise drive comes near
  550 TB/yr (highest 99th percentile 373). The desktop ST8000DM002 sits at its 55 TB/yr limit, 44 % of drives above it.
* **Busier drives don't fail more often.** Workload is measured in the study's first 90 days and failures are counted
  only after that. Measuring each drive over its own window is biased, because drives that fail have shorter windows;
  that version made low-workload drives look 1.4× worse. Within model and age: **0.95× per doubling** (0.81–1.12).
  ST8000DM002 drives above their rating: 0.82× (0.46–1.39).
* Seagate's OEM statement allows a $50 fee for returns that test within specification. Backblaze counts proactive
  removals as failures, so some claims could come back no-fault-found; the data can't say how many."""),
md("""## 17. Does condition monitoring work, and for which drives?

Section 10 scores the alarms on all failures pooled. Reliability-centered maintenance asks two narrower questions
before keeping an on-condition task (SAE JA1011; *Rules of Thumb for Maintenance and Reliability Engineers*, ch. 3):

* **Is it applicable?** There must be a detectable potential failure, with a P-F interval long and consistent enough
  to act on at a practical inspection interval.
* **Is it effective (worth doing)?** Acting on it must cost less than the failures it prevents.

`cm_efficacy.py` answers both from each drive's alarm history, for the recommended policy of Section 10 (pending or
uncorrectable sectors, or reallocation growth), on the whole fleet. A failure is *caught* if the alarm was on at
least one day before it; failures in the first 90 days of the data are left out (too little history)."""),
code("""fig("28_cm_applicability")
cm_ = M["cm_efficacy"]
print(f"failures scored: {cm_['failures_scored']:,}, caught {cm_['catch']:.1%}, never a media error {cm_['silent_share']:.1%}")
print("within-model odds ratio per doubling of age:", {k: round(v, 3) for k, v in cm_["age_effect"].items()})
print("by quarter:", cm_["by_quarter"])
pd.read_csv("../reports/tables/cm_catch_by_model.csv")[["model", "manufacturer", "failures", "catch", "catch_lo",
    "catch_hi", "silent_share", "median_lead_d"]].round(3)"""),
md("""* **Applicability depends on the model.** 78 % of failures were preceded by the alarm, from 96 % for HUH721212ALN604
  down to **13 % for ST24000NM002H** (95 % CI 9–17 %), where 87 % of failures never showed a media error. The model
  reports SMART normally; its failures are young (median 1.15 years) and of a kind the media counters don't see. It is
  the model the early-warning screen (Section 19) flags at 11× expected: condition monitoring can't protect it, so the
  levers are fleet-level ones.
* **Wear-out warns, early failures don't.** 46 % of failures under 3 months old were caught, 95 % at 7–10 years.
  Within model the odds rise 1.5× per doubling of age at failure (CI 1.35–1.70), with or without ST24000NM002H: the
  RCM picture of on-condition tasks catching gradual degradation, not random or early-life defects. Monitoring and age
  replacement therefore compete for the same failures (Section 18).
* **Stable over the year**: 76 %, 80 % and 79 % in the second to fourth quarters."""),
code("""pd.read_csv("../reports/tables/cm_polling_lead.csv", index_col=0).round(3)"""),
md("""**Polling interval barely matters.** Rows: SMART read every k days (averaged over the k possible offsets); columns:
the alarm must be read at least L days before the failure. Weekly polling loses 2 points against daily (78.3 →
76.2 %), monthly 9. An alarm usually stays on once raised, so the short tail of the P-F curve (Section 10), which by
the half-the-P-F-interval rule suggested polling every 2–3 days, overstates the need."""),
code("""fig("29_cm_when_to_act")
display(pd.read_csv("../reports/tables/cm_post_alarm_hazard.csv").round(3))
r_ = pd.read_csv("../reports/tables/cm_post_alarm_risk.csv")
print("never-alarmed failure rate per drive-year:", round(cm_["baseline_rate_per_y"], 4))
print("30-day 'false alarms' failing in the next 11 months:", round(cm_["false_alarms_30d_failing_next_11m"], 3))
print("false-alarm correction for the policy simulation:", cm_["false_alarm_scale"])
r_[["by", "group", "alarms", "failed", "p_fail", "p_lo", "p_hi", "breakeven_cf_cp", "breakeven_lo", "breakeven_hi"]].round(3)"""),
md("""**What an alarm means.** 16,058 drives raised a first alarm during the study (alarms on at entry, and those first
seen on the failure day, which are the failure rather than a warning, are left out). Their failure rate is 41 % a year
in the first week, 22 % at 1–3 months and still **14.5 % at 6–12 months**, about 44× the 0.33 % of drives that never
alarm. 16 % fail within a year; of the drives that survived the first 30 days (the 30-day scoring's "false alarms"),
13.7 % fail in the next 11 months. An alarm marks lasting damage, not only imminent failure.

**When replacing on an alarm pays.** Replacing costs Cp; leaving the drive costs Cf with probability P(fail within a
year | alarm), against P₀ for the drive that replaces it. Replacing pays when Cf/Cp > 1 / (P − P₀):

* fleet: P = 16 %, break-even ≈ **6.4**;
* pending or uncorrectable sectors 23 % (4.3); reallocation growth alone 11 % (9.0);
* by model, from ST12000NM0008 (41 %, 2.5) and MG07ACA14TA (32 %, 3.2) to MG08ACA16TA and MG11ACA24TE (5 %, ~20) and
  ST10000NM0086 (2 %, ~50). MG08ACA16TA alone raised a fifth of the fleet's first alarms, and few of those drives
  failed.

One fleet-wide rule is mis-calibrated: near Cf/Cp = 10 it should replace on any alarm for most models but only watch a
reallocation-growth alarm on MG08ACA16TA. The one-year horizon is conservative.

**What it can't settle.** Backblaze counts SMART-driven pulls as failures, so some caught failures may be removals the
alarm caused. Caught and silent failures share the same weekday pattern, so the data can't separate pulls from
deaths; the catch rates are upper bounds."""),
code("""cm_["weekday_caught_vs_silent"]"""),
md("""## 18. Scheduled replacement and condition monitoring, together

Sections 6 and 10 each answer half of "how do we keep drives from failing in service?", and they overlap: a drive
retired at its replacement age can't alarm or fail, and a drive swapped on an alarm resets the clock for its age
replacement. `policy_sim.py` simulates them together.

* Each of the 366,065 drives in service on 2026-09-30 is a slot followed for five years. The drive in a slot fails at a
  time drawn from its model's life model (Section 9), conditional on its current age; a replacement drive follows the
  fleet's observed rate by age (Section 16).
* **Monitoring**: 76 % of failures are preceded by the recommended alarm (Section 10), with a warning time drawn from the
  1,762 measured ones (median 86 days, 10th–90th percentile 12–223); healthy drives alarm at the measured 4.5 % a
  year. Every alarm is acted on.
* **Age**: the eight wear-out models are replaced at their cost-optimal age T\\*; drives already past it are replaced in
  a campaign over the first year.
* **Later age + monitoring** recomputes T\\* for a monitored fleet: there a failure costs 0.76·Cp + 0.24·Cf on average,
  so waiting longer pays.
* Earliest event wins; the slot gets a new drive and the loop repeats. Three replications per setting; Monte Carlo
  error is under 0.5 % of any cost. Cp = 1."""),
code("""fig("25_policy_simulation")
ps_ = M["policy_sim"]
print("monitoring parameters:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ps_["monitoring"].items()})
print("run to failure, year 1:", round(ps_["year1_run_to_failure"]), "(forecast 6,040, 90 % PI 5,470-6,640)")
pd.DataFrame(ps_["base"]).T[["unplanned_failures", "alarm_swaps_true", "alarm_swaps_false", "age_swaps",
                             "removals_backblaze", "cost_vs_rtf", "unplanned_vs_rtf"]].round(3)"""),
code("""ages = pd.DataFrame(ps_["replacement_ages_base"], index=["T* (run to failure)", "T* (monitored fleet)"]).T.round(1)
summ = pd.read_csv("../reports/tables/policy_sim_summary.csv")
display(ages)
summ.pivot_table(index=["false_alarm_scale", "policy"], columns="cost_ratio", values="cost_vs_rtf").round(3)"""),
md("""* **Validation**: running to failure gives ~5,900 failures in year 1, inside the forecast's interval. Failures then
  climb to ~13,900 in year 5 as the wear-out models age.
* **Each lever alone** (Cf/Cp = 10): age replacement cuts unplanned failures 56 % for 106,000 scheduled swaps, at 66 % of
  run-to-failure cost; monitoring cuts them 78 %, at 47 %.
* **Together, the schedule has to move.** With the run-to-failure replacement ages, the combination prevents 90 % of
  failures but costs 51 %, more than monitoring alone: the schedule retires drives the alarm would have caught.
  Re-optimized for a monitored fleet, most ages roughly double (ST12000NM0008 6.3 → 11.5 y; MG07ACA14TA's steep wall
  only to 7.8 y), scheduled swaps fall from 99,000 to 40,000, and it is the cheapest policy at Cf/Cp ≥ 10:
  **45 % of run-to-failure cost, 85 % fewer unplanned failures**.
* **False alarms decide when monitoring pays.** 82,000 of 119,000 alarm swaps are on drives that would not have failed.
  At Cf/Cp = 3 age replacement alone is cheapest; at 2, running to failure. But alarmed drives that survive the
  window keep failing at 14.5 % a year (Section 17): holding that rate, 28 % of the "false" alarms would have failed
  within five years. Rerun with 0.72× the false alarms (the 0.716 block above, and the dotted lines), monitoring is
  cheapest from Cf/Cp = 3 (89 % of run-to-failure cost), and at Cf/Cp = 10 re-optimized ages with monitoring cost
  41 % instead of 45 %.
* **Backblaze's AFR would rise.** Proactive pulls count as failures there: under monitoring, reported removals go from
  ~6,000 to ~24,000 a year while unplanned failures fall to ~1,400–2,800. Reported AFR should be split into failures
  and pulls."""),
md("""## 19. Which models are really worse? Shrunk rates and a monthly early-warning screen

Section 2 ranks models by raw AFR, and two things make that ranking shaky. A model's AFR mixes how good it is with how
old its drives are, and a small model's AFR rests on a handful of failures: the "best" model, ST12000NM000J at 0.19 %,
is **2 failures**. `shrinkage.py` fixes both, with tools from reliability databases and drug-safety signal detection.

* **Age standardization.** Each model's expected failures are its drive-years in each half-year age band times the
  failure rate of *the other models* in that band. Leaving the model out matters: WUH722222ALE6L4 is most of the
  1.5–2.5-year exposure and would otherwise set its own reference. Observed ÷ expected is 1 for a model that fails like
  other drives of its ages.
* **Empirical Bayes shrinkage** (gamma-Poisson; Modarres et al., *Reliability and Risk Analysis*, §5.6, where generic
  failure-rate data form the prior; DuMouchel 1999 fits the prior to the data). Each model's ratio gets a gamma prior
  fitted to all models; the posterior pulls a model with few expected failures toward the typical model and leaves one
  with hundreds alone. The five models with power-on-hour resets have no usable age and get only the crude
  (all-ages) shrunk AFR."""),
code("""fig("26_shrunk_model_ratios")
sh_ = M["shrinkage"]
print("prior:", {k: round(v, 3) for k, v in sh_["prior"].items() if not isinstance(v, dict)})
print("crude prior:", {k: round(v, 3) for k, v in sh_["prior"]["crude"].items()})
print("verdicts, models with >= 50,000 drive-days:", sh_["verdicts_big_models"])
mt = pd.read_csv("../reports/tables/model_ratios_shrunk.csv")
mt[mt.drive_days >= 50_000][["model", "failures", "afr_pct", "crude_eb_afr_pct", "median_age_y", "smr", "eb_mean",
                             "eb_q025", "eb_q975", "std_afr_pct", "verdict"]].round(2)"""),
md("""* **The fitted prior** puts the typical model at 1.48× the drive-weighted fleet (SD 1.13): there are many small, old,
  bad models. It is worth about 1.2 expected failures, so it moves only models with a few.
* **The best raw model survives, just.** ST12000NM000J's 0.19 % becomes 0.33 % (95 % interval 0.08–0.73 %) shrunk,
  and after age standardization 0.40× (0.10–0.90) the fleet: still better than drives of its age, but nobody should
  quote 0.19 %. ST8000NM000A (1 failure) moves from 3rd to 6th by shrinkage alone and is not distinguishable from the
  fleet.
* **Age changes the ranking more than shrinkage does.** The model that fails least *for its age* is HGST
  HUH721212ALE600, 7.3 years old with a raw 0.81 %: 0.26× (0.16–0.37), about 0.33 % at the fleet's age mix.
  MG07ACA14TA, overdue for replacement in Section 6, is 0.60× drives its age, so it is worn out, not bad. MG08ACA16TA's
  respectable 0.84 % is 1.19× (1.07–1.32) what drives its age do.
* Of the 32 models with at least 50,000 drive-days: 10 fail more than drives of the same ages, 9 fewer, 9 can't be
  told apart, and 4 have no usable age."""),
code("""print(sh_["half_split"])"""),
md("""**Does shrinkage predict better?** Ratios estimated on October–March were used to predict each model's April–September
failures (expected counts from the first half's age profile, level from the second half). For the 23 models with
fewer than 20 failures in the first half, shrinkage cut the mean absolute error from 2.22 to 2.02 failures (−9 %);
across all 41 models the gain is small (14.90 → 14.81), because big models barely move. Both beat "every model is
average" (30.9) by half. Shrinkage helps, modestly, where it should.

### A monthly early-warning screen

The Section 7 control chart watches the fleet; the Weibull fits need a year of data. Between them, a reliability team
needs a monthly answer to "is any model failing out of proportion?" The method is drug-safety disproportionality
analysis (proportional reporting ratios, Evans et al. 2001; shrunk ratios, DuMouchel 1999, Norén et al. 2013), which
NHTSA-style defect surveillance borrows:

* **Each month**, for each model, failures over the last three months against the count expected for drives of the
  same ages. The age profile comes from earlier months only (what was known then), without the model itself.
* **The level comes from the other models in the same window.** Fleet-wide recording effects (the holiday shutdown,
  the April removal sweep, Section 7) then cancel, and only model-specific excess remains.
* **Ratios are shrunk across models** in each window; a model is flagged when the posterior 5th percentile (EB05) is
  above 1. The PRR-style raw rule (exact Poisson p < 0.05, at least 3 failures) and Norén's closed-form IC025 run
  alongside.
* **A flag is confirmed** when the model's failures in the *following* three months exceed expectation (exact 95 %
  lower bound of O/E above 1). Flags from January to June can be scored."""),
code("""fig("27_early_warning_screen")
ew = M["early_warning"]
display(pd.read_csv("../reports/tables/early_warning_scores.csv").round(3))
display(pd.read_csv("../reports/tables/early_warning_first_flags.csv").round(2))
pd.DataFrame(ew["last_month"])"""),
md("""* **Most flags are confirmed:** 79 % of the shrunk screen's 48 flags were followed by a quarter of excess failures, and
  it caught 83 % of the model-quarters that turned out to be in excess. Same-window calibration earns its place: the
  screen that keeps earlier months' level flags 11 models in May against 7, picking up the April sweep, and fewer of
  its flags are confirmed against the same outcome (75 %).
* **Shrinkage barely changes the flags.** The raw rule's minimum of 3 failures already does most of the work; the
  only difference is one raw flag (ST16000NM002J in June, 4 failures against 1.3 expected) that was not confirmed.
  Here shrinkage matters for estimates and rankings, not for alarms.
* **What the screen sees that the year-long fits don't.** Most flags are the known bad models (ST24000NM002H every
  month, at 4–7× its age peers until June and 11–12× since July, as its own three-month AFR climbed from 2.9 % to
  4.8 %). Three are new:
  * **WUH721816ALE6L4** (27,000 drives), flagged from July at 1.4–1.9×; the Weibull fit already calls it wear-out
    (β = 1.7).
  * **MG10ACA20TE** (30,000 drives), flagged from August. The Weibull fit calls it constant-hazard (β = 0.91) and the
    forecast uses a constant 0.9 %, but its own rate doubled from 0.46 % (Nov–Jan) to about 1.0 % since April and
    stayed there while drives of its age did not follow. It should be watched before the next forecast.
  * **MG09ACA16TE** (1,032 drives), one month so far: wait for confirmation."""),
md("""## 20. Which redundancy lever, and which drive, matters most?

Section 13 sweeps one redundancy parameter at a time. Importance measures (Dui & Wu, *Importance-Informed Reliability
Engineering*, ch. 1.5 and 2.3-2.4) rank them on one scale and ask which *drive* in a group matters most.
`importance.py` models a group of n drives that tolerates m concurrent failures; each drive is down (failed, not yet
rebuilt) with steady-state probability q_i = λ_i W / (1 + λ_i W), independently given its rate.

* **Birnbaum** I_B(i) = ∂Q/∂q_i = P(exactly m of the other drives down): the chance drive i is pivotal. The loss
  rate is Σ λ_i (1 − q_i) I_B(i), which reproduces Section 13's product form.
* **Criticality** I_B q_i / Q and **Fussell–Vesely** P(i down | group down) weight it by the drive's own
  unavailability; **RAW** = Q(i down)/Q and **RRW** = Q/Q(i up).
* **Joint importance** JRI(i, j) = ∂²Q/∂q_i∂q_j (eq. 2.100-2.107).
* For continuous levers, the **elasticity** d ln P / d ln x and its share, the **differential importance measure**
  (DIM, eq. 2.121).

Base case: 17+3 at the fleet AFR, a 7-day rebuild, one batch per group (τ² from Section 12) and one 4-week
April-style cluster a year."""),
code("""fig("30_redundancy_levers")
im_ = M["importance"]
print("base:", {k: round(v, 4) for k, v in im_["base"].items()})
print("AFR range:", im_["afr_range"])
lv = pd.read_csv("../reports/tables/importance_levers.csv")
lv.pivot_table(index=["metric", "parameter"], columns="layout", values=["elasticity", "factor_low", "factor_high"]).round(3)"""),
md("""* **Elasticities, 17+3: AFR 4.0, rebuild time 3.0, batch correlation 0.7, cluster weeks 0.6** (DIM 48 / 36 / 8 / 7 %).
  AFR and rebuild time enter as λ^(m+1) and W^m, so they weigh more as parity rises; so does correlation (1.1 for
  16+4, 0.4 for 8+2).
* **Over realistic ranges** the drive model moves 17+3 risk from 0.005× (best large model, 0.36 %) to 142× (worst,
  4.7 %); rebuild time from 0.003× (1 day) to 7.9× (14 days). Mixing batches halves it (0.44×).
* **Stripe loss**: the unreadable-sector class barely matters for 17+3 (elasticity 0.2) but does for 8+2 (0.5):
  a 10⁻¹⁶ drive cuts 8+2 stripe losses to 0.17×."""),
code("""fig("31_redundancy_component_importance")
cp = pd.read_csv("../reports/tables/importance_components.csv")
display(cp[["layout", "scenario", "afr", "loss_multiplier", "birnbaum_ratio", "criticality_ratio",
            "fussell_vesely_ratio", "raw_ratio", "rrw_special"]].round(3))
display(pd.read_csv("../reports/tables/importance_joint.csv"))
display(pd.read_csv("../reports/tables/importance_degraded.csv").pivot(index="drives_down", columns="layout",
                                                                         values="p_loss_before_rebuild"))
display(pd.read_csv("../reports/tables/importance_assignment.csv")[["layout", "filling", "loss_events_per_year", "vs_mixed"]])
pd.read_csv("../reports/tables/importance_assignment_models.csv").query("layout == '17+3'").head(6).round({"afr": 4, "groups": 1, "share": 3})"""),
md("""* **One unusual drive in a 17+3 group.** A drive in its first 90 days after a SMART alarm (26 %/yr, Section 17)
  multiplies the group's loss rate **4.6×**. Its Birnbaum importance is 0.26× an ordinary drive's, the lowest in the
  group, because Birnbaum depends only on the *other* drives, which are healthy. Its criticality and Fussell–Vesely
  are 5×, and its risk reduction worth is 5.7. Birnbaum answers "whose reliability helps most at the margin";
  criticality answers "which drive is behind the losses", the question for choosing which drive to swap. The worst
  large model's drive: 1.5× the group's risk, criticality 2.5×.
* **Degraded groups.** JRI is positive: one drive down makes every other ~720× more important (1,000× for 16+4,
  1,100× for 8+2). Over a 7-day rebuild a 17+3 group loses data with probability 9 × 10⁻⁹ with one drive down,
  8 × 10⁻⁶ with two and **0.44 %** with three. Groups with two or more drives down should be rebuilt first, and planned
  pulls (even of an alarmed drive, ~0.5 % chance of failing over the rebuild) should wait.
* **How groups are filled.** Loss is convex in the drives' rates (λ⁴ for 17+3), so by Jensen's inequality filling each
  group from one model gives more losses than mixing: **11×** for 17+3 with the fleet's shrunk per-model AFRs (Section
  19), **24×** if each group is also one batch; 33× and 121× for 16+4, 4× and 6× for 8+2. Two models, HUH721212ALN604
  and ST24000NM002H (5 % of drives), would carry half the risk. Drive Stats doesn't say how Backblaze fills its
  groups: this is a design comparison."""),
md("""## 21. An AIAG-VDA FMEA, scored from the data

`fmea.py` follows the AIAG & VDA FMEA Handbook (2019), as given in SAE J1739-2021. The design FMEA's detection
rating scores verification before release, which field data can't see; the supplemental **FMEA for monitoring and
system response (FMEA-MSR)** scores faults that occur in service, are caught by a monitor and answered by the
system. That is this fleet: SMART with a planned swap, and the erasure code's detection of a lost drive with a
rebuild. It rates severity (S), frequency (F) and monitoring (M) and ranks with Action Priority (AP), the handbook's
sample table for FMEA-MSR, instead of the RPN.

* **Scope (steps 1-3).** The fleet as measured, in 17+3 groups with a 7-day rebuild, SMART read daily and a drive
  swapped on its first alarm; 8+2 groups rated alongside. Structure: fleet → group → drive. The fault-tolerant time
  for a drive is 7 days, the time a planned swap needs; for a group with all parity in use, the rebuild.
* **Scales** are this project's (the handbook leaves the examples column to each company): S from the effect on
  customers' data and the group; F as the probability per drive or group over a 5-year life, and below 0.1 % the
  expected count across the fleet; M as the share of occurrences detected and answered in time, measured in
  Section 17 (alarm at least 7 days ahead) or modelled in Section 13 (rebuild finishes first)."""),
code("""display(pd.read_csv("../reports/tables/fmea_scales.csv").pivot(index="rating", columns="scale", values="criterion")
        .sort_index(ascending=False))
fig("32_fmea_worksheet")
fm = pd.read_csv("../reports/tables/fmea_worksheet.csv")
fm[["id", "cause", "effect", "S", "F", "M", "AP", "AP_after", "RPN", "p_item", "expected_in_fleet", "monitored", "basis"]]"""),
md("""* **Every drive-level cause is High.** At F8-F10 the table returns High for a severity-5 effect whatever M is; the
  rarer causes are High because SMART misses most of them. So the team must act or document why the controls suffice; erasure coding is that control, holding a
  drive failure to S5. M shows where SMART carries the load (96 % of failures with a media-error precursor,
  HUH721212ALN604's wear-out) and where it can't (failures without a precursor 6 %, the first 3 months 32 %,
  ST24000NM002H 12 %).
* **Data loss.** 17+3 whole-group loss is Low (F2, M2), 17+3 stripe loss Medium (F2, but a rebuild reading 340 TB
  at the datasheet's 10⁻¹⁵ per bit meets an unreadable sector 93 % of the time: M10), and both 8+2 chains High
  (88 groups in 5 years would have all parity in use: F5)."""),
code("""fa = pd.read_csv("../reports/tables/fmea_actions.csv")
display(fa[["id", "effect", "F", "M", "AP", "F_fast", "M_fast", "AP_fast", "F_both", "M_both", "AP_both", "ure_needed"]])
print("RPN order contradicts AP order:", M["fmea"]["rpn_conflict_pairs"])"""),
md("""* **Step 6, re-rating.** A 1-day rebuild takes 8+2 whole-group loss to Medium and leaves the stripe chains as they
  are. Adding scrubbing that holds the effective unreadable-sector rate to 1.9 × 10⁻¹⁷ per bit (4.0 × 10⁻¹⁷ for 8+2),
  so a critical rebuild gets through 95 % of the time (M3), brings 17+3 stripe loss to Low. 8+2 stripe loss stays
  High: at F4 the table asks for M1 even to reach Medium. Section 22 measures pending sectors and turns the scrub
  target into a repair deadline.
* **AP against RPN.** The RPN puts 17+3 stripe loss (200, Medium) above three High chains with RPN 100-150, and ties
  it with two High ones at 200. AP weighs severity, then frequency, then monitoring, instead of multiplying them."""),
md("""## 22. Latent sector errors: measuring what the datasheet only bounds

Sections 13, 20 and 21 take the chance of an unreadable sector from the datasheet limit (1 per 10¹⁵ bits), a bound.
SMART 197 counts **pending sectors**: sectors the drive failed to read, waiting to be rewritten or to read back on
a retry. While one is pending, reading it fails, so a group with no parity left loses that stripe. `lse.py`
measures:

* **prevalence**: the share of drive-days with a pending count above zero (interval by linearization with the
  drive as the cluster);
* **onsets** per drive-year at risk, and what happens to each episode (cleared, drive failed, drive removed, still
  pending);
* **the repair deadline**: in steady state prevalence = λD / (1 + λD) for onset rate λ and mean time pending D, so a
  deadline L gives D = the restricted mean E[min(T, L)] of the episode durations (product-limit, episodes open at
  the end of the data censored).

The count's unit differs by vendor, so only "any pending sector" is compared."""),
code("""fig("33_latent_sector_errors")
ls_ = M["lse"]
print(f"prevalence {100 * ls_['prevalence']:.2f} % ({100 * ls_['prevalence_lo']:.2f}-{100 * ls_['prevalence_hi']:.2f}); "
      f"datasheet bound for {ls_['mean_capacity_tb']:.0f} TB {100 * ls_['datasheet_bound_per_drive']:.1f} %; "
      f"equivalent {ls_['equivalent_ure_per_bit']:.2g} per bit; onsets {ls_['onsets_per_100_drive_years']:.2f} per 100 drive-years")
display(pd.read_csv("../reports/tables/lse_by_model.csv")[["model", "manufacturer", "prevalence", "lo", "hi",
        "datasheet_bound", "field_to_datasheet", "onsets_per_100_drive_years", "p_rebuild_17_same_model"]].round(4))
display(pd.read_csv("../reports/tables/lse_by_age.csv").round(4))
pd.read_csv("../reports/tables/lse_episode_status.csv").set_index("day").loc[[1, 7, 30, 90]].round(3)"""),
md("""* **2.1 % of drive-days carry a pending sector**, 5.7× better than the datasheet bound for a 16 TB drive (12 %).
  By model 0.24 % to **12.6 % (HUH721212ALN604, the one model above its bound of 9.2 %)**; by age 0.4 % in the first
  year to 9.3 % past 7.
* **Episodes are long.** 90 days after onset 52 % are still pending, 35 % cleared and 12 % ended with the drive
  failing. 60 % of pending drive-days are in episodes already open when the data begin; the onsets and durations
  seen within the year reproduce 1.5 of the 2.1 points of prevalence."""),
code("""display(pd.read_csv("../reports/tables/lse_rebuild.csv").round(10))
display(pd.read_csv("../reports/tables/lse_repair_deadline.csv").pivot(index="deadline_d", columns="layout",
                                                                        values="p_meets").round(4))
print("steady-state check:", ls_["steady_state_check"])
pd.read_csv("../reports/tables/lse_fmea_rerating.csv")"""),
md("""* **A critical rebuild** of a 17+3 group would meet a pending sector 30 % of the time (93 % at the datasheet limit);
  8+2, 16 % (72 %). 17+3 stripe-loss events fall to a third, about one in 55 years across the fleet's groups.
* **Repair deadline.** Repairing every pending sector within 7 days would leave 0.06 % of drives carrying one and
  1.0 % of 17+3 rebuilds meeting one; the FMEA's 95 % target needs **42 days** (106 for 8+2).
* **FMEA.** On the measurement the stripe-loss chains are M6 (17+3) and M5 (8+2) instead of M10 and M8; Action
  Priority is unchanged. With the deadline met both are M3: 17+3 Low, 8+2 still High.
* **Caveats.** Sectors that have gone bad but not been read since aren't counted; a pending sector may hold no live
  data or read back on a retry; why sectors stay pending isn't in the data; the deadline model assumes repair doesn't
  change the onset rate."""),
md("""## 23. Spares: how many drives to hold

Section 9 forecasts failures; a stockroom needs the number of spares that covers a resupply lead time. `spares.py`
uses a base stock S per pool of interchangeable drives: each failure is replaced from stock and reordered, the
order arrives a lead time L later, and the pool is short when the failures in one lead time exceed S. Service level
= P(D_L ≤ S).

* **Mean** of D_L: the forecast (Section 9). **Spread**: the variance-to-mean ratio of an L-week failure count,
  measured at L itself (Pearson statistic on non-overlapping L-week blocks, each pool against its own rate ×
  exposure, pooled over pools). S is the quantile of a negative binomial with that ratio.
* **Pooling**: one stock per model, per capacity, or for the fleet. The ratio measured on pooled counts includes
  whatever makes models fail together.
* Lead time isn't in the data: swept 1-12 weeks."""),
code("""fig("34_spares_provisioning")
sp_ = M["spares"]
display(pd.read_csv("../reports/tables/spares_dispersion.csv").round(2))
display(pd.read_csv("../reports/tables/spares_stock.csv").round(0))
pd.read_csv("../reports/tables/spares_by_model.csv").head(10).round(2)"""),
md("""* **Burstier the longer the wait.** Per model the ratio is 2.0 weekly, 3.2 over 4 weeks and 5.0 over 12; for the
  fleet 13, 40 and 90. Weeks are not independent, and models fail together.
* **4-week lead time, 95 % service:** 463 failures expected, **799 spares** with one stock per model (0.22 % of the
  fleet; Poisson says 644), 734 per capacity, 707 for one fleet stock. If models were independent the fleet stock
  would be 528: pooling removes 27 % of the safety stock, not 81 %.
* Next year's forecast is 6,038 failures against 4,670 this year, so a stock sized on this year's rate starts 23 %
  short."""),
code("""b = pd.read_csv("../reports/tables/spares_backtest.csv")
print(sp_["backtest"]["fit_weeks"], "weeks to set the stock,", sp_["backtest"]["test_weeks"], "to score it; target",
      round(1 - sp_["backtest"]["service"], 3))
for col in ("stockout_share", "stockout_share_outside_cluster"):
    display(b.pivot(index=["pooling", "method"], columns="lead_weeks", values=col).round(3).rename_axis(col, axis=1))"""),
md("""**Backtest** (stock set from data to 31 March, scored on every lead-time window in April-September, target 5 % of
windows short). Per-model stocks: last half-year's rate with Poisson demand 11-30 % short; the forecast with
Poisson 9-17 %; **the forecast with dispersion at the lead time 5-9 %**, and 3-5 % on windows outside the April
cluster. One fleet stock: 15-17 % at 1-4 weeks, none outside the cluster: a fleet-wide shock is what pooling can't
diversify.

Caveats: demand is recorded failures (including proactive pulls); the year-average forecast rate is used though
wear-out demand rises through the year; no prices, so a service level, not a cost optimum; which models are
interchangeable isn't in the data."""),
md("""## 24. Frozen predictions, to be scored out of sample

Every backtest above used data already in hand. `scripts/freeze_predictions.py` writes what the analysis predicts
beyond the last day of data, each with its scoring rule, to `predictions/frozen_2026-09-30.json` (with a checksum;
it refuses to overwrite). `scripts/score_predictions.py` applies the rules when a later quarter is ingested, and
refuses to run if the frozen file has changed."""),
code("""fz = json.load(open("../predictions/frozen_2026-09-30.json"))
P_ = fz["predictions"]
print("data through", fz["data_through"], "| written", fz["written"])
display(pd.DataFrame([{"through": h["through"], **h["fleet"]} for h in P_["failure_forecast"]["horizons"]]).round(0))
display(pd.DataFrame(P_["early_warning_watch_list"]["models"]))
print("watch list: expect about", P_["early_warning_watch_list"]["expected_confirmed"], "of",
      P_["early_warning_watch_list"]["flagged"], "confirmed")
print("alarm catch:", P_["alarm_catch_rate"]["fleet"])
print("pending-sector prevalence:", round(P_["pending_sector_prevalence"]["fleet"], 4))
print("spares stock by lead time (weeks):", P_["spares_stock"]["total_stock"])
for k, v in P_.items():
    print(f"\n{k}: {v['scoring_rule']}")"""),
md("""Two predictions are expected to miss in a known direction: the forecast freezes the fleet, so later retirements
make the count come in somewhat low, and pending-sector prevalence rises as the fleet ages."""),
md("""## 25. A fault tree for data loss

Top-down, where the FMEA is bottom-up. Top event: **customer data lost in a 17+3 group**. `fta.py` expands the tree to
minimal cut sets (MOCUS) and quantifies repairable basic events with unavailability q and occurrence rate w:
frequency of a cut set = ∏q × Σ wᵢ/qᵢ.

* *Whole group lost*: 4 of 20 drives down (q = λW/(1+λW), 7-day rebuild).
* *Stripe lost*: 3 of 20 down AND a pending sector on one of the 17 survivors (q = 0.30, measured in Section 22).
* Undeveloped: shared-instant causes the data can't quantify (enclosure or power event, software, operator, site).
* Correlation: the frequency is averaged over a batch frailty (τ², Section 12) and four cluster weeks (Section 7)."""),
code("""fig("36_fault_tree")
ft_ = M["fault_tree"]
print("minimal cut sets:", ft_["cut_sets"], "=", ft_["cut_sets_whole_group"], "+", ft_["cut_sets_stripe"],
      "| order", ft_["cut_set_order"])
display(pd.read_csv("../reports/tables/fault_tree_frequency.csv"))
display(pd.read_csv("../reports/tables/fault_tree_basic_events.csv"))
print("check against the Markov model:", {k: f"{v:.4g}" for k, v in ft_["check"].items()})
print("common cause:", ft_["common_cause"])
print(f"fleet: one event in {ft_['fleet_years_between_events']:.0f} years; stripe share {ft_['stripe_share_of_top']:.3f}")"""),
md("""* **5,985 minimal cut sets, all of order four.** Top event 2.4 × 10⁻⁶ per group-year, about one in 22 years across
  the fleet's groups; the cut-set arithmetic matches the Markov model within 0.4 % (group) and 1.3 % (stripe).
* **99 % is the stripe branch**: the pending-sector event has Fussell–Vesely 0.995, any one drive 0.15.
* **Common cause.** Correlation multiplies group loss 5.4× and stripe loss 2.5×, equivalent to a beta factor of
  1.5 × 10⁻⁶. A generic β of 1-5 % would predict 3-13 whole-group losses a year in this fleet; batches and clusters
  raise rates together without failing drives at the same instant. Shared-instant causes are the undeveloped branch."""),
md("""## 26. Qualifying a drive model: a sequential demonstration test

Accept a model at λ₀ = 1 % a year, reject at λ₁ = 2 %, α = β = 10 %. `demo.py`: the fixed-length plan (T, c), and
Wald's sequential probability ratio test, which stops when n·ln(λ₁/λ₀) − (λ₁ − λ₀)T crosses ln((1−β)/α) or
ln(β/(1−α)). Failures here are clustered (variance φ = 2.07× the mean, Section 9), so the quasi-likelihood version
divides the log likelihood ratio by φ. The test is replayed on each model's daily failures from 1 October and from
every week after it, and simulated at fixed rates."""),
code("""fig("35_reliability_demonstration")
dm_ = M["demonstration"]
print("fixed plan:", dm_["fixed_plan"])
print("decisions from 1 October:", dm_["decisions_from_start"])
print("over start dates:", json.dumps(dm_["realized"], indent=1))
display(pd.read_csv("../reports/tables/demonstration_simulated.csv").pivot(index="rate", columns="case",
                                                                           values=["accept", "drive_years"]).round(3))
display(pd.read_csv("../reports/tables/demonstration_pilot.csv").round(0))
pd.read_csv("../reports/tables/demonstration_by_model.csv")[["model", "afr", "decision_from_start", "days_from_start",
    "drive_years_from_start", "failures_from_start", "accept_share_quasi", "reject_share_quasi",
    "undecided_share_quasi", "median_drive_years_quasi"]].round(3)"""),
md("""* **Clustering breaks the textbook test:** simulated with φ = 2.07 it rejects a 1 % model 16 % of the time and accepts
  a 2 % model 25 % (design: 10 %). The quasi test restores 9 % and 8 %, and takes about twice as long.
* **Shorter than a fixed test:** about 1,200 drive-years at either design rate against 2,080 (fixed, widened by φ);
  683 at 0.5 %, 299 at 4 %. A 5,000-drive pilot decides a 4 % model in 22 days.
* **Replay:** from 1 October, 14 accepted, 13 rejected, 1 undecided of 28; ST24000NM002H rejected in 18 days,
  WUH722222ALE6L4 accepted in 5. Over 49 start dates the good models are wrongly rejected on 0.8 % and the bad ones
  wrongly accepted on 4.4 %, mostly ST8000NM0055, accepted on a third of starts because its failures came in April.
* **Limits:** a constant rate is assumed and pilots run on young drives, so a pass demonstrates early life only
  (WUH721816ALE6L4 passes and is on the watch list)."""),
md("""## 27. Would burn-in pay?

A burn-in of b days moves the failures of a drive's first b days onto the bench: it catches F(b) and idles b
drive-days, so each failure caught costs b / F(b) idle drive-days, and burn-in pays only if a failure in service
costs more than that. `burnin.py` measures the hazard in fine age bands (exposure counted only while a drive was
observed) and integrates it as piecewise constant."""),
code("""fig("37_burn_in")
bi_ = M["burn_in"]
display(pd.read_csv("../reports/tables/burn_in_hazard.csv").round(4))
print("break-even:", {k: round(v, 4) for k, v in bi_["break_even"].items()})
print("fleet:", {k: round(v, 3) for k, v in bi_["fleet"].items()})
print("all-new group, whole-group loss rate vs settled:", round(bi_["all_new_group_risk_multiplier"], 1))
pd.read_csv("../reports/tables/burn_in_by_model.csv").round(4)"""),
md("""* **The early excess lasts two weeks:** 2.8 % a year in the first 14 days, 1.3 % at 14-30 days, 0.99 % afterwards.
* **Best case 14 days, 39 idle drive-years per failure caught** (21-79); 101 with no early excess. At a fifth of a
  drive's price per idle drive-year (an assumption), a field failure would have to cost about 8 new drives.
* **Fleet:** 1,639 idle drive-years to catch 42 failures (0.9 % of the year's). ST24000NM002H had none in its
  first 30 days.
* **Cheaper control:** an all-new group runs at 60× the settled whole-group loss rate for two weeks; mix new drives
  into existing groups.
* Failures before a drive first reports are unseen; the first week rests on 5 failures."""),
md("""## 28. Failure against retirement

A drive leaves by failing or by being retired. Treating retirement as censoring (Sections 5-6) answers "what share
would fail by age t if none were retired"; the share that actually fails in service is the cumulative incidence,
CIF_k(t) = Σ S(a−) d_k(a) / n(a), the Aalen-Johansen estimator with delayed entry (`comprisk.py`)."""),
code("""fig("38_competing_risks")
cr_ = M["competing_risks"]
print("exits:", cr_["exits"])
display(pd.DataFrame(cr_["by_age"]).T.round(4))
print("1 - KM overstates failure by", round(100 * cr_["km_overstatement_at_max_age"], 2), "points at age",
      cr_["max_age_y"], "| largest model gap", round(100 * cr_["largest_model_gap"], 2), "points")
pd.read_csv("../reports/tables/competing_risks_by_model.csv").round(4)"""),
md("""* **By age 8: 13.0 % failed, 6.8 % retired, 80.2 % in service.** 1 − Kaplan-Meier says 13.6 % failed: 0.6 of a point
  more. Per model the largest gap is 0.3 of a point, so the life models stand.
* **Past 8 years** most drives are retired within a year, so in-service failure levels off near 13 % while the
  Kaplan-Meier curve climbs to 18-19 % by 10 years; fewer than 1,000 drives are observed there.
* The fleet curve joins different models at different ages: it describes the fleet this year, not one drive's life."""),
md("""## 29. What the data would need: a FRACAS specification

Most limits above are missing fields. The pipeline covers failure reporting and analysis (Sections 7 and 19); what
Drive Stats can't show is the corrective-action loop closing. Fields worth recording, each with the result it would
change:

| Field | Limits today | Would unlock |
|---|---|---|
| Reason for removal (failed / pulled on a warning) | "failure" mixes both; date is the maintenance date (Section 7) | true failure dates; monitoring's catch and false-alarm rates measured directly (Section 17) |
| Failure mode and failure-analysis finding | modes inferred from the hazard's shape (Section 5) | competing-risks models; FMEA and fault tree with causes |
| Lot / date code, firmware | batches inferred (Section 12) | direct batch tests, containment |
| Enclosure, slot, erasure-coding group | group composition is a design comparison (Sections 20, 25) | measured common cause |
| Rebuild start and finish | rebuild time swept (Section 13) | MTTR, availability |
| Work-order times | staffing rhythm seen only in counts | response-time distributions |
| Reason for retirement | censoring inferred | censoring by record |
| Scrub results, read-error logs | only read sectors show as pending (Section 22) | latent errors and repair delay |
| Ship date, warranty terms, RMA outcome | warranty clock swept (Section 16) | claims against forecast |
| Burn-in results | early life understated | true early hazard |
| Spares receipts, lead times, substitution rules | lead time swept (Section 23) | stock for the real supply chain |
| Corrective actions with verification | loop closure not visible | before/after on the chart and screen |

A reason-for-removal code alone would settle the largest open question, at the cost of one field on a work order."""),
md("""## Limitations

* One year of data: hazard estimates at ages with few drive-years carry wide intervals, which are shown. Replacement
  optima beyond the oldest observed drive are extrapolations.
* SMART 9 resets make five older models unusable for age analysis; reported, not imputed.
* Batches are inferred from install month and serial prefix; Drive Stats has no lot field. The redundancy model
  assumes rebuild times (swept, not measured) and uses the datasheet error-rate limit, which is an upper bound; the
  pending-sector measurement (Section 22) sees only sectors a drive has already tried to read. The
  importance measures treat drives as independent given their rates, and the group-filling comparison applies this
  year's per-model AFRs to every group of a model. The FMEA's scales are this project's and its severities a judgement; it
  uses the handbook's sample Action Priority table as published.
* Datasheet ratings are family-level and assume the vendor's workload and temperature conditions.
* Drive Stats does not record the manufacturers' SMART thresholds, so the drives' own SMART alarm cannot be scored;
  the alarm limits here are host-side limits on the raw counts.
* Backblaze's "failure" includes removals for predicted failure, and the recorded date is a maintenance-action date.
  Section 7 quantifies the consequences; the evidence favors a proactive sweep for the April 2026 cluster, but only
  maintenance records can confirm it.
* The failure forecast assumes the fleet stays as it is; replacements, retirements and new drives change it.
  Its intervals under-cover at model level even after the dispersion correction.
* The temperature result is observational and limited to the 22–45 °C operating range.
* The replacement-interval economics depend on an assumed Cf/Cp; the sensitivity sweep is part of the result.
* Warranty terms are public family-level terms; a large buyer's contract may differ. The warranty clock's start (ship
  date) is not in the data, so it is swept. Workload counter units are validated by plausibility only.
* The shrunk ratios compare each model with other models at the same ages; at the oldest ages those are a few old
  models, so "1×" there means "as good as the survivors". The early-warning screen covers models with a usable age
  only (not the five with power-on-hour resets) and was scored on six months of flags.
* Drive Stats is a snapshot of drives in service. Drives that leave without failing are censored; that is unbiased only
  if retirement doesn't depend on a drive's own health, which the event study supports but can't prove.
* Monitoring catch rates are upper bounds: some recorded failures may be removals the alarm itself prompted.
* The policy simulation acts on every alarm at once and applies the fleet-wide catch rate and warning times to every
  model (by model the catch rate runs from 13 % to 98 %); its false-alarm correction holds the 6–12-month post-alarm
  hazard constant for up to five years; warning times are capped by the one-year window, and life models are extrapolated up to five years past the
  oldest observed drive."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "notebooks/reliability_analysis.ipynb")
print("wrote notebooks/reliability_analysis.ipynb")

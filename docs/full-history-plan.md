# Full-history rerun: redesign plan

Scope: the 80 models that report in Q3 2026, over their whole history (drive-days 2014-02-08 to 2026-09-30;
data drives from 2015-02-05). 432,696 data drives, 595.9 M drive-days, 22,937 failures.

## What the data look like

| Study year (Oct–Sep) | Drives | Failures | Notes |
|---|---|---|---|
| before Oct 2016 | < 9k | < 60 | too small to estimate anything by itself |
| 2016–17 to 2018–19 | 33k–89k | 200–1,600 | 6–14 models |
| 2019–20 to 2022–23 | 140k–250k | 1,000–3,600 | datacenter column NULL until 2023-07 |
| 2023–24 to 2025–26 | 300k–377k | 3,700–4,400 | 2025–26 is the one-year study |

* Fleet AFR moves a lot between years (calendar years from 2017: about 0.9 % in 2020 to 2.2 % in 2019), so one center line, one trend or one
  "rest of period" baseline over 12 years confounds every comparison with the year it falls in.
* `datacenter` is NULL before 2023-07. These are 10 % of drives but 39 % of failures, so any analysis that uses
  it silently drops most of 2019–2021.
* SMART 241/242 (workload) and 187 (reported uncorrectable) are reported for 43–57 % of drive-days from 2021.
* SMART values on 2019-06-17 are NULL. The file's SMART columns were scrambled across serial numbers. The
  repair is in `history.combine`.
* 525 of 22,937 failed drives go on reporting after their first failure flag (1 in the study year), some
  for years. `prep` now ends each drive's life record at its first failure (167,561 drive-days dropped).
  Before that fix, these failures were dated to the drive's last day, and the workload landmark on the
  study's year came out at 0.71 per doubling instead of the study's 0.95. With the fix it is 0.98.
* Real POH counter rollovers at about 78,170 h (ST8000DM002, ST8000NM0055, ST10000NM0086) and resets
  (ST8000DM005) keep 4 models out of the age-based methods, as in the study.

## Common design

1. **A study-year timeline** (`bbrel/timeline.py`): years run Oct 1 to Sep 30, so the last one is the original
   study year. Analysis origins are each Oct 1 from **2017-10-01** to 2025-10-01: nine years, each with at
   least 33k drives and 200 failures. Earlier data still count toward ages, life models and pooled tables;
   they are never used as a test year.
2. **Out of sample at every origin.** Anything estimated and then scored (forecasts, alarm limits, shrinkage,
   prediction, spares) is fit on data before the origin and scored on the year after it. The result is a
   distribution over nine origins instead of one number.
3. **Local baselines.** Rate comparisons in calendar time (special causes, u-charts, trends) use the same
   study year or the previous one, never the whole history.
4. **The last origin is a regression test.** Where a method is unchanged, the 2025–26 year must reproduce the
   committed one-year study's numbers (AFR by model, u-chart, special-cause windows, campaign table). A test
   compares them with `main`'s `reports/tables`.
5. **The study stays intact.** `main`'s `reports/`, README and frozen predictions are not touched. Results go
   to the `full-history` branch's `reports/`. `predictions/frozen_2026-09-30.json` stays as it is.

## Analysis by analysis

| Analysis | Now | Redesign |
|---|---|---|
| AFR tables, bathtub, KM, Weibull, GLFP, replacement policy, IDEMA, burn-in, competing risks | Pooled over the data | Keep pooled: the long history is what they need. Add an **AFR by study year** table. Extend age grids from 10 to 12.5 y and recheck `CR_MAX_AGE_Y`. Annualize "share of year's failures". |
| Poisson GLM | `C(datacenter)`; NaN rows dropped (39 % of failures) | Main model: manufacturer + age + capacity + **study year**, no datacenter. Sensitivity model with datacenter on 2023-07+. |
| AFR by datacenter, Arrhenius, migration event study, by-datacenter window | Silently restricted to 2023-07+ | Restrict explicitly to 2023-07+ and say so in the tables. |
| Daily and weekly u-charts | One center line and one Laney σ over 12 y | **Phase II by year**: each year's limits come from the previous year. Signals are listed per year. Trend test per year, plus a piecewise fit. |
| Special-cause windows (HOLIDAY, CAMPAIGN) | Hard-coded 2025–26 dates against "rest of period" | Holiday: the same Dec 19–Jan 4 window **in every year**, against its own year (tests whether the shutdown effect recurs). Clusters: **detected** from Phase II weekly signals, not hard-coded; April 2026 becomes one detected window. Rate ratios against the same year. `cluster_rr` for redundancy comes from the detected clusters across years. |
| SMART fingerprint of a cluster | April 2026 only | Run for each detected cluster with enough failures. |
| Weekday effect | Pooled | Pooled, plus a by-year table. |
| Failure forecast backtest | One origin (fit to Mar 2026, score to Sep 2026); "actual" counts drives added after the origin | **Rolling origins** every Apr 1 and Oct 1 from 2018, 6- and 12-month horizons, scored with `oos.frozen_fleet_failures` (fixes the bias). Dispersion from the trailing year. Report error and interval coverage across origins. |
| Forward forecast, warranty next year, policy-sim slots | As of 2026-09-30 | Keep. Dispersion and retirement rates from the trailing year; "failures last year" = the last 12 months. Fit life models once and pass them in (currently refit about 7 times). |
| Spares | One backtest window | Backtest at the same rolling origins, with dispersion from the trailing year. |
| 7-day failure prediction | Train 2015–Jun 2026, test Jul–Sep 2026 | **Yearly rolling test sets** 2019–20 to 2025–26. Train on the trailing 3 years before the gap, choose iterations inside the train window, report PR-AUC and recall at fixed flag rate per year. |
| SMART alarm limits, P-F interval, alarm policy | Limits from all data, scored on all data | Limits from the years **before** each origin, scored on that year. Look-back capped at 365 days so leads stay comparable. `temp_over_peers` falls back to the model-and-day median where datacenter is NULL. |
| CM efficacy | Quarters from the data start; hazard bins to 365 d; false-alarm scale for a 1-year window | Calendar years instead of quarters. Hazard bins to 5 y. False alarms counted over a fixed follow-up, which replaces the scale factor (also in `policy_sim.monitoring_params`). |
| Warranty workload landmark | Anchored on the first day of the data (45 drives); crashed | **Stacked yearly landmarks**: at each origin, workload over the next 90 days, follow-up to the next origin, stratified by model × age × origin. |
| Shrinkage half-split | Fit Oct–Mar, test Apr–Sep | **Year-ahead check**: shrink on years before Y, predict Y, for each Y. |
| Early-warning screen | From month 4 of the data | Starts at 2017-10. Month labels include the year. |
| Batch heterogeneity | Datacenter "?" pools all pre-2023 drives | Cohort = model × install month, plus datacenter only from 2023-07. Vectorize the permutation loop (5,000 × strata in Python). |
| LSE | Pooled | Prevalence by year, using the existing `after`/`through` arguments. |
| Figure text | Hard-coded "Apr–Sep 2026", "April 2026 cluster", etc. | Derived from the timeline. |

## Order of work

Each stage ends with a full run (about 30–40 min) and a commit on `full-history`.

1. **Make it run.** Timeline module, landmark re-anchoring, datacenter handling, label fixes. Regression test
   against `main` on 2025–26.
2. **Calendar time.** Phase II charts, recurring holiday, detected clusters, local baselines, GLM year term.
3. **Rolling backtests.** Forecasts, spares, shrinkage year-ahead check.
4. **Condition monitoring.** Out-of-sample alarm limits by year, CM efficacy, policy-sim false alarms,
   yearly prediction test sets.
5. **Write-up.** A results page for the full history (`reports/FULL_HISTORY.md`) set against the one-year
   study, and a notebook built from the new outputs.

## Stage 2 as built

* **Charts.** Daily and weekly Laney u′-charts are drawn within each study year 2017–18 to 2025–26
  (`spc.yearly_charts`). Within 2025–26 they equal the study's charts on the models kept (checked). Each
  year also carries Phase II limits from the previous year's centre and σz (`center_p2`, `high_p2`, …):
  these flag year-to-year level shifts. Trend and weekday tests per year are in `spc_by_year.csv`.
* **Clusters are detected from the within-year weekly chart, not the Phase II one.** The plan said Phase II;
  in practice the fleet rate steps between years (0.26 to 0.54 per 10k drive-days), so Phase II limits flag
  whole years (24 weeks in 2018–19) instead of month-long clusters. A cluster is a run of weeks above the
  year's own Laney limit, bridging one quiet week, within one study year (`spc.detect_clusters`). In
  2025–26 this finds Apr 6 – May 3 2026 (the study's hand-located window was Apr 7 – May 3).
* **Holiday.** Dec 19 – Jan 4 in every year, each against its own year, then one pooled quasi-Poisson model
  with weekday and year terms, and an F-test of whether the effect differs by year.
* **Uses of the April window** now use all detected clusters: the Weibull and forecast "ex-cluster"
  sensitivities, batch heterogeneity, the redundancy cluster stress (pooled rate ratio for the mean cluster
  weeks per year), and the importance base case. The one-origin forecast and spares backtests use the last
  year's clusters until stage 3 replaces them.
* **Cluster causes.** The SMART fingerprint runs for each cluster with at least 50 failures, against the
  other failures of its year; the by-datacenter split for clusters from 2023-07 on.
* **The study's windows** (Dec 19 – Jan 4 2025–26 and Apr 7 – May 3 2026) are still evaluated, as
  `study_holiday` and `study_campaign` rows, and checked against the study's method.
* Renamed outputs: `cluster_by_model.csv` (was `campaign_by_model.csv`), `cluster_fingerprint.csv`
  (`april_fingerprint.csv`), `cluster_by_datacenter.csv` (`campaign_by_datacenter.csv`); `*_ex_campaign` and
  `*_ex_april` columns and keys are now `*_ex_clusters`. `scripts/build_notebook.py` still reads the old
  names; it is rebuilt in stage 5.

## Stage 3 as built

* **Forecast.** `forecast.rolling_backtest`: an ex-ante forecast frozen the day before every Apr 1 and Oct 1
  from 2018, life models fit on the history to the freeze, dispersion from the trailing year, scored at 6 and
  12 months on the drives in service at the freeze (`oos.frozen_fleet_failures`). Results in
  `forecast_rolling_backtest.csv` (one row per origin and horizon) and `forecast_rolling_by_model.csv`. The
  one-origin backtest is kept as the last 6-month origin, its ex-ante "actual" now also on the frozen fleet.
* **Dates from the data.** `BACKTEST` and `FORWARD` are set from the last day of the data.
* **One forward fit.** The forward life models are fit once and passed to the forecast, warranty and policy
  simulation (they were refit about seven times).
* **Spares.** `spares_rolling`: at each 6-month origin, stock from that origin's forecast (Poisson, or with the
  trailing year's dispersion at the lead time) or the trailing half-year's rate, scored on every lead-time
  window of the next 6 months; windows touching a detected cluster are also scored separately.
* **Shrinkage.** `shrinkage.year_ahead_check`: shrink on all months before each study year, predict the year.
  The half-split check now runs inside the last study year, as in the study.
* **Early-warning screen** starts at 2017-10; month labels carry the year.
* New figure 39 (`39_rolling_backtests`).

## Stage 4 as built

* **Life records.** `alarms.build`, `alarms.build_policy`, `policy_sim.monitoring_params` and the LSE queries
  drop drive-days after a drive's first failure (525 drives report after it).
* **Alarm limits out of sample.** `alarms.score_by_year`: each study year's YELLOW / RED limits from the
  drive-days before it, scored on that year (`smart_alarm_scores_by_year.csv`). Lead times count the first
  alarm within 365 days of the failure (`LEAD_CAP`), in-sample scores too.
* **Peer temperature.** Where datacenter is NULL, `temp_over_peers_5` compares with the same model's median
  that day.
* **CM efficacy.** Catch by study year instead of quarter; post-alarm hazard bins to 5 years.
* **False alarms over a fixed follow-up.** With a long history `monitoring_params(follow_up_d=365)`: a catch is
  a failure whose first alarm came within a year; a false alarm is a first alarm with no failure within a year,
  counted only where that year is in the data. The study's scale factor is kept as the sensitivity run.
* **Prediction by year.** `predict.yearly_eval` on `features_all.parquet` (every drive-day at a 1 % negative
  rate, rows after the first failure left out): one test year at a time from 2019–20, trained on the three
  years before it with an 8-day gap, iterations chosen on the last four train weeks. `prediction_by_year.csv`
  and figure 40. The study's single Jul–Sep 2026 split is still run.
* Not done: LSE prevalence by year, and vectorizing the batch-timing permutation test.

## Stage 5 as built

* `reports/FULL_HISTORY.md`: the results set against the one-year study, what changed and what held, the fixes
  made along the way, and the limitations.
* `scripts/build_full_history_notebook.py` writes `notebooks/full_history.ipynb`, which re-derives the
  calendar-time results live from `data/processed` and reads the rest from `reports/`. The study's README,
  notebook and `scripts/build_notebook.py` are left as they are on `main` (the builder still reads the
  one-year names).
* Figures 12 and 39: label and tick layout fixed.

## Stage 6 as built: additions the long history makes possible

* **Data.** `prep` no longer reads a power-on-hours rollover as a reset. A drop from at least 70,000 h to under
  1,000 h the next day is a wrap: ST8000DM002, ST8000NM0055, ST10000NM0086 and ST8000DM005 wrap at about
  78,156 h. Age is anchored at the first reading and advanced by calendar time. No drive of these models first
  appears after its wrap, so nothing else needs unwrapping. 21,511 drives wrapped, and the four models return
  to the age-based methods. The canonical model name now also strips "WDC  " (two spaces, 2020–22) and
  "Hitachi ". The first had cut the early history of about 11,000 WUH721414ALE6L4 and WUH721816ALE6L0 drives
  from the current-models build.
* **Brand at the level of drive models** (`bbrel.apc`, figure 41):
  * the GLM's manufacturer ratios with errors clustered by drive model;
  * a GLM with one rate per model plus age band and study year;
  * a Paule–Mandel random-effects meta-regression of the model rates on manufacturer, with and without the
    model's vintage (first year in the fleet).
* **Age, calendar year and model** (`apc.decompose_years`): each year's AFR against what its age and model mix
  predicts with the year effect held at 2025–26. The model is the "cohort", which avoids the exact
  age + period = install-cohort collinearity, but a linear trend shared between vintage and the year effects is
  still only weakly identified. Read the year effects' shape, not their slope.
* **Calibrated forecast intervals** (`forecast.calibrated_intervals`, figure 42). Each rolling forecast's 90 %
  interval is widened by the log errors of the forecasts of the same horizon already scored at its freeze.
  Nothing from after the freeze is used, and at least three earlier errors are needed. Bias correction and
  trailing windows were tried and are reported, but neither helped.
* **Real-time cluster detection** (`spc.prospective_cusum`, figure 43). This is a Poisson CUSUM on weekly
  fleet counts:
  * the baseline is the 52 weeks ending 4 weeks before each week, leaving out weeks in alarm;
  * the score is scaled by the baseline's overdispersion;
  * rate ratio 2, h = 3, with a grid of both in `cusum_grid.csv`.

  It is scored against the retrospective clusters for detection and delay, and episodes touching no cluster
  count as false alarms.
* **Informative retirement** (`bbrel.retire`). Retirements are drives that leave with no failure, more than 30
  days before the data ends. Their rate is modelled on alarm status (the policy's high-severity rule) with
  model, year and age terms. The failures hidden by retirement are estimated as the alarmed retirements above
  the unalarmed rate, times the alarmed hazard over a year.
* **Prediction drift** (`predict.drift_eval`, logistic and the rule):
  * training on all earlier years against the last three;
  * 30- and 90-day horizons (`predict.relabel` keeps the sampling weights valid);
  * test drives of models in the fleet under 12 months.
* **Survivorship** (`scripts/survivorship.py`). This needs an all-models build in `data/processed_all`. It
  reruns the brand GLM, the model-level brand checks, the Weibull regimes and the workload trend there, and
  lists the retired models.
* **Loose ends:**
  * LSE prevalence by study year (`lse.by_study_year`);
  * the batch-timing permutation test shuffles within strata with one `lexsort` per permutation;
  * `check_against_study.py` defaults to `data/processed_study`;
  * a README pointer;
  * `freeze_predictions.py` writes a second frozen set, `frozen_2026-09-30_full_history.json`, with the
    calibrated intervals.
* **Batch placement** already used the full-history τ² (0.38) since stage 1. The write-up now says what that
  changes.

## Merge into main

After stage 6 the branch was merged into `main` (2026-12-21). The one-year study's commit is tagged
`study-2025-26`; `check_against_study.py` and the notebook builder read the study from that tag. Earlier
mentions of `main` in this document mean the study as it stood at the tag.

## Open choices

* **Write-up.** The README and the notebook narrative are written about one year, and much of their text
  quotes numbers. Planned: leave them for the study and write a new full-history results page. Rewriting the
  README itself is possible but is the largest single piece of work.
* **The four rollover models.** Done in stage 6.
* **Origins.** Oct 1 yearly from 2017 (nine years). Starting in 2018 gives eight larger years. Half-yearly
  origins double the backtest sample for forecasts and spares only.

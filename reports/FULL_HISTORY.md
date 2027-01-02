# Full history: the reliability study rerun on 2015 – Sep 2026

The one-year study (tag `study-2025-26`, which was `main` until this rerun was merged) analyses Backblaze Drive
Stats for Oct 2025 – Sep 2026. This rerun applies the same pipeline over the whole public history, for the drive models still reporting in the Q3 2026 file. Every
method whose result depended on a single year was redesigned to use many years. This page sets the results
against the one-year study and says which conclusions held.

**Scope.** 80 models report in Q3 2026; 49 are data drives. Their history covers 432,708 drives, 596.0 million
drive-days and 22,953 failures, from 2015-02-05 to 2026-09-30. The one-year study had 378,409 drives and 4,670
failures. The fleet was small before Oct 2016 (under 9,000 drives), so that period counts toward life models
and pooled tables but is never a test year. Test years run Oct–Sep, from 2017–18 to 2025–26.

**The one-year study is the regression test.** The 2025–26 slice of this run must reproduce the study. This
holds exactly for fleet and per-model drive-days and failures, and for the daily and weekly control charts. The
study's own holiday and April windows, recomputed by its method, also match. Two study models are absent
because they were retired before Q3 2026: HMS5C4040ALE640 and HMS5C4040BLE640, with 34,965 drive-days and 1
failure together. `scripts/check_against_study.py` runs these checks against the tag `study-2025-26`.

## What the longer history changed

| Question | One-year study | Full history |
|---|---|---|
| Fleet AFR | 1.36 % (1.32–1.40) | 1.41 % (1.39–1.42); by year from 0.96 % (2020–21) to 1.95 % (2018–19) |
| Does manufacturer matter, adjusted for age, capacity and year? | No: every rate ratio's interval includes 1 | WDC fails at 0.57× Toshiba's rate (0.43–0.76), and that holds with errors clustered by drive model (0.37–0.88), but not when each model is left out in turn (0.27–1.20). HGST and Seagate do not differ from Toshiba. See "Brand, model and vintage" below |
| Weibull regime by model | 8 wear-out, 8 constant, 3 infant mortality, 1 not identifiable | 19 wear-out, 4 constant, 5 infant mortality. Of the 19, 14 still wear out with the quarter as the unit of evidence and 12 with the install quarter |
| Hazard by age | About 1 % to 1.5 y, a dip to 0.5–0.6 % at 2–3 y, 1.0–1.5 % at 3–6 y, 4.5 % at 6.5–7.5 y | 0.8–1.1 % to 2.5 y, then a steady rise: 1.5 % at 3, 2.2 % at 5, 3.7 % at 6.5 y; 1.8–2.6 % past 8 y (survivors); the dip is gone |
| Does heavier workload raise failure rate? | 0.95× per doubling of workload, no effect | 1.13× per doubling (1.08–1.17), 9 stacked yearly landmarks, 15 models, 12,248 failures |
| Batch heterogeneity (install cohorts, τ²) | 0.16 | 0.49: 22 of 23 models show significant cohort effects |
| Temperature (activation energy) | −0.02 eV (−0.29 to 0.26) | −0.06 eV (−0.16 to 0.04): still no acceleration in the fleet's range; curvature is significant (p = 0.0006) |

The manufacturer and workload findings are the two conclusions that changed. In one year the intervals were
too wide to see either effect. Over twelve years workload is clearly away from 1. Only WDC stands apart among the
manufacturers, and with so few WDC models the evidence for it is closer to five data points than to 100,000 drives.
It could be chance (next section).

The regime shift in the Weibull table is a consequence of age coverage. The one-year study saw each drive for
at most a year of its life, so a model's shape was identified from a narrow age window. With up to eight years
per model, more than twice as many models show wear-out. The four models with rolling-over power-on counters
are back in (see "What was fixed"), and all three with enough failures wear out.

![Hazard by age](figures/02_bathtub_hazard_by_age.png)

## Brand, model and vintage

Drives of one model share a design, firmware and usually purchase batches. So a brand comparison has about as
many independent units as the brand has models: 16 Seagate, 9 Toshiba, 5 HGST and 5 WDC models with at least
10 failures. Treating each drive-year as independent, as the GLM above does, overstates the precision.

| Rate ratio vs Toshiba | GLM, quasi-Poisson | GLM, errors clustered by model | Random-effects meta-regression of model rates | Meta-regression with vintage |
|---|---|---|---|---|
| HGST | 1.05 (0.82–1.34) | 1.05 (0.50–2.18) | 0.78 (0.38–1.60) | 0.98 (0.47–2.03) |
| Seagate | 1.13 (0.94–1.36) | 1.13 (0.59–2.17) | 1.27 (0.73–2.22) | 1.47 (0.85–2.56) |
| WDC | 0.57 (0.45–0.73) | 0.57 (0.37–0.88) | 0.60 (0.29–1.21) | 0.53 (0.27–1.06) |
| per year later the model entered the fleet | | | | 1.10 (1.00–1.22) |

- **The spread between models of one brand is large.** τ² between models is 0.34: one standard deviation is
  a factor of 1.8 either way. That spread is bigger than any brand difference.
- **WDC's advantage holds with clustered errors** (p = 0.011), which are known to be too narrow with this few models. Leaving
  out one model at a time (a jackknife) gives 0.27–1.20, p = 0.14. In the meta-regression, which weighs each model
  equally rather than by its drive count, it points the same way but could be chance, both
  without vintage (0.60, 0.29–1.21) and with it (0.53, 0.27–1.06).
- **Newer generations may fail more, at the same age and in the same year, but it could be chance.** A model that
  entered the fleet a year later fails 1.10× as often (1.00–1.22, p = 0.057). Brand and vintage are
  confounded: Seagate's models skew older, so vintage raises its ratio from 1.27 to 1.47.

The one-year advice "buy by model, not by brand" still stands, now with a reason. Model-to-model differences
are larger than brand differences. WDC's lower rate is the one brand effect that shows up at all, and it is not
clear of chance once the number of models is taken seriously.

**Where the year-to-year swings come from.** A GLM with one rate per model, plus age band and study year,
splits each year's AFR into two parts: what the fleet's age and model mix predicts, and a calendar-year effect
on top. In `afr_year_decomposition.csv` (years from 2016–17 on, with at least 10,000 drive-years):
- the mix alone predicts a rise, from 0.46 % in 2016–17 to 1.34 % in 2025–26, with a dip in 2020–22. The
  observed rate has no clear trend of its own (+1.6 % a year, p = 0.53), so the data don't show that aging drove a rise;
- the observed swings are calendar years. 2018–19 runs at 1.8× its mix prediction (1.21–2.72), and 2021–24 at
  1.5–1.6×. Both rise above the mix line and fall back, and the mix and year effects are negatively correlated
  (−0.65);
- the model is the "cohort" here, which avoids the exact age + period = install-year collinearity. A linear
  trend shared by vintage and the year effects is still only weakly identified, so read the year effects'
  shape, not their slope.

![Brand, model and years](figures/41_model_level_and_years.png)

**Survivorship.** `scripts/survivorship.py` reruns the brand, wear-out and workload results on every data
drive model, without the Q3 2026 filter (`data/processed_all`: 501,254 drives, 72 models, 29,866 failures).
The 23 retired models add 6,913 failures. 5,782 of those are one model, ST4000DM000 (2.6 % AFR), whose
power-on counters reset too often to give ages, so the age-adjusted results cannot see it.

| | Current models | All models |
|---|---|---|
| Fleet AFR, all years | 1.41 % | 1.47 % |
| WDC vs Toshiba, clustered by model | 0.57 (0.37–0.88) | 0.59 (0.40–0.87) |
| HGST vs Toshiba, clustered by model | 1.05 (0.50–2.18) | 0.67 (0.29–1.54) |
| Seagate vs Toshiba, clustered by model | 1.13 (0.59–2.17) | 1.10 (0.58–2.06) |
| Vintage, per year later | 1.10 (1.00–1.22) | 1.07 (0.99–1.17) |
| Weibull regimes | 19 of 28 wear-out | 20 of 35 wear-out, 11 infant mortality |
| Workload, per doubling | 1.13 (1.08–1.17) | 1.13 (1.09–1.17) |

WDC, vintage and workload do not depend on the filter, though vintage could be chance in both. HGST does:
its retired 4 TB models were very reliable
(0.40–0.56 % AFR), and with them HGST drops to 0.67×, though not significantly once models are the unit. The
six extra infant-mortality fits are all retired models, and five of them had drives of nearly 9 years or more, so a
short record doesn't explain them.

## Calendar time: control charts, holiday and clusters

One centre line over twelve years hides everything: the fleet's rate moves from year to year. The charts are now
drawn **within each study year** (in 2025–26 they are exactly the study's charts). Each year is also checked
against the **previous year's limits** (Phase II). Against the previous year, 5 of 9 years shift by four or more
weeks. Five years have a significant within-year trend. See `spc_by_year.csv`.

**The holiday dip recurs.** The study found failures recorded at 0.17× the normal rate over Dec 19 2025 – Jan 4 2026.
Tested in every year, the window is below 1 in 8 of 9 years, and significantly below in 5. The pooled ratio is
0.55× (0.48–0.62). The size varies between years (F-test p = 2e-9): 2025–26 was the deepest by far.

**Failure clusters are a regular event, not an April 2026 anomaly.** Clusters are now detected from each year's
weekly chart: runs of weeks above the year's Laney limit, with one quiet week allowed. Eight are found, in six of
the nine years. The detection finds Apr 6 – May 3 2026, against the study's hand-located Apr 7 – May 3. Three are
long:

| Cluster | Weeks | Failures | Rate ratio vs its year |
|---|---|---|---|
| Oct – Nov 2019 | 7 | 314 | 2.81 (2.38–3.32) |
| Mar – May 2023 | 7 | 777 | 2.15 (1.91–2.42) |
| Apr – May 2026 | 4 | 690 | 2.08 (1.81–2.38) |

The other five each last one week. Pooled, clusters run at 2.10× (1.97–2.25) their year's rate, for 2.6 weeks a
year on average. The redundancy model now takes its cluster stress from these: the study assumed 2.09× for 4
weeks. Because clusters are selected for being high, treat that ratio as a stress value, not an estimate.

**Not every cluster looks like April 2026.** The study read April 2026 as a replacement sweep. Those failures
carried older media warnings and were less often silent, as a technician pulling flagged drives would produce.
The 2026 cluster still shows that signature against the rest of its year:
- silent: odds ratio 0.59 (0.45–0.78);
- above the RED limit: 1.63 (1.29–2.05);
- warning 90 or more days old: 1.48 (1.14–1.92).

The 2019 cluster shows the opposite. Warnings were *younger* than usual (odds ratio 0.42, 0.29–0.60), and
failures may have been more often silent (1.34, 0.95–1.88). That is the pattern of an acute stressor, not a sweep. The
2023 cluster is in between. See `cluster_fingerprint.csv` and figure 16.

![Special causes](figures/12_special_causes.png)

**Could the clusters have been seen as they happened?** The clusters above are found once the year is over.
A live monitor gets only the weeks so far. The test here is a Poisson CUSUM on weekly fleet failures, replayed
week by week from Oct 2017:
- each week's expected count comes from the trailing 52 weeks, ending 4 weeks earlier, leaving out weeks
  already in alarm;
- the score is scaled by that baseline's overdispersion;
- it is tuned to a doubling (rate ratio 2) with threshold h = 3.

It flags **all 8 clusters, each in its first week** (median delay 6 days, measured to the end of the first
cluster week). It also raises 11 alarm episodes away from any cluster, 1.2 a year. Most of those fall in
2018–19, when the whole year ran at 1.8× its mix prediction. A trailing baseline reads a level shift as an
alarm until the baseline catches up. A higher threshold trades detection for quiet: at h = 6, 7 of 8 clusters
are caught and 0.7 false episodes a year remain (`cusum_grid.csv`).

![Prospective CUSUM](figures/43_prospective_cusum.png)

## Backtests at every origin

The study scored each forecast once. Here every forecast is remade at each origin and scored on what followed.

**Failure forecast (Meeker ch. 15).** A forecast is frozen the day before every Apr 1 and Oct 1 from 2018, and
scored on the drives in service at the freeze. That scoring removes a bias in the study's backtest, which counted
failures of drives added after the freeze:

| Horizon | Origins | Median actual / forecast | Inside the 90 % interval | Mean absolute error |
|---|---|---|---|---|
| 6 months | 17 | 1.02 | 7 of 17 | 25 % |
| 12 months | 16 | 1.18 | 1 of 16 | 33 % |

The point forecast is unbiased at six months. Its interval, though, is far too narrow, because the fleet's rate
moves between years (from 0.47× to 2.1× of forecast). The study's single backtest fell inside its interval, so
it could not show this.

**Against simple forecasts.** Three simple forecasts were scored at the same origins: last quarter's failure rate
carried forward, last year's rate carried forward, and the datasheet rating. Drive model by drive model, the
life-model forecast had the lower error at this many origins:

| Horizon | Than last quarter's rate | Than last year's rate | Than the datasheet rating |
|---|---|---|---|
| 6 months | 5 of 17 | 4 of 17 | 17 of 17 |
| 12 months | 5 of 16 | 1 of 16 | 16 of 16 |

So on the count itself, the life models usually lose to a recent rate. Their median error is
36 % of a model's failures at six months against 30–31 % for the recent rates, and 38 % at twelve against 34–36 %.
They beat the datasheet rating at every origin. For a count alone, last year's rate is the better place to start.
The life models are kept for what a rate can't say: when a model will wear out, and when to replace it. The
frozen forecasts are scored beside the same three ([how](../docs/live-forecasts.md)).

**Calibrated intervals.** Each forecast's interval is widened by the errors of the forecasts of the same
horizon already scored at its freeze, so no later data is used. The sd of log(actual / forecast) is 0.34 at 6
months and 0.40 at 12:

| Horizon | Origins with 3+ earlier errors | Model's own 90 % covers | Calibrated 90 % covers | Calibrated width |
|---|---|---|---|---|
| 6 months | 14 | 43 % | 93 % | ±70 % of the forecast |
| 12 months | 12 | 8 % | 92 % | ±90 % of the forecast |

Correcting for the mean error, or using only the last 4 or 8 errors, did not help: the bias does not carry from
one origin to the next, and the 4-error window under-covers (79–83 %). An honest 90 % interval for next year's
failures is wide:

- **Forecast:** 5,522 failures for Oct 2026 – Sep 2027. The model's own interval is 5,028–6,023; the
  calibrated one is **2,840–10,730**.
- **Last year's actual:** 4,669 failures.

Planning figures that take the forecast's interval (spares, the warranty reserve) should use the calibrated
range, or plan on the forecast plus a review when the year's rate becomes clear. A second frozen set of
predictions, `predictions/frozen_2026-09-30_full_history.json`, records both intervals for scoring once Q4 2026
data is out. It keeps the numbers it was frozen with (5,621 failures, calibrated 2,890–10,940).
The one-year study's frozen set is unchanged.

![Calibrated forecast](figures/42_calibrated_forecast.png)

**Spares.** Stock was set at each origin and scored on the next six months, at 95 % service with a 4-week lead:

| Stock set from | Mean share of windows short (target 5 %) |
|---|---|
| The forecast plus the dispersion measured at the lead time | 8.5 % |
| The forecast alone (Poisson) | 12.6 % |
| Last half-year's rate | 15.9 % |

The study's method stays the best of the three. It reached the 5 % target at only 5 of 17 origins, though.
Year-to-year shifts are larger than a one-year dispersion estimate captures.

**Shrunk model ratios.** The ratios were fit on all years before each study year and scored on that year. The
shrunk ratio beat the raw ratio in 8 of 9 years. On small models it beat the raw ratio by a wide margin (mean
absolute error 8 vs 26 failures), but the first two years, with only five and nine age-usable models, make up
most of that gap. Against "every model is average" (10) it won in 6 of 9 years, not in the last three.

![Rolling backtests](figures/39_rolling_backtests.png)

## Condition monitoring, scored out of sample

**SMART alarm limits.** Each year's per-model limits are set from the years before it, then scored on that year.
Recall at 30 days runs 0.59–0.79 (YELLOW), rising as more models get their own limits. In the latest year, most
models still have a YELLOW limit of zero, so YELLOW means any media error. Lift over the base rate is 11–29×.
Lead times count only alarms within a year of the failure. The median lead lengthens from 38 days (2018–19) to
294 days (2025–26). Alarms persist for long stretches on drives that keep running.

**Monitoring efficacy.** The study measured catch, lead and false alarms inside a one-year window. Those numbers
are now tied to a fixed one-year follow-up:
- a catch is a failure whose first alarm came at most a year before it;
- a false alarm is a first alarm with no failure in the following year.

On that basis catch is 0.50 (study: 0.76), median lead is 61 days, and the false-alarm rate is 0.012 per
drive-year (study: 0.045). These are for the rule in use, without growth in reallocated sectors; the study's rule
included it. In the policy simulation with these inputs:
- monitoring is the cheapest policy at a failure-to-planned cost ratio of 3 and 5, and breaks even at about 2.4;
- at 10, "later age + monitoring" costs slightly less (61.2 % of the run-to-failure cost, against 61.6 % for monitoring);
- age replacement plus monitoring is cheapest at 20. In the study, "later age + monitoring" was cheapest from
  10 on.

The savings are smaller than in the study: 39 % instead of 55 % at a ratio of 10. With growth added to the rule, catch is
0.51, false alarms nearly double to 0.021 per drive-year, and the cost at 10 rises to 67 % (`scripts/rule_in_use.py`,
figure 96).

![The policy simulation with and without growth in the alarm rule](figures/96_rule_in_use.png)

Across all failures, catch by study year rises from 0.36 (2016–17) to about 0.78–0.80 from 2022–23. The silent
share is 27 % over the history.

**7-day failure prediction.** The model was trained on the three years before each test year and tested on that
year, for seven test years (2019–20 to 2025–26):
- **Logistic regression beats gradient boosting in all seven years.** Median PR-AUC is 0.057 against 0.041, and
  prevalence is 0.0002. The study saw the same order in its single split (0.039 vs 0.034).
- **That order comes from the training weights, not from the models** (`scripts/training_weights.py`, figure 97). Training
  keeps 1 % of healthy days and counted each 100 times. Under those weights boosting's search for the number of trees
  settled on one or two in three of the seven years. Trained without them, and scored with them as before, boosting leads
  in 5 of 7 years (median 0.072). Against logistic regression also trained without them it leads in 5, clearly in 3, and
  trails clearly in 2021–22. At the same number of flags it catches more failing drives in all 7.
- **The scores are a ranking, not probabilities.** The published logistic model expected 2.2× the failure days that came in
  2025–26, and 5.3× among its top 0.05 % of scores. Dropping the weights doesn't cure that: logistic regression without them
  expected 5.5×, and boosting without them 1.9×.
- **Both are 13–38× the SMART rule of thumb** on PR-AUC.
- **At the rule's flag rate, gradient boosting catches slightly fewer failures than the rule.** Median recall is
  0.69 against 0.74. The rule's strength is recall at a high flag rate (8.8 % of drive-days), not ranking.

- **Training on every earlier year does not help.** It beat the three-year window in 2 of 7 years (median
  PR-AUC 0.053 against 0.057). Older SMART behaviour is not more of the same evidence.
- **Longer horizons are easier to rank, but the gain over chance shrinks.** Median PR-AUC is 0.057 at 7 days,
  0.107 at 30 and 0.133 at 90. Lift over prevalence falls from 223× to 95× and 37×, and ROC-AUC from 0.84 to
  0.78.
- **On models new to the fleet** (under 12 months), the model's ranking degrades. ROC-AUC falls to 0.39–0.57
  in 2024–25 and 2025–26, against 0.89–0.90 for established models, while PR-AUC is noisy (6–17 models a year).
  Retrain or fall back to the SMART rule for a model's first year.

![Prediction by year](figures/40_prediction_by_year.png)

![The same contest without training weights](figures/97_training_weights.png)

**Are drives retired because they look sick?** If operators pull drives with media warnings, the failures
those drives would have had never appear, and AFR and alarm recall are biased low. A drive is counted as
retired when it leaves with no failure, more than 30 days before the data ends. From the high-severity alarm
(pending or offline sectors, or reported uncorrectables) onward:
- alarmed drives are retired at 0.040 per drive-year, unalarmed at 0.025;
- net of model, study year and age, the ratio is 1.14 (0.13–10.0). Retirements come in whole-model
  decommissions (dispersion 2,000), so the interval is wide;
- the excess retirements of alarmed drives, times their one-year failure risk, come to about 170 hidden
  failures over nine years: 0.8 % of the observed count. No year exceeds 2.6 %.

So retirement here is not a disguised failure channel, and the AFR and alarm results stand.

**Pending sectors by year.** The share of drive-days with a pending sector rises from 0.23 % in 2017–18 to
2.1 % in 2025–26. New episodes run from 0.8 to 3.8 per 100 drive-years, rising with the fleet's age
(`lse_by_year.csv`). The one-year study's prevalence was the highest yet, so a rebuild meets more unreadable
sectors now than the history's average (1.26 %) suggests.

**Batch placement.** With τ² at 0.49 instead of the study's 0.16, how drives are spread over erasure-coded
groups matters more. For 17+3 groups, against groups mixing models and batches:
- one model per group (batches mixed) loses data 5.7× as often;
- one model and one batch per group, 40× as often (study: 11× and 24×).

Spreading batches is now worth 7× on its own, more than spreading models; in the study it was worth 2.2×.
Same-batch failures also bunch in time: 1.3 % more same-cohort failure pairs within 14 days than an age-matched
shuffle gives (p = 0.016).

## What was fixed along the way

- **Records after a failure.** 525 failed drives keep reporting after their first failure flag; one did in the
  study year. `prep` now ends each drive's life record at its first failure. The alarm, monitoring, LSE and
  prediction queries drop the later days too. Before the fix, the workload landmark on 2025–26 read 0.71
  instead of the study's 0.95.
- **A scrambled SMART day.** On 2019-06-17, 93.5 % of drives report power-on hours that disagree with both
  neighbouring days by more than 48 h. SMART is set to NULL for that day. Otherwise it marks 24 models'
  age counters unreliable.
- **Power-on-hour rollovers.** ST8000DM002, ST8000NM0055, ST10000NM0086 and ST8000DM005 wrap their counters
  at about 78,156 h (8.9 years). `prep` read the wrap as a reset and left the four models out of every age
  method. A drop from 70,000+ h to under 1,000 h is now a wrap, not a reset (21,511 drives), and ages run on
  by calendar time, as they always did.
- **New drives with no reading on their first day.** Age is counted back from the first power-on reading, so these
  drives came out a few hours below zero and were left out of every age method; up to a day below zero now counts
  as new.
- **Days logged with an impossible capacity.** On some days Backblaze logged a capacity of -1. The study keeps drives of
  4 TB or more, so it dropped those days: 129,020 drive-days and 16 failures over all drives. It now reads files
  written by a separate [data pipeline](https://github.com/toddtakala/backblaze-drive-data-engineering), which gives
  each model its usual capacity. Building the files with this repository's own code still drops those days, so its
  counts come out slightly lower.
- **A model spelled with two spaces.** "WDC  WUH721414ALE6L4" and "WDC  WUH721816ALE6L0" in 2020–22 did not
  match their one-space spelling. That cut 120,000 drive-days and a failure from the current-models build.
  "Hitachi " is stripped as well.
- **Datacenter is reported only from 2023-07-01.** The datacenter tables, the datacenter GLM, the migration
  event study and the Arrhenius fit say so, instead of silently dropping earlier exposure.
- **The study's time windows are now derived from the data:** "this year", the backtest and forward dates, and
  every figure label.

## Limitations

- **Survivorship.** The main results use only models still reporting in Q3 2026. The all-models rerun leaves
  WDC, vintage and workload unchanged and moves HGST. Wear-out models go from 19 of 28 to 20 of 35, and early-failure
  models from 5 to 11. It cannot test the largest retired model,
  ST4000DM000, because its ages are unusable.
- **The calibrated forecast interval** rests on 12–16 earlier errors, all from one fleet's history. Its
  coverage is a backtest, not a guarantee.
- **The CUSUM is scored against clusters found by another method**, so "false alarms" include real level
  shifts the within-year charts absorb.
- **SMART 241/242 (workload) are reported for only 43–57 % of drive-days**, even from 2021 on. The workload
  result rests on 15 models.

## Reproduce

```
conda env create -f environment.yml && conda activate bbrel
bash scripts/download_history.sh                # every quarterly zip from 2013, into data/raw
python -m bbrel.history                         # each archive into verified Parquet under data/history
python -m bbrel.history --combine --models-from data_Q3_2026
python -m bbrel.prep
BBREL_DUCKDB_MEMORY=64GB python scripts/run_all.py   # about 22 minutes
python scripts/check_against_study.py           # the 2025-26 slice against the study (tag study-2025-26)
# survivorship: every model, no Q3 2026 filter
python -m bbrel.history --combine data/processed_all/drive_days.parquet
python -m bbrel.prep --daily data/processed_all/drive_days.parquet --out data/processed_all
python scripts/survivorship.py
```

`docs/full-history-plan.md` records the design and every change, stage by stage. Figures and tables are in
`reports/figures` and `reports/tables`; headline numbers are in `reports/metrics.json`. The full-history
notebook (`notebooks/full_history.ipynb`) is built by `scripts/build_full_history_notebook.py`.

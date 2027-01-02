# Hard-drive reliability engineering on 596 million drive-days

[![tests](https://github.com/toddtakala/backblaze-drive-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/toddtakala/backblaze-drive-analysis/actions/workflows/tests.yml)

How long do hard drives last, which ones fail early, and what should a fleet owner do about it? This repository answers
those questions with public data from Backblaze, using survival analysis, statistical process control, machine
learning and maintenance simulation.

- **Read the results:** [the illustrated report](https://toddtakala.derkooh.com/projects/backblaze-reliability/), the [full-history results](reports/FULL_HISTORY.md), or the
  [one-year notebook](notebooks/reliability_analysis.ipynb)
- **Check the forecasts:** [the scoreboard](predictions/SCOREBOARD.md) lists failure forecasts frozen before the data
  was published, next to simple baselines
- **Go deeper:** [survival models](docs/survival-model.md), [deep learning on SMART
  sequences](docs/sequence-model.md), [replacement policy](docs/risk-policy.md) and
  [drive location](docs/location.md)

**Run the tests** (Python 3.12, no data download needed):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest tests
```

A reliability-engineering analysis of **Backblaze Drive Stats** from February 2015 to September 2026, for the drive
models still in service: **432,708 hard drives, 49 models, 596.0 million drive-days, 22,953 failures.**

**Which drives fail, what warns you first, and when is it worth replacing one?** In short:

* About 1.4 drives in 100 fail in a year of service. The rate is about 1 in 100 until age 2.5 and 3.7 by age 6.5.
* The drive model matters more than the brand.
* A SMART warning is worth acting on when an unplanned failure costs more than about 2.4 planned swaps.
* About a quarter of failures give no warning, so spare copies of the data and fast rebuilds still matter.
* Next year's failures can be forecast only roughly: last year's rate has been a better guide than the life models.

What to do about it is in the [action plan](https://toddtakala.derkooh.com/projects/backblaze-reliability/action-plan.html). Terms are defined in the [glossary](docs/glossary.md).

The work was done in two passes:

1. **The full history** (2015 – Sep 2026). Its findings come first, and they are the ones to quote. The methods, and what
   changed from the first pass, are in [reports/FULL_HISTORY.md](reports/FULL_HISTORY.md).
2. **The one-year study** (Oct 2025 – Sep 2026), which came first and goes into more subjects: spares, warranty,
   redundancy, an FMEA and a fault tree. It has [its own page](docs/one-year-study.md). The longer history
   changed some of its conclusions, and each of those is marked there.

![AFR by model](reports/figures/01_afr_by_model.png)

## Key findings, full history

Code checks every number in this table against the results files (`scripts/check_claims.py`).

| | Finding |
|---|---|
| **Fleet** | AFR **1.41 %** (1.39–1.42) over 432,708 drives, 596.0 million drive-days and 22,953 failures. By year it runs from 0.96 % (2020–21) to 1.95 % (2018–19), and counting those swings widens the interval to 1.25–1.57 %. The fleet's age and model mix alone predict a rise from 0.46 % in 2016–17 to 1.34 % in 2025–26, but the observed rate shows no clear trend (p = 0.53). |
| **Wear-out** | **19 of 28 fitted models wear out with age**; 4 have a constant hazard and 5 fail early (infant mortality). That counts every drive as independent evidence. Allowing for drives that share a bad quarter leaves 14, and for drives installed together 12. Fleet-wide, the failure rate holds at 0.8–1.1 % a year up to age 2.5, then climbs: 1.5 % at 3 years, 2.2 % at 5 and 3.7 % at 6.5. |
| **Brand** | Adjusted for age, capacity and year, **WDC fails at 0.57× Toshiba's rate** (0.37–0.88, with errors clustered by drive model), but so few WDC models are in the data that this could be chance: leaving out one model at a time gives 0.27–1.20. HGST and Seagate do not differ from Toshiba. Models of one brand still differ more than brands do, so buy by model. A model that entered the fleet a year later fails 1.10× as often (1.00–1.22), but that could be chance (p = 0.057). |
| **Workload and heat** | Heavier use raises the failure rate, which one year of data could not show. Failures don't rise steadily with heat: activation energy −0.06 eV (−0.16 to 0.04). They are lowest near 34 °C and about 1.4 times as common at 45 °C. |
| **Batches** | Install batches differ in how many of their drives fail in 22 of 23 models. Same-batch failures also bunch slightly in time: 1.3 % more pairs within 14 days than an age-matched shuffle gives (p = 0.016). So spread batches across redundancy groups. |
| **Calendar effects** | Recorded failures follow the maintenance calendar. Over the year-end holiday they run at 0.55× the normal rate (0.48–0.62), below normal in 8 of 9 years. Clusters of failures are regular events, not an April 2026 anomaly: pooled, they run at 2.10× their year's rate. A weekly CUSUM replayed on the history flags all 8 clusters and raises 1.2 false alarm episodes a year. |
| **Failure forecast** | Remade at every half-year since 2018 and scored on what followed. At six months it is unbiased (median actual ÷ forecast 1.02), but its own 90 % interval held the outcome only 7 times in 17, and 1 in 16 at twelve months. An interval widened by earlier errors covers 93 % and 92 %. On the count itself it **usually loses to last year's rate carried forward**: lower error at 4 of 17 six-month origins and 1 of 16 twelve-month ones. Next year: 5,522 failures (calibrated interval 2,840–10,730), against 4,669 last year. |
| **Spares** | Stock set from the forecast plus the measured clustering of demand ran short in 8.5 % of windows, against 12.6 % for the forecast alone and 15.9 % for last half-year's rate. The target was 5 %, met at only 5 of 17 origins: year-to-year shifts are larger than one year's data can capture. |
| **Condition monitoring** | Counting only alarms raised in the year before a failure, the SMART alarm catches **50 %** of failures with a median warning of 61 days, at 0.012 false alarms per drive-year. 27 % of failures give no warning. When an unplanned failure costs 3 planned swaps or more, the cheapest policy includes the alarm (it breaks even at about 2.4), and at a ratio of 10 it saves 39 % of the cost of running to failure. |
| **Alarm rule, by experiment** | A designed experiment ran all 64 combinations of six alarm settings on nine past years. **No change beats the rule in use**, which is the cheapest of the 64 on the six years used to pick and on the three later years. The rule this study recommended earlier, which adds reallocated-sector growth, catches more failures but costs 12.2 more planned swaps per 1,000 drives a year on those three years. [The experiment](docs/alarm-doe.md). |
| **A/B test** | The two rules are compared on 350,252 drives assigned at random, with the design frozen before the data exist and four planned looks to September 2027. Checked by random splits of nine past years with the same rule on both halves, the planned test finds a difference that is not there 4.8 % of the time; looking every week finds one 31.8 % of the time, and counting drive-days as drives 88.7 %. [The test](docs/ab-test.md). |
| **Graphical models** | The fault tree, rebuilt as a Bayesian network of 46 nodes, returns the tree's number and also runs backwards: if a group lost data, the chance that a fleet-wide cluster was on is 32 %, against 4.9 % on an ordinary day. A hidden Markov model of drive health, fitted without being told which drives failed, finds a degrading state that fails within 30 days 23 times as often as a healthy one. As an alarm it ties the rule in use: 60.1 against 59.7 planned swaps per 1,000 drives. [The three models](docs/graphical-models.md). |
| **Rate over time** | A small Keras network splits the fleet's daily failures into a trend, seasons and what is left. Failures are recorded 1.48 times as often on a Thursday as on a Sunday, and at 0.59 of the usual rate over the year-end shutdown. Of the 23 weeks with the most left unexplained, 13 are weeks already marked as clusters. It does not forecast: asked for the next year it said 8,808 failures against 4,669 actual, where last year's rate gave 4,924. [The decomposition](docs/rate-decomposition.md). |
| **XGBoost** | In the 7-day contest under its rules, XGBoost beats the study's other boosting model in 6 of 7 test years and logistic regression in none. Trained without the weights it beats the published logistic regression in 5 of 7. Over a year its survival mode does best: of two drives, it picks the one that fails first 80 % of the time, against 77 % for a Cox regression and 64 % from age and maker alone. Not told the drive model, which the regression wasn't, it reaches 78 %. [Both parts](docs/xgboost.md). |
| **Failure prediction** | Predicting failure 7 days ahead from SMART, trained on three years and tested on the next. As published, logistic regression beats gradient boosting in all seven test years (median PR-AUC 0.057 against 0.041, at a prevalence of 0.0002). That came from weights in the training: without them boosting leads in 5 of 7 years (median 0.072) and catches more failing drives for the same number of flags in all 7. Use the scores to rank drives, not as probabilities: the published model expected 2.2 times the failure days that came in 2025–26. The ranking degrades on models new to the fleet, so retrain or fall back to the SMART rule in a model's first year. |
| **Unreadable sectors** | The share of drive-days with a pending (unreadable) sector rises from 0.23 % in 2017–18 to 2.1 % in 2025–26, so a rebuild meets more of them now than the history's average of 1.26 % suggests. |
| **Retirement** | Drives with alarms are retired more often (0.040 per drive-year against 0.025), but the failures this could hide come to about 170 over nine years, 0.8 % of the observed count. Retirement is not a disguised failure channel. |

## Frozen predictions, to be scored on data that doesn't exist yet

Every backtest above was run on data already in hand. The stronger test is a prediction written down before the
data exist. [`predictions/frozen_2026-09-30.json`](predictions/frozen_2026-09-30.json) records what this analysis
predicts beyond 30 September 2026, each with the rule it will be scored by, and
[`score_predictions.py`](scripts/score_predictions.py) applies those rules when Backblaze publishes the next quarter.
The file carries a checksum, the scorer refuses to run if it has changed, and its hash is
published with it. This repository's history starts at its first publication, so that is the earliest date it can prove.

| Prediction | Frozen value | Scored as |
|---|---|---|
| Failures by 31 Dec 2026, among drives in service on 30 Sep | **1,391** (90 % interval 1,152–1,634) | fleet count inside the interval; share of models inside their own |
| …by 31 Mar, 30 Jun and 30 Sep 2027 | 2,829 (2,479–3,195), 4,372 (3,908–4,843), 6,038 (5,469–6,637) | the same |
| Early-warning watch list: the 10 models flagged in September still fail out of proportion to same-age drives in Oct–Dec | about **8 of 10** confirmed (the backtest's 79 % precision) | lower bound of observed ÷ expected above 1 on the December screen |
| Failures preceded by a SMART alarm | **78.3 %** (76.0 % at least 7 days ahead; ST24000NM002H 13 %) | the new quarter's 95 % interval contains the frozen value |
| Drive-days with a pending sector | **2.11 %** | the same, with a drive-clustered interval |
| Per-model spares stocks (799 drives for a 4-week lead time) | short in about **5 %** of lead-time windows, barring a fleet-wide cluster | share of model-windows whose failures exceed the stock |

The scoreboard also scores three simple forecasts beside the full-history one: last quarter's failure rate carried
forward, last year's rate, and the datasheet rating. In the backtests the life-model forecast had the lower error
than last year's rate at 4 of 17 six-month origins and 1 of 16 twelve-month ones, so it is expected to lose to a
recent rate here too.

Two of these are expected to miss in a known direction, and the file says so. The forecast freezes the fleet, so
drives retired after September can't fail and the count should come in somewhat low. Pending-sector prevalence rises
with age, and the fleet will be older. The watch list includes the three models that emerged during the year:
MG09ACA16TE, WUH721816ALE6L4 and MG10ACA20TE.

## A designed experiment on the alarm rule, and an A/B test frozen before the data

![The experiment's effects](reports/figures/89_alarm_doe.png)

[`docs/alarm-doe.md`](docs/alarm-doe.md) treats the alarm rule's settings as factors in a two-level factorial experiment: six settings, all 64
combinations, each run on nine past years as blocks. The rule in use came out cheapest, so the experiment recommends no change, and it found
that an extra signal this study had recommended on catch rate costs more than it saves. It also shows why the horizon matters: one setting
looks like a saving after three months and is a loss after twelve.

[`docs/ab-test.md`](docs/ab-test.md) then puts that finding to a test on data that doesn't exist yet. The drives in service on 30 September 2026
are assigned at random to the rule in use or to the earlier recommendation, and the metric, the four quarterly looks and their stopping
boundaries are frozen in [`predictions/ab_test_2026-09-30.json`](predictions/ab_test_2026-09-30.json). It is a shadow test: no one outside
Backblaze can act on a drive, so each arm is scored by its own rule on what was recorded. A/A tests on nine past years check that the test
itself holds its 5 % false-alarm rate, and show two shortcuts that don't.

![A/A tests](reports/figures/88_ab_test.png)

## Three probabilistic graphical models

![The fault tree as a Bayesian network](reports/figures/91_loss_network.png)

[`docs/graphical-models.md`](docs/graphical-models.md) reads three parts of the study as graphs of cause and effect. The model ranking's
shrinkage is a three-level graph, which shows why one failure barely moves a small model. The fault tree becomes a Bayesian network with its
shared causes as nodes: it agrees with the tree, and unlike the tree it reasons from a loss, or from one failed drive, back to the likely
causes. A hidden Markov model infers three health states from the daily SMART signals alone. Its states turn out to be the two tiers of
alarm the designed experiment compared, so as an alarm it matches the rule in use and does not beat it.

![The health model](reports/figures/92_health_hmm.png)

## The failure rate taken apart, and XGBoost in two roles

![The fleet's failure rate, taken apart](reports/figures/93_rate_decomposition.png)

[`docs/rate-decomposition.md`](docs/rate-decomposition.md) models daily failure counts with a small Keras network: a trend, a day-of-week
effect, a time-of-year effect and a year-end shutdown, for the fleet and for 23 drive models sharing the same seasons. The seasons agree with
the rest of the study, and the leftover finds the clusters. The page also keeps two designs that failed: a free-form trend that swallowed the
clusters, and a forecast that continued the trend and missed badly.

[`docs/xgboost.md`](docs/xgboost.md) enters XGBoost in the 7-day prediction contest, where it loses to logistic regression in every year
until it is trained without the contest's weights, and then uses its survival mode to rank which drives fail first over a year, where it beats the Cox regression.

![XGBoost](reports/figures/95_xgboost.png)

## The study as an ontology

[`ontology/`](ontology/README.md) says what the study's words mean and how its things are linked: slots, drives, models, failure causes, warning
signs and actions, in Turtle files with simple OWL, rules in SHACL, and location terms aligned with ISA-95. Eight SPARQL questions run on a
local Apache Jena Fuseki server, and each answer is checked against the tables here. Writing one of them found a mistake: 9 of the 12 worst
slots had different drive models fail in turn, not 11.

![One slot, 8 drives, 7 failures](reports/figures/87_ontology_slot_history.png)

## Keeping track of model versions

Each new version of the 7-day failure model meets the one in service on a quarter neither has seen, and replaces it only if its PR-AUC is at
least 5 % higher. [`compare_models.py`](scripts/compare_models.py) applies that rule and [`track_models.py`](scripts/track_models.py) records the
versions, scores and decisions in MLflow. [How it works, and the rehearsal on 28 past quarters](docs/monitoring-rehearsal.md).

## Checking the wording with a language model

Code checks every number in this report, but not whether the words around it are fair. [`judge/`](judge/README.md) tests whether a free language
model on one's own computer can do that. On 56 sentences kept for one final test, it caught 26 of the 29 changed on purpose to say more than the
evidence does, and wrongly flagged 3 of the report's own 27. It is a second reader, not a gate: when asked twice, it gave the same verdict on 47 of the 56.

## What makes this analysis rigorous

Each of these issues was found by inspecting the data, and each would have produced a confident wrong answer if ignored:

* **A snapshot, not a lifetime record.** Drive Stats lists the drives in service each day. A drive's age comes from
  its power-on hours, not from when its serial number first appears, and a drive that disappears without a failure
  flag is censored, not counted as a failure: about 7,700 drives left that way this year against 4,670 failures
  (6,594 more than a week before the end, the count the retirement rates use), mostly in retirement campaigns of old
  models. An event study finds no excess failures around those campaigns, so retirements
  aren't hiding failures. Past 8 years, retirements outpace exposure and the survivors are a selected remnant, so the
  warranty figure stops there. Gaps in a drive's daily records (0.38 % of drive-days) are excluded from AFR exposure.
* **Left truncation.** A drive first seen at age 5 was only observable because it survived to 5. The Weibull
  likelihood includes the `−log S(entry)` term, and the Kaplan–Meier risk set is `entry < t ≤ exit`. Unit tests show
  that ignoring truncation biases the estimates.
* **Power-on-hour counter resets.** 14,940 drives reset SMART 9 during the year (mostly ST8000NM0055, ST8000DM002 and
  ST10000NM0086). Taken at face value they look like brand-new drives failing, which would invent infant mortality.
  They are kept in AFR and the five affected models are excluded from age-based methods.
* **Intervals that agree with the test.** β intervals come from the profile likelihood, which inverts the same
  likelihood-ratio test that decides the bathtub regime. A Wald interval had labelled ST14000NM0138 as wear-out
  while the LR test said otherwise (p = 0.13): all its drives entered within a 0.1-year age window, so its likelihood
  is flat. A unit test now checks that interval and test agree on simulated data.
* **Tiny risk sets.** A lone young replacement drive among 6-year-old peers collapses the Weibull shape toward 0.
  Each fit is conditioned on survival to the first well-populated age, which is an exact conditional likelihood.
* **Overdispersion.** Pods fail together, so failure counts are not Poisson. The GLM and window tests use
  quasi-Poisson errors, and SPC uses Laney u′-charts, which cut daily signals from 42 to 13.
* **Leakage and imbalance in ML.** The train/test split is by time with a 7-day label gap, and so is model selection:
  the number of boosting iterations is chosen on the last four weeks of training data, then the model is refit. A
  random validation fraction let neighbouring days of the same drives leak across and stopped boosting at 30
  iterations; the time-based window chose 241. The feature table is written in a fixed row order, because tree binning
  subsamples rows: re-reading the CSVs in a different order had moved gradient boosting's PR-AUC from 0.041 to 0.036.
  Negatives are sampled with inverse weights carried into training and
  metrics, and confidence intervals come from a drive-clustered bootstrap.
* **Rankings built on a few failures.** The lowest raw AFR in the fleet came from two failures. Model rates are shown
  age-standardized and shrunk toward the fleet, and shrinkage was checked by predicting the next half-year.
* **"False" alarms that weren't.** Scored on a 30-day window, nine in ten alarms look false. Followed for a year, the
  drives keep failing at 44× the baseline, and the policy simulation's false-alarm rate is corrected for the ones
  that would fail within its horizon. An alarm first seen on the failure day is the failure, not a warning, and is
  left out of the post-alarm risk.
* **Single-window results that didn't replicate.** On Q3 alone, Seagate looked 2.0× worse than Toshiba after
  adjustment, WUH721816ALE6L4 had β = 5.1, and logistic regression significantly beat gradient boosting. None survived a full year.
  The write-up reports that rather than keeping the more exciting numbers.

## Certified Reliability Engineer (CRE) body-of-knowledge coverage

| CRE area | Where |
|---|---|
| Reliability metrics: AFR, MTBF, hazard rate, B1/B10 life, conditional reliability | [`afr.py`](src/bbrel/afr.py), [`weibull.py`](src/bbrel/weibull.py) |
| Exact chi-square confidence bounds; demonstrated MTBF at 90 % confidence | [`afr.py`](src/bbrel/afr.py) |
| Life distributions and the bathtub curve (age-specific hazard) | `exposure_by_age_band` in [`afr.py`](src/bbrel/afr.py) |
| Hard-drive reliability reporting by age period (IDEMA R2-98) | `idema_periods` in [`run_all.py`](scripts/run_all.py) |
| Competing failure modes without cause information: GLFP (defective subpopulation + wear-out) | [`glfp.py`](src/bbrel/glfp.py) |
| Censored and truncated data; non-parametric (product-limit) estimation | [`weibull.py`](src/bbrel/weibull.py) |
| Weibull MLE, profile-likelihood and Fisher-matrix bounds, likelihood-ratio tests, probability plots | [`weibull.py`](src/bbrel/weibull.py) |
| Preventive-maintenance optimization (age replacement, hazard thresholds) | [`maintenance.py`](src/bbrel/maintenance.py) |
| Hypothesis tests and regression for rate comparisons | [`afr.py`](src/bbrel/afr.py) |
| Statistical process control (u / Laney u′ charts, Western Electric rules, trend test) | [`spc.py`](src/bbrel/spc.py) |
| Root-cause investigation of special causes (weekday effect, window rate ratios, per-model attribution) | [`spc.py`](src/bbrel/spc.py) |
| Testing competing explanations (failure fingerprints, event study of retirements) | [`causes.py`](src/bbrel/causes.py) |
| Prediction of future field failures with backtested prediction intervals | [`forecast.py`](src/bbrel/forecast.py) |
| Spares provisioning: base-stock levels for a service level, overdispersed (negative binomial) lead-time demand, pooling, backtested | [`spares.py`](src/bbrel/spares.py) |
| Condition-monitoring alarm limits on SMART counters, a scored rule-based policy, and the P-F interval (RCM) | [`alarms.py`](src/bbrel/alarms.py) |
| Supplier / batch quality: between-batch heterogeneity and failure timing | [`cohorts.py`](src/bbrel/cohorts.py) |
| System reliability: k-of-n redundancy, Markov models, correlated failures | [`redundancy.py`](src/bbrel/redundancy.py) |
| Reliability specifications: datasheet MTBF/AFR vs field | [`specs.py`](src/bbrel/specs.py) |
| Warranty analysis: coverage, claims per unit (renewal function), reserves, warranty credit in age replacement, two-dimensional (age × workload) warranty | [`warranty.py`](src/bbrel/warranty.py) |
| Maintenance policy evaluation: Monte Carlo of age replacement and condition-based replacement, alone and combined | [`policy_sim.py`](src/bbrel/policy_sim.py) |
| Bayesian estimation: empirical-Bayes (gamma-Poisson) failure rates; age-standardized model comparison | [`shrinkage.py`](src/bbrel/shrinkage.py) |
| Field-data surveillance: monthly disproportionality screen with shrinkage, backtested | [`shrinkage.py`](src/bbrel/shrinkage.py) |
| Accelerating stress: Arrhenius activation energy from field data | [`causes.py`](src/bbrel/causes.py) |
| Condition monitoring and predictive maintenance | [`predict.py`](src/bbrel/predict.py) |
| Importance measures: Birnbaum, criticality, Fussell–Vesely, RAW/RRW, joint importance, differential importance (DIM); component assignment | [`importance.py`](src/bbrel/importance.py) |
| Field measurement of a datasheet parameter: latent sector errors from SMART 197 (prevalence, onset rate, time to repair), and the repair deadline that meets a rebuild target | [`lse.py`](src/bbrel/lse.py) |
| Fault tree analysis: minimal cut sets, top-event frequency, Fussell–Vesely, common-cause beta factor | [`fta.py`](src/bbrel/fta.py) |
| Reliability demonstration testing: fixed-length plans, Wald's sequential test, operating characteristic, expected test length, overdispersion | [`demo.py`](src/bbrel/demo.py) |
| Burn-in and screening: early-life hazard, failures caught against idle capacity, break-even cost | [`burnin.py`](src/bbrel/burnin.py) |
| Competing risks: cumulative incidence (Aalen–Johansen) with left truncation, against Kaplan–Meier | [`comprisk.py`](src/bbrel/comprisk.py) |
| Data collection and FRACAS: field requirements derived from the analysis's limits | [README](docs/one-year-study.md#what-the-data-would-need-a-fracas-specification) |
| FMEA (AIAG-VDA, SAE J1739): FMEA-MSR with severity, frequency and monitoring rated from field data; Action Priority against RPN | [`fmea.py`](src/bbrel/fmea.py) |
| RCM task applicability and effectiveness: detectability by model and age, inspection interval vs. net P-F interval, post-alarm hazard, break-even cost ratio | [`cm_efficacy.py`](src/bbrel/cm_efficacy.py) |

## Read the analysis

**[notebooks/reliability_analysis.ipynb](notebooks/reliability_analysis.ipynb)** walks through every section with
its figures, tables and caveats. All tables are in [`reports/tables`](reports/tables) and all figures in
[`reports/figures`](reports/figures).

## Where the data come from

New runs read the files that the [data engineering project](https://github.com/toddtakala/backblaze-drive-data-engineering) exports, and only those. `src/bbrel/data_contract.json` is a copy of the contract both projects hold: the
files, their columns and types, and the rules behind the words. `bbrel.paths.DATA` is the only door to the data, and it stops if the files were made
under another contract, were changed since, or if this study's alarm rule finds another number of drives in them than the pipeline did:

```bash
BBREL_DATA=<export folder> .venv/bin/python scripts/run_all.py
.venv/bin/python -m bbrel.contract <export folder>      # the check alone, with every file's checksum
```

Only hard drives of 4 TB or more, from the four makers the contract names, are analyzed. Drives of any other maker are left out and named when the data are opened. So far that is one drive, which reported for 7 days and didn't fail.

The published results were made from an earlier export. The first export under the contract has exactly the same values in its daily readings, drives and daily counts, so nothing had to be run
again. The forecasts frozen in 2026 and the slot histories came from this study's own loader: to score or repeat those, set `BBREL_BEFORE_CONTRACT=1`.

## Reproduce

The one-year study, from Backblaze's own files:

```bash
export BBREL_BEFORE_CONTRACT=1          # these files don't come from the data engineering project
python3.12 -m venv .venv && .venv/bin/pip install -e ".[notebook,test]"   # Python 3.11 to 3.14; pandas 2 crashes on 3.15
# download the quarterly Drive Stats zips from https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
# and unzip each to data/data_Q<n>_<year>/ (this run: Q4 2025, Q1 2026, Q2 2026, Q3 2026)
.venv/bin/python -m bbrel.ingest        # every data/data_Q* folder (46 GB of CSV) -> 1.5 GB Parquet with DuckDB
.venv/bin/python -m bbrel.prep          # one row per drive, in left-truncated / right-censored form
.venv/bin/python scripts/run_all.py     # every table, figure and reports/metrics.json
.venv/bin/python -m pytest tests        # estimator validation
.venv/bin/python scripts/build_notebook.py && .venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/reliability_analysis.ipynb
```

When a later quarter is published: unzip it to `data/`, rerun `ingest` and `prep`, then
`.venv/bin/python scripts/score_predictions.py` scores the frozen predictions (`--rehearse` checks the script on
the last quarter in hand).

DuckDB is capped at 16 GB of memory and 6 threads in `ingest` and `prep`; lower those for a smaller machine.

Four checks added after the expert reviews of January 2027: `scripts/rule_in_use.py` (the policy simulation with and without
growth in the alarm rule, and the alarms already standing), `scripts/dependence_checks.py` (wear-out, brand and fleet rates
with grouped drives), `scripts/training_weights.py` (the prediction contest without training weights) and
`scripts/check_figures.py` (figures 96 and 97, from the saved tables). Each file's first lines say how to run it.

Two tests borrowed from fraud detection are in `scripts/alarm_triage.py`, with figures 98 and 99 from `scripts/triage_figures.py`. A list of 20 new
drives a day, ranked by the unweighted boosting model, held 62 % of a year's failures in the median of seven test years, against 45 % for alarmed
drives in random order. Of the drives whose alarm is already on, the riskiest quarter held 55 % of the next year's failures. A hierarchical Bayesian
ranking missed the bar set for it beforehand (better in 3 of 5 years, where 4 were needed) and was dropped.

`BBREL_THEME=dark BBREL_FIG_DIR=<dir> python scripts/run_all.py` renders the figures for a dark page.

```
src/bbrel/      ingest · prep · afr · weibull · glfp · maintenance · spc · predict · forecast · alarms · causes · cohorts · redundancy · specs · warranty · policy_sim · shrinkage · cm_efficacy · importance · fmea · lse · spares · oos · demo · fta · burnin · comprisk · plots
scripts/        run_all.py (pipeline) · build_notebook.py · freeze_predictions.py · score_predictions.py
predictions/    frozen_2026-09-30.json (+ sha256)
notebooks/      reliability_analysis.ipynb (executed)
reports/        figures/ · tables/ · metrics.json
tests/          Weibull MLE recovery, truncation bias, profile-CI/LR agreement, agreement with `reliability`, Garwood intervals;
                GLFP recovery, Markov product form vs matrix exponential, frailty moments, batch tests, policy scorer;
                renewal function, observed claims, warranty split, warranty credit, workload landmark;
                policy simulation (conditional residual life, renewal count, perfect monitoring, age campaign);
                gamma-prior recovery, leave-one-out and age standardization, shock cancellation, screen, exposure split;
                product-limit CDF and Greenwood interval, polling × lead catch, post-alarm exposure, break-even, alarm history;
                Birnbaum and JRI as derivatives, k-of-n enumeration, product-form agreement, elasticities, assignment by Monte Carlo;
                FMEA-MSR action-priority cells and monotonicity, rating bands, unreadable-sector target;
                pending-sector episodes and outcomes, clustered ratio interval, restricted mean, steady-state prevalence by simulation;
                dispersion at a lead time (Poisson, negative binomial, correlated weeks, growing pool), stock quantile, expected shortage, backtest;
                scoring rules for the frozen predictions;
                fixed and sequential test plans against simulation, clustered failures and the dispersion correction;
                cut sets against brute force, cut-set frequency against the Markov model, environment mixing;
                burn-in exposure, break-even and best length; cumulative incidence against theory, truncation, a hand example
```

**Stack:** Python, DuckDB, pandas, NumPy/SciPy, statsmodels, scikit-learn, lifelines, matplotlib.

## Limitations

Sparsely populated ages limit precision, and the intervals show it; replacement optima beyond
the oldest observed drive are extrapolations. Backblaze's "failure" includes proactive removals, and its date is a
maintenance-action date; the special-cause analysis quantifies that, and the evidence favors a sweep for the April
2026 cluster, but only maintenance records can confirm it. The failure forecast assumes the fleet stays as it is, and
its intervals still under-cover per model. The spares stock sweeps the resupply lead time, which isn't in the data,
and measures demand clustering from one year that contains one large cluster. The temperature result is observational and limited to 22–45 °C. Drive Stats does not record the
manufacturers' SMART thresholds, so the drives' own SMART alarm cannot be scored, and failures before a drive enters
the data (burn-in) are not seen, so early-life rates may be understated. Batches are inferred from install month and serial prefix, since Drive Stats has no lot field. The redundancy
model sweeps rebuild time rather than measuring it, and uses the datasheet error-rate limit, an upper bound; the
pending-sector measurement that replaces it sees only sectors the drive has already tried to read; the
importance measures treat drives as independent given their rates, and the group-filling comparison uses this
year's per-model AFRs as if they held for every group of that model. The FMEA's rating scales are this project's
own and its severity ratings a judgement; it uses the handbook's sample Action Priority table as published (not included here), where
a company would normally review it first. The demonstration test assumes a constant failure rate, and the fault
tree leaves shared-instant causes (enclosure, software, operator, site) undeveloped because the data can't
quantify them.
Warranty terms are family-level public terms; a large buyer's contract may differ, and the warranty clock's start
(ship date) is not in the data, so it is swept. Claims per drive for models not observed at every age fill the
missing years at the observed mean, and are flagged. Workload counters are validated by plausibility, not against
the vendors' unit definitions. Shrunk ratios compare each model with other models at the same ages; past 7 years
those are a few old models, so 1× there means "as good as the survivors". The early-warning screen covers only models
with a usable age and has six months of scored flags.
Monitoring catch rates are upper bounds, since some recorded failures may be removals the alarm itself prompted.
The policy simulation assumes every alarm is acted on at once and that the fleet-wide alarm catch rate and
warning times apply to every model (by model the catch rate runs from 13 % to 98 %); its false-alarm correction holds
the 6–12-month post-alarm hazard constant for up to five years; the warning times are capped by the one-year window, and life models are
extrapolated up to five years past the oldest observed drive.
The replacement-interval economics depend on an assumed cost ratio Cf/Cp, so the results
include a sensitivity sweep across ratios. One ratio is used for every capacity, the horizon is five years, and the cost of
setting a policy up (people, tools, spare capacity) is not counted. The simulation also leaves out the 12,896 drives that
already have a standing alarm; `reports/rule_in_use.json` prices them separately.
Significance tests that treat each drive as independent are too sure of themselves, because drives share purchases and bad
quarters; `reports/dependence_checks.json` repeats the main ones by group. The prediction service still uses the published
weighted model, so its scores are for ranking, and while it declines drive models it has never seen, it does score models new to the fleet, where its ranking is weak. The neural
networks were trained with one random seed each. This is an independent analysis of public data and is not affiliated with
Backblaze.

## License

The code is under the [MIT License](LICENSE). The data is Backblaze's and stays under its terms.

*Data: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), used under Backblaze's terms (cite Backblaze as the source; the data may not be sold).*

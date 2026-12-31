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
  sequences](docs/sequence-model.md), [replacement policy](docs/risk-policy.md), [SSDs](docs/ssd.md) and
  [drive location](docs/location.md)

**Run the tests** (Python 3.12, no data download needed):

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest tests
```

A reliability-engineering analysis of **Backblaze Drive Stats** from February 2015 to September 2026, for the drive
models still in service: **432,708 hard drives, 49 models, 596.0 million drive-days, 22,953 failures.**

The project answers the questions a reliability engineer gets asked about a fleet: *Which drives fail most, and is
that real or just age? Where is each model on the bathtub curve? When should we replace drives before they fail?
Is the failure process stable, and when it isn't, why? How many failures should we plan for next year? Which
warnings are worth acting on, how much notice do they give, and for which drives does monitoring work at all? Does
heat matter? What will the vendor's warranty cover, and what won't it? Should we replace drives on a schedule, on a
warning, or both? Which model is really best for its age, and is any model getting worse right now? Which
redundancy lever, and which drive, matters most for data loss? How often would a rebuild really meet an unreadable
sector? How many spares should we hold? How long before a new model can be accepted?* Each answer comes with an
honest uncertainty interval and a method chosen for how the data were actually collected.

The work was done in two passes, and this page keeps both:

1. **The full history** (2015 – Sep 2026). Its findings come first, and they are the ones to quote. The methods, and what
   changed from the first pass, are in [reports/FULL_HISTORY.md](reports/FULL_HISTORY.md).
2. **The one-year study** (Oct 2025 – Sep 2026), which came first and goes into more subjects: spares, warranty,
   redundancy, an FMEA and a fault tree. It starts at [The one-year study](#the-one-year-study). The longer history
   changed some of its conclusions, and each of those is marked.

![AFR by model](reports/figures/01_afr_by_model.png)

## Key findings, full history

Code checks every number in this table against the results files (`scripts/check_claims.py`).

| | Finding |
|---|---|
| **Fleet** | AFR **1.41 %** (1.39–1.42) over 432,708 drives, 596.0 million drive-days and 22,953 failures. By year it runs from 0.94 % (2020–21) to 1.93 % (2018–19). The fleet's aging is the upward trend: its age and model mix alone predict a rise from 0.46 % in 2016–17 to 1.34 % in 2025–26. The swings on top are calendar years. |
| **Wear-out** | **19 of 28 fitted models wear out with age**; 4 have a constant hazard and 5 fail early (infant mortality). That is more than twice as many wear-out models as one year of data showed. Fleet-wide, the failure rate holds at 0.8–1.1 % a year up to age 2.5, then climbs: 1.5 % at 3 years, 2.2 % at 5 and 3.7 % at 6.5. |
| **Brand** | Adjusted for age, capacity and year, **WDC fails at 0.57× Toshiba's rate** (0.37–0.88, with errors clustered by drive model). HGST and Seagate do not differ from Toshiba. One year of data showed no brand effect. Models of one brand still differ more than brands do, so buy by model. A model that entered the fleet a year later fails 1.10× as often (1.00–1.22), but that could be chance (p = 0.057). |
| **Workload and heat** | Heavier use raises the failure rate, which one year of data could not show. Heat does not, within the fleet's range: activation energy −0.06 eV (−0.16 to 0.04). |
| **Batches** | Install batches differ in how many of their drives fail in 22 of 23 models. Same-batch failures also bunch slightly in time: 1.3 % more pairs within 14 days than an age-matched shuffle gives (p = 0.016). So spread batches across redundancy groups. |
| **Calendar effects** | Recorded failures follow the maintenance calendar. Over the year-end holiday they run at 0.55× the normal rate (0.48–0.62), below normal in 8 of 9 years. Clusters of failures are regular events, not an April 2026 anomaly: pooled, they run at 2.10× their year's rate. A weekly CUSUM replayed on the history flags all 8 clusters and raises 1.2 false alarm episodes a year. |
| **Failure forecast** | Remade at every half-year since 2018 and scored on what followed. At six months it is unbiased (median actual ÷ forecast 1.02), but its own 90 % interval held the outcome only 7 times in 17, and 1 in 16 at twelve months. An interval widened by earlier errors covers 93 % and 92 %. On the count itself it **usually loses to last year's rate carried forward**: lower error at 4 of 17 six-month origins and 1 of 16 twelve-month ones. Next year: 5,522 failures (calibrated interval 2,840–10,730), against 4,669 last year. |
| **Spares** | Stock set from the forecast plus the measured clustering of demand ran short in 8.5 % of windows, against 12.6 % for the forecast alone and 15.9 % for last half-year's rate. The target was 5 %, met at only 5 of 17 origins: year-to-year shifts are larger than one year's data can capture. |
| **Condition monitoring** | Counting only alarms raised in the year before a failure, the SMART alarm catches **51 %** of failures with a median warning of 77 days, at 0.021 false alarms per drive-year. 27 % of failures give no warning. When an unplanned failure costs 5 planned swaps or more, the cheapest policy includes the alarm, and at a ratio of 10 it saves 34 % of the cost of running to failure. |
| **Alarm rule, by experiment** | A designed experiment ran all 64 combinations of six alarm settings on nine past years. **No change beats the rule in use**, which is the cheapest of the 64 on the six years used to pick and on the three later years. The rule this study recommended earlier, which adds reallocated-sector growth, catches more failures but costs 12.2 more planned swaps per 1,000 drives a year on those three years. [The experiment](docs/alarm-doe.md). |
| **A/B test** | The two rules are compared on 350,252 drives assigned at random, with the design frozen before the data exist and four planned looks to September 2027. Checked by random splits of nine past years with the same rule on both halves, the planned test finds a difference that is not there 4.8 % of the time; looking every week finds one 31.8 % of the time, and counting drive-days as drives 88.7 %. [The test](docs/ab-test.md). |
| **Graphical models** | The fault tree, rebuilt as a Bayesian network of 46 nodes, returns the tree's number and also runs backwards: if a group lost data, the chance that a fleet-wide cluster was on is 32 %, against 4.9 % on an ordinary day. A hidden Markov model of drive health, fitted without being told which drives failed, finds a degrading state that fails within 30 days 23 times as often as a healthy one. As an alarm it ties the rule in use: 60.1 against 59.7 planned swaps per 1,000 drives. [The three models](docs/graphical-models.md). |
| **Rate over time** | A small Keras network splits the fleet's daily failures into a trend, seasons and what is left. Failures are recorded 1.48 times as often on a Thursday as on a Sunday, and at 0.59 of the usual rate over the year-end shutdown. Of the 23 weeks with the most left unexplained, 13 are weeks already marked as clusters. It does not forecast: asked for the next year it said 8,808 failures against 4,669 actual, where last year's rate gave 4,924. [The decomposition](docs/rate-decomposition.md). |
| **XGBoost** | Entered in the 7-day contest under its rules, XGBoost beats the study's other boosting model in 6 of 7 test years and logistic regression in none. Over a year its survival mode does best: of two drives, it picks the one that fails first 80 % of the time, against 77 % for a Cox regression and 64 % from age and maker alone. [Both parts](docs/xgboost.md). |
| **Failure prediction** | Predicting failure 7 days ahead from SMART, trained on three years and tested on the next: logistic regression beats gradient boosting in all seven test years (median PR-AUC 0.057 against 0.041, at a prevalence of 0.0002). The ranking degrades on models new to the fleet, so retrain or fall back to the SMART rule in a model's first year. |
| **Unreadable sectors** | The share of drive-days with a pending (unreadable) sector rises from 0.23 % in 2017–18 to 2.1 % in 2025–26, so a rebuild meets more of them now than the history's average of 1.26 % suggests. |
| **Retirement** | Drives with alarms are retired more often (0.040 per drive-year against 0.025), but the failures this could hide come to about 170 over nine years, 0.8 % of the observed count. Retirement is not a disguised failure channel. |

## The one-year study

From here on, unless a section names other years, the text describes the first pass: Oct 1 2025 – Sep 30 2026, four
quarters, **378,409 data hard drives, 51 models, 125.4 million drive-days, 4,670 failures.** Its numbers differ from
the table above because it saw one year. A row that ends in "Full history:" is a conclusion the longer record
changed. The charts are drawn from the full-history run, so a chart can show more years than the text beside it. The
one-year study's own reports, notebook and frozen predictions are at the tag `study-2025-26`.

### Key findings, one year

| | Finding |
|---|---|
| **Fleet** | AFR **1.36 %** (95 % CI 1.32–1.40 %). Model AFRs range from 0.19 % (ST12000NM000J, on 2 failures: 0.33 % once shrunk) to 5.3 % (ST10000NM0086). No significant drift in the underlying rate over the year (+1.0 % per 30 days, CI −0.6 to +2.7 %). |
| **Manufacturers** | Raw AFRs differ 4.6× (WDC 0.71 % → HGST 3.28 %), but HGST drives are 2.6× older. After adjusting for age, capacity and datacenter (quasi-Poisson GLM), **no manufacturer differs significantly from another** (Seagate 1.36× Toshiba, CI 0.74–2.49). The dispersion of 38 says models vary far more than brands: buy by model, not by brand. *Full history: one brand does differ, once there are enough years to see it.* |
| **Model ranking** | Raw AFR mixes a model's quality with its age and, for small models, luck. Compared with other drives of the same ages and **shrunk toward the fleet** (empirical-Bayes gamma-Poisson), the most reliable model for its age is **HUH721212ALE600: 0.26× its age peers** (CI 0.16–0.37) at 7.3 years, despite a raw 0.81 %. MG07ACA14TA is worn out but not bad (0.60×); MG08ACA16TA's 0.84 % is 1.19× what drives its age do. Of 32 large models, 10 fail more than same-age drives, 9 fewer, 9 can't be told apart. Fit on the first half-year, shrunk rates predict small models' second half 9 % better than raw ones. |
| **Bathtub curve** | Measured directly from age-specific AFR: about **1.0 % for the first 1.5 years**, a **useful-life floor of about 0.5 % at 2–3 y**, and a wear-out wall past 6.5 y at **about 4.5 %**. In IDEMA R2-98's reporting periods, AFR is **1.25 % in the first 3 months** against 0.98 % for months 3–12 (1.28×, p = 0.019): real but modest infant mortality, strongest for Toshiba and WDC. ST24000NM002H runs the other way, from 1.1 % to 5.3 % by its second year. *Full history: the dip at 2–3 years is gone, and the rate climbs steadily from age 2.5.* |
| **Weibull** | 20 models fitted with a left-truncated, right-censored MLE. **8 show significant wear-out**, 3 infant mortality, 8 a constant hazard, 1 is not identifiable. Toshiba MG07ACA14TA has a sharp wear-out wall (β = 6.6, B10 = 8.1 y); Seagate ST24000NM002H has **a B10 life of only 2.3 years** (β = 1.9). A two-mode (GLFP) fit, as in Meeker §23.1, shows **ST16000NM001G is not an infant-mortality model**: 3.7 % defective drives fail early (median 130 days) and the rest wear out (β = 4.4). *Full history: more than twice as many models show wear-out.* |
| **Replacement policy** | Optimal age replacement (Cf/Cp = 10): **MG07ACA14TA, ST12000NM0008 and HUH721212ALN604 at ~6.3 y, and their oldest 10 % are already past it.** ST24000NM002H at ~2.6 y, due in about 9 months. Four more wear-out models have optima beyond the observed ages. All other models: run to failure and monitor. |
| **Special causes** | The daily failure chart has 13 out-of-control days even on Laney limits. The causes are operational: failures are **1.8× likelier to be recorded on a Tuesday than a Sunday**, the **year-end holiday cut the rate to 0.17×**, and an **April 2026 cluster ran at 2.09× normal** (about 353 excess failures in 13 models from all four manufacturers and four of five datacenters). **The evidence favors a proactive replacement sweep** over migration stress, and the wear-out findings survive treating the cluster as censored. |
| **Failure forecast** | Meeker-style prediction of future field failures, **backtested**: fit on Oct–Mar, the forecast for Apr–Sep (2,374) fell short of the actual 2,696 by about the April cluster's excess. *Full history:* it **usually loses to last year's failure rate carried forward** (lower error at 1 of 16 twelve-month origins), though it beats the datasheet rating every time: [the comparison](reports/FULL_HISTORY.md#backtests-at-every-origin). Next 12 months, if nothing is replaced: **~6,040 failures (90 % PI 5,470–6,640), up 30 %**, driven by aging wear-out models. |
| **Spares** | Stock to cover a resupply lead time, from the forecast and the measured burstiness of demand. Failures cluster, and more so over longer windows (variance 3.2× the mean per model over 4 weeks, 40× for the fleet), so for a 4-week lead time and 95 % service the fleet needs **799 spares held per model**, where a Poisson calculation says 644. Pooling all models into one stock removes only 27 % of the safety stock because models fail together. **Backtested**: stocks set in March ran short in 9 % of April–September windows (5 % outside the April cluster) against 16 % for Poisson and 24 % for last half-year's rate. |
| **Early warning** | A monthly screen borrowed from drug-safety signal detection asks whether any model fails out of proportion to same-age drives *in the same window*, so fleet-wide effects like the April sweep cancel. **79 % of its flags were followed by a quarter of excess failures**, and it caught 83 % of the model-quarters that were. It flags two large models the year-long fits miss or understate: **WUH721816ALE6L4 (27,000 drives) from July**, and **MG10ACA20TE (30,000 drives) from August**, fitted as constant-hazard but with its own rate doubled since April (0.46 % → 1.0 %). |
| **Condition monitoring** | Host-side alarm limits on SMART media errors (the drives' own SMART thresholds aren't in the data), set per drive model: the RED limit flags 1.6 % of drive-days and catches **59 % of failures 1–30 days ahead** at 30× the base rate. A recommended rule-based policy beats it: pending/uncorrectable > 0 or **reallocation growth** catches **76 %** while flagging 3.4 % of drive-days, and growth alone runs at 51× the base rate against 11× for the level. **24 % of failures never warn.** The catch has improved, not drifted: 57 % of failures alarmed a week ahead in 2019–20, 76 % in 2025–26 (97 % of those with a media-error precursor); ST24000NM002H's 15 % is the exception. *Full history: with a fixed one-year follow-up, the catch rate is lower. By experiment: the growth signal raises the catch rate but costs more than it saves over a year.* |
| **Does monitoring work?** | Judged by RCM's applicability test, **it works for wear-out and fails the worst model.** The alarm precedes 95 % of failures at 7–10 years but 46 % under 3 months (1.5× the odds per doubling of age, within model). ST24000NM002H, the model the early-warning screen flags at 11×, warns before only **13 %** of its failures: 87 % never show a media error. An alarm marks lasting damage, not just imminent failure: 16 % of drives fail within a year of it, 14.5 %/yr even 6–12 months on, against 0.33 %/yr for drives that never alarm. Replacing on alarm pays above Cf/Cp ≈ 6 for the fleet, but from 2.5 (ST12000NM0008) to 20 (MG08ACA16TA) by model, so one fleet-wide rule is mis-calibrated. Weekly polling loses 2 points of catch rate against daily. |
| **Temperature** | Within drive model, datacenter and age, **no Arrhenius acceleration** between 22 and 45 °C: Ea = −0.02 eV (95 % CI −0.29 to +0.26), ruling out the common 0.7 eV assumption. No U-shape either: cold drives are not worse (below 25 °C: 0.77×, CI 0.30–1.94). |
| **Batches** | Batches differ in **how many** fail: after age, install cohorts differ in 16 of 18 models and serial-prefix groups in 9 of 10, a spread of about ±40 % (τ² ≈ 0.16). But they don't fail **together in time** beyond what shared age explains (1.03×, p = 0.02; 0.99×, p = 0.89). *Full history: batches differ more, and same-batch failures do bunch slightly in time.* |
| **Redundancy** | 17+3 erasure coding at the fleet's AFR and a 7-day rebuild: **~5 × 10⁻⁹ data-loss probability per group-year**. Building a group from one batch multiplies it by 2.3, an April-style cluster on top by 5.4; correlation costs more as parity rises (×15 for 16+4). Unreadable sectors during a fully degraded rebuild are ~700× likelier than whole-group loss for 8+2. |
| **What matters most for data loss** | Importance measures put the redundancy levers on one scale: for 17+3 the loss risk's elasticity is **4.0 to AFR, 3.0 to rebuild time**, 0.7 to batch correlation and 0.6 to cluster weeks. One alarmed drive multiplies its group's risk **4.6×**; Birnbaum importance ranks it lowest of the 20 drives and criticality highest, which is why swaps should go by criticality. One drive down makes every other drive ~720× more important. Filling each group from one drive model would give the fleet **11× the expected data losses** of mixing models across groups (24× with one batch per group), with half that risk in two models. |
| **Latent sector errors** | Measured from the pending-sector counter instead of taken from the datasheet: **1.26 % of drive-days carry an unreadable sector** over 2015–26, 8× better than the datasheet limit allows, rising every year to 2.1 % in 2025–26. Every model is below its limit; the worst, HUH721212ALN604, runs at 5.7 %. A rebuild with no parity left would meet one **19 % of the time in 17+3** (93 % at the datasheet limit). Pending sectors linger, with 43 % still pending 90 days after they appear, so the lever is a repair deadline: **within 63 days** meets the FMEA's 95 % target for 17+3, and within a week cuts the exposure to 0.8 %. On the fault tree checked against the tomes, 30 days. New pending sectors have been level since 2023–24 (3.5 per 100 drive-years in 2025–26) while they stay pending longer, so the 2025–26 rate needs 45 days for the FMEA and 31 for the tree. If onsets follow model and age, as a regression that ran 34 % high one year ahead projects, 2026–27 would need 29 and 19. The longer stays aren't the mix: in every large model drives with a pending sector are now neither cleared nor pulled (odds 2.7× those of 2022–23). A 30-day deadline means ~7,300 actions a year, and a drive still pending then fails within a year 31 % of the time, so the action is to replace it. |
| **Datasheet vs field** | **18 of 19 models fail more often than their datasheet rating**: median 3.0×, fleet 1.31 % against 0.35 %. Only WUH722222ALE6L4 meets its rating. |
| **Warranty** | Under the 5-year enterprise warranty, **46 % of this year's failures were already past warranty**, from 28 % of the exposure; within the same model, drives fail **1.54× as often after expiry** (CI 1.47–1.61). Of next year's ~6,040 forecast failures, **~3,250 fall past warranty** (54 %; 58 % if drives shipped 6 months before install), plus ~540 in 8–12 TB models launched in 2016–17. Over its warranty the fleet makes **4.8 claims per 100 drives**, 2.7× what the datasheet AFR implies. Workload stays far inside the 550 TB/yr rating and doesn't predict failure (0.95× per doubling). |
| **Scheduled + monitored replacement** | A 5-year simulation of the 366,065 drives in service, with each drive's life model and the measured alarm behaviour, compares four policies. At Cf/Cp = 10, replacing on age alone cuts unplanned failures 56 % and cost 34 %; replacing on the SMART alarm cuts failures 78 % and cost 53 %. **Adding a schedule to monitoring only pays if the schedule is re-optimized for it**: the replacement ages for running to failure make the combination dearer than monitoring alone, while ages set for a monitored fleet (later, e.g. 6.3 → 11.5 y for ST12000NM0008) give the cheapest policy, 45 % of run-to-failure cost with 85 % fewer failures. Counting the alarmed drives that would have failed after the study, monitoring is the cheapest policy from Cf/Cp = 3; at Cf/Cp = 2 nothing beats running to failure. *Full history: the savings are smaller.* |
| **Prediction** | 7-day failure prediction from SMART on a held-out quarter ranks failing drives **about 180–200× better than chance** (PR-AUC 0.034 for gradient boosting, 0.039 for logistic regression; ROC-AUC 0.90) and flags **58 % of failures at least a day early** while flagging 0.5 % of healthy drive-days. The two models are statistically tied. *Full history: the two models are not tied. Logistic regression leads in every test year.* |
| **FMEA** | An AIAG-VDA FMEA for monitoring and system response, with frequency and monitoring rated from the data. Every drive-level cause is **High on frequency alone**, whatever SMART does; erasure coding is what makes that acceptable. Of the data-loss chains, 17+3 whole-group loss is Medium, 17+3 stripe loss from an unreadable sector High, and both 8+2 chains High. A 1-day rebuild plus scrubbing to about 2 × 10⁻¹⁷ unreadable reads per bit brings both 17+3 chains to Low; 8+2 stripe loss stays High. Rescored on the fault tree's measured inputs (a 4-day window, tome correlation, and pending sectors on a failure's tome-mates), 17+3 stripe loss is still High; the action plan's 30-day deadline and a 1-day rebuild bring it to Medium, and reaching Low takes a 21-day deadline. The RPN would rank the ST24000NM002H drive row above every data-loss chain. |
| **Fault tree** | Top event "data lost in a 17+3 group": 5,985 minimal cut sets, all of order four. With the measured repair window (3.0 days to a new drive, plus a day to fill it), tome dependence, a tome frailty fitted to the tomes seen with two drives down and the pending-sector chance measured on tome-mates, **4.6 × 10⁻⁶ per group-year** (2.5–7.9), about one event in 12 years across the fleet's 17,461 tomes (50 years before the check against the tomes), and 98 % of it through the stripe-loss branch (three drives down and a pending sector). Repairing every pending sector within **30 days** takes it to about 1 in a million (one event in 60 years). The measured correlation is equivalent to a common-cause beta factor of **5.1 × 10⁻⁶**; a generic handbook value of 1–5 % would predict several whole-group losses a year. Priced per tome with each drive at its own model's rates, today's segregated vaults (94 % of a tome one model) come to **8.0 × 10⁻⁶**, half of it in HUH721212ALN604's 440 tomes; mixing pods across vaults would cut that to a third, and replacing that one model to a half. With the 30-day deadline it is **2.0 × 10⁻⁶**, not 1, with 61 % in that model's tomes. Action 1's alarm already pulls pending drives within a week on most models, which takes the plan to **0.67 × 10⁻⁶**, if swaps copy the drive first rather than taking the slot out (0.07 to 2.8 between the two); replacing the model, one pod from each of its nine vaults in turn, halves that. |
| **Qualifying a model** | A sequential demonstration test (accept at 1 % a year, reject at 2 %, 10 % risks). With this fleet's clustered failures the textbook test **accepts a bad model 25 % of the time**; corrected for dispersion it holds its risks and still needs about 1,200 drive-years against 2,080 for a fixed test. Replayed on the year, it rejects ST24000NM002H in 18 days and accepts WUH722222ALE6L4 in 5, but accepts ST8000NM0055 on a third of start dates because its failures came in the April sweep. |
| **Burn-in** | The early-life excess lasts two weeks (2.8 % a year against 0.99 % afterwards). The best burn-in, 14 days, costs **39 idle drive-years per failure caught**: a failure in service would have to cost about 8 new drives for it to pay. It would catch 0.9 % of the year's failures and none of ST24000NM002H's. Mixing new drives into existing groups is the cheaper control. |
| **Failure or retirement** | With retirement treated as a competing risk, **13.0 % of drives fail in service by age 8** and 6.8 % are retired; treating retirement as censoring says 13.6 %, so the life models stand. Past 8 years most drives are retired, which caps lifetime in-service failure near 13 %. |
| **Data requirements** | A FRACAS specification: twelve fields Drive Stats lacks, each tied to the analysis it limits. A reason-for-removal code alone would settle whether a recorded "failure" was a failure. |

<p>
<img src="reports/figures/02_bathtub_hazard_by_age.png" width="100%">
</p>
<p>
<img src="reports/figures/04_weibull_shape_by_model.png" width="49%">
<img src="reports/figures/07_age_replacement_cost_curve.png" width="49%">
</p>

## The special-cause story

A first pass on Q3 2026 alone found a failure process in statistical control. With a full year, the Laney u′-chart
flags 13 days. Investigating them showed what a Backblaze "failure date" really is: the date a technician acted on a
drive, not the moment it broke.

![Special causes](reports/figures/12_special_causes.png)

* **Weekday cycle.** Physical failures don't know the day of the week, but recorded failures do: Tuesday's rate is
  1.82× Sunday's (F-test p = 2 × 10⁻⁷). SPC for this fleet should run on weekly totals, and every count model carries
  weekday terms.
* **Holiday shutdown, Dec 19 – Jan 4.** 37 failures in 17 days, a rate ratio of **0.17 (CI 0.10–0.30)**. January
  shows no catch-up, so some drives that would have been removed then were never recorded as failures at all.
* **April cluster, Apr 7 – May 3.** 675 failures, a rate ratio of **2.09 (CI 1.82–2.40)**, about 353 excess failures.
  It is fleet-wide (four of five datacenters significantly elevated, from ams5 at 1.7× to sac2 at 2.6×) and
  concentrated in older models of every manufacturer: HGST HUH721212ALN604 (3.0×) and HUH721212ALE604 (3.2×), Seagate
  ST8000NM0055 (3.6×), Toshiba MG07ACA14TA (2.4×).
* **Sweep or stress?** Backblaze counts removals for predicted failure as failures, so a proactive replacement sweep
  would look like this; so might a common stressor such as migration reads. They predict different evidence, and the
  evidence favors a sweep. Within drive model, April failures were **less often silent** (13 % vs 22 % had no media
  error beforehand, odds ratio 0.72, CI 0.54–0.96) and, when warned, **more often had a warning at least 90 days old**
  (odds ratio 1.38, CI 1.05–1.82). An event study of retirement batches finds no effect on their datacenter's failure
  rate in any week from two before to two after, and phx1, with no April retirements, spiked like sac0. Only
  maintenance records can confirm it.
* **Silent exits.** About 7,700 drives left without a failure flag, mostly in retirement batches (1,968 ST8000DM002 in
  one January week). They are right-censored, not failures, and they are not the models that spike in April.
* **Sensitivity.** Re-fitting every Weibull model with the April removals censored, **7 of the 8 wear-out findings
  remain significant**; only ST14000NM001G drops to a constant hazard.

## Planning and monitoring

![Forecast backtest](reports/figures/13_forecast_backtest.png)

* **Forecasting next year's failures** (Meeker, Escobar & Pascual, ch. 15). Each surviving drive's conditional
  probability of failing in the horizon, given its age, is summed over the fleet, with each model's Weibull (or
  constant-rate) parameters drawn from their sampling distribution. A **backtest** fit on October–March forecast
  2,374 failures for April–September against 2,696 actual: the shortfall is about the April cluster's excess, which
  no life model could foresee. The textbook interval assumes drives fail independently and held for only 75 % of
  models; a dispersion-calibrated interval (quasi-Poisson, dispersion estimated from the training weeks only)
  contains the fleet total and reaches 81–85 % per model. Fit on the full year, the forecast for October 2026 –
  September 2027 is **~6,040 failures (90 % PI 5,470–6,640)** if nothing is replaced: MG07ACA14TA alone rises from 422
  to ~990. About 5,120 if the April removals were a one-off sweep.
* **Alarm limits** (SMART, SFF-8035i / ATA). The SMART standard gives each attribute a raw count, a normalized value
  and a manufacturer threshold, and the drive raises its own alarm when the normalized value reaches the threshold.
  Those thresholds are firmware settings that Drive Stats does not record, so I set host-side limits on the raw
  counts instead: YELLOW at the 90th and RED at the 98th percentile of each model's readings, validated against
  failures. On SMART 5 + 197 + 198 the 90th
  percentile is zero for 14 of 20 models, so YELLOW means "any media error" (74 % of failures caught 1–30 days ahead,
  median lead 140 days, 4.8 % of drive-days flagged), while the 98th ranges from 0 to 4,992 sectors by model. **Per-model
  RED limits beat a single fleet-wide limit**: fewer alarms (1.6 % vs 1.8 % of drive-days), nearly the same catch (59 %
  vs 60 %), higher precision (2.8 % vs 2.4 %).
* **P-F interval** (RCM). After a clean first media error, 3.4 % of drives fail within 30 days, 7.4 % within 90 and
  12 % within 180. The shortest intervals are short: 12 % of the drives that failed did so within a week, which by the
  RCM rule (inspect at no more than half the P-F interval) would call for polling every 2–3 days. Measured directly, it
  matters much less: an alarm usually stays on once raised, and reading SMART weekly instead of daily loses only 2 points
  of catch rate (see [Does condition monitoring work?](#does-condition-monitoring-work-and-for-which-drives)). **24 % of failures never show a media
  error** (from 10 % for HGST to 30 % for Toshiba): for those failure modes condition monitoring is not an applicable
  task, and redundancy and age replacement are the only levers.
* **Temperature** (Arrhenius). Raw AFR is highest above 45 °C, but the hottest drives are concentrated in a few
  high-failure models. Within model, datacenter and age the activation energy is −0.02 eV (CI −0.29 to +0.26): at most
  1.37× more failures at 40 °C than at 30 °C, where the common 0.7 eV assumption would predict 2.35×.

* **A recommended monitoring policy, scored.** The rule tiers from a drive-fleet monitoring reference (pending or
  offline-uncorrectable > 0, reported-uncorrectable > 0, reallocation growth, CRC errors, temperature, load cycles)
  were each scored on the same outcome. **Growth beats level**: a reallocated count that rose in the last week runs at
  51× the base rate, against 11× for any count above zero. High tier + growth catches 76 % of failures 1–30 days
  ahead while flagging 3.4 % of drive-days, better than the YELLOW limit on every measure. CRC errors behave as the
  cable check they are (0.5 % of failures), and "5 °C above peers" is noise (1.2×). *By experiment:* judged on cost
  over a year, on drives that start clean, adding the growth signal does not pay: it swaps more drives than the
  failures it catches are worth ([docs/alarm-doe.md](docs/alarm-doe.md)).
* **Two failure modes** (Meeker §23.1, GLFP). Where drives are observed young, a defective subpopulation plus a
  wear-out Weibull replaces one Weibull. ST16000NM001G: 3.7 % defective (CI 2.7–5.1 %), median early failure at
  130 days, then wear-out at β = 4.4 (ΔAIC 81 over one Weibull, which had called it infant mortality with a B10 of
  43 years). ST24000NM002H needs no second mode.

<p>
<img src="reports/figures/15_pf_interval_alarm_limits.png" width="100%">
</p>

## Spares: how many drives to hold

![Spares provisioning](reports/figures/34_spares_provisioning.png)

The forecast says how many failures to expect; a stockroom needs to know how many spares cover the wait for a
resupply. [`spares.py`](src/bbrel/spares.py) sets a base stock S per pool of interchangeable drives: every failure
is replaced from stock and reordered, the order arrives a lead time later, and the pool runs short when the failures
in one lead time exceed S. The service level is the share of lead times with no shortage. Lead time isn't in the
data, so it is swept from 1 to 12 weeks.

* **Demand is burstier the longer the wait.** A Poisson count has variance equal to its mean. Per drive model,
  weekly failures have 2.0× that, and the ratio grows with the window, because bad weeks follow bad weeks: 3.2× over
  4 weeks, 5.0× over 12. For the whole fleet it is 13× weekly and **40× over 4 weeks**: models fail together (the
  April sweep hit 13 of them). A stock sized from weekly dispersion, or from Poisson demand, is too small.
* **Stock for next year, 4-week lead time, 95 % service.** The forecast gives 463 failures per lead time. One stock
  per model needs **799 drives** (0.22 % of the fleet); a Poisson calculation says 644, which is 155 short. At 99 %
  service, 1,032. The largest single stock is MG07ACA14TA: 76 failures expected per lead time, 103 spares.

  | Lead time | Expected failures | One stock per model | per capacity | for the fleet | per model, Poisson |
  |---|---|---|---|---|---|
  | 1 week | 116 | 248 | 208 | 184 | 205 |
  | 4 weeks | 463 | **799** | 734 | 707 | 644 |
  | 12 weeks | 1,389 | 2,103 | 2,027 | 2,016 | 1,699 |

* **Pooling saves little, because models fail together.** If the models' demands were independent, one fleet-wide
  stock would need only 528 drives at 4 weeks: 65 of safety stock against 336 for per-model stocks. Measured, it
  needs 707, a safety stock of 244. Pooling removes 27 % of the safety stock, not the 81 % that independence
  promises, and only 12 % at a 12-week lead time. Drive Stats doesn't say which models can stand in for each
  other, so these are design options.
* **Backtest.** Stocks set from data to 31 March, scored on every lead-time window from April to September
  (target: 5 % of windows short):

  | Stock set from | 1 week | 2 weeks | 4 weeks | 8 weeks |
  |---|---|---|---|---|
  | Last half-year's failure rate, Poisson | 11 % | 16 % | 24 % | 30 % |
  | The failure forecast, Poisson | 9 % | 12 % | 16 % | 17 % |
  | The forecast, with dispersion at the lead time | **5 %** | **7 %** | **9 %** | **7 %** |
  | The same, windows outside the April cluster | 3 % | 5 % | 5 % | 4 % |

  Each step matters: the forecast sees the fleet ageing, and the dispersion covers ordinary clustering. What is left
  is the April cluster, which no stock set in March could have anticipated; outside it the method meets its target.
  One fleet-wide stock does worse in the cluster (15–17 % of windows short at 1–4 weeks, none outside it), because a
  fleet-wide shock is exactly what pooling can't diversify.
* **Don't stock on last year.** The forecast expects 6,038 failures next year against 4,670 this year (+29 %) as the
  large models age into wear-out, so a stock sized on this year's rate starts a quarter short.

The stock covers recorded failures, which at Backblaze include proactive pulls. It uses the year's average
forecast rate, though wear-out models' demand rises through the year, and it sets a service level, not a
cost-optimal stock: Drive Stats has no prices.

## Batches, redundancy and the datasheet

![Data-loss risk](reports/figures/21_redundancy_loss_probability.png)

* **Batches.** Drive Stats has no lot field, so batches are approximated by install cohort (model + datacenter +
  install month) and by serial-number prefix. After age, failure rates differ between batches in most models, and
  the two proxies agree on the size (τ² ≈ 0.16–0.17); the effect survives censoring the April removals. But against
  shuffles within model, datacenter and age band, same-batch failures are not closer together in time.
* **Redundancy** (continuous-time Markov model, birth-death product form). Rebuild time is swept from 1 to 14 days
  because nothing in the data gives it; correlation is measured, not assumed: a shared gamma frailty with the batch
  τ², and a 4-week cluster at the April rate ratio. Rebuild time is the strongest lever an operator controls day to
  day (14 → 1 day cuts 17+3 risk ~2,600×); the [importance analysis](#which-redundancy-lever-and-which-drive-matters-most)
  ranks it against the others. At the datasheet error-rate limit, a fully degraded 8+2 rebuild of 20 TB drives has a 72 % chance of
  an unreadable sector, which is why scrubs and a third parity drive matter.
* **Datasheet vs field.** Datasheet MTBFs (2.5M h for nearly all models, so AFR 0.35 %) checked against vendor
  documents, sources in [`specs.py`](src/bbrel/specs.py). The median model runs at 3.0× its rating; even
  MG10ACA20TE at 1.3 years runs at 2.6×.
* **ISO 13374.** The pipeline maps onto the condition-monitoring chain: acquisition (`ingest`), manipulation
  (`prep`, growth and peer deltas), state detection (limits and policy), health assessment (7-day model),
  prognostics (Weibull, GLFP, forecast), advisory (replacement ages, spares, rebuild guidance).

* **Location** ([`docs/location.md`](docs/location.md), figures 66 to 73, 76 and 77). Since mid-2023 Drive Stats gives each
  drive's vault, pod and slot, and the tome (one slot across a vault's 20 pods) is the 17+3 group; a vault is
  (datacenter, vault id), since ids repeat across datacenters. Beyond batch frailty and fleet-wide clusters, a tome
  drive's failure raises its neighbours' short-term rate by κ = 1.12 (0.95–1.30), which multiplies the loss rate by
  about 1.4 (0.86–2.2). Same-pod same-day failures run 11× the background, but their drives were SMART-warned as
  often as single failures: removals batched into one visit. A failed drive's slot gets a new drive after a median
  of 1 day and a mean of **3.0 days**; with a day's fill, a whole tome (four down, independent rates with κ) is lost
  once in about 36,000 years across the fleet. A new drive put into a failed drive's slot fails **4.0×** (2.9–5.6) as often as a new-pod install, 13× in
  its first month; 42 slots had 3+ failures in 39 months against 17 expected. After a drive pulled on a SMART warning
  it is 2.9×, after any other failure 6.3×. Repricing the replacement policies with those ratios flips no clear
  comparison between triggers. Checked against the tomes, the fault tree was low: two drives down at once **118**
  times against 85 expected, three down twice against 0.32, which fits a tome frailty of variance 1.09 against an
  install batch's 0.49; and a rebuild's 17 survivors meet a pending sector 35 % of the time, not the 19 % the tree
  took from the 2015–26 prevalence.

## Which redundancy lever, and which drive, matters most?

![Redundancy levers](reports/figures/30_redundancy_levers.png)

The redundancy model above sweeps one thing at a time. Importance measures put everything on one scale
([`importance.py`](src/bbrel/importance.py); definitions from Dui & Wu, *Importance-Informed Reliability
Engineering*, ch. 1.5 and 2.3–2.4). The base case is a 17+3 group at the fleet's 1.36 % AFR, a 7-day rebuild, one
batch per group (τ² = 0.16) and one 4-week April-style cluster a year: 2.5 × 10⁻⁸ per group-year.

* **Levers on one scale.** The elasticity of the annual loss probability (the % change in risk per 1 % change in a
  parameter) ranks the levers; its share is the differential importance measure (DIM, Borgonovo & Apostolakis). For
  17+3: **AFR 4.0, rebuild time 3.0, batch correlation 0.7, cluster weeks 0.6** (DIM 48 %, 36 %, 8 %, 7 %). AFR and
  rebuild time enter as λ^(m+1) and W^m, so their elasticities grow with parity (5.0 and 4.0 for 16+4); correlation
  matters relatively more there too (1.1 for 16+4 against 0.4 for 8+2).
* **Over realistic ranges** (the tornado above), the drive model moves 17+3 risk from 0.005× (WUH722222ALE6L4,
  0.36 %) to 142× (HUH721212ALN604, 4.7 %), and rebuild time from 0.003× (1 day) to 7.9× (14 days). Mixing batches
  across groups halves the risk (0.44×), and no cluster takes it to 0.42×. For stripe loss from an unreadable sector,
  the error-rate class barely matters in 17+3 (elasticity 0.2: with three parity drives, reaching the all-parity-used
  state is the rare part), but it does in 8+2 (0.5): a 10⁻¹⁶ drive cuts stripe losses to 0.17×.

![Drive importance](reports/figures/31_redundancy_component_importance.png)

**Which drive matters most?** In a k-out-of-n group, the Birnbaum importance of a drive is the chance that exactly m
of the others are down, so that its state decides the group's. The loss rate is the sum over drives of failure rate
× Birnbaum importance. Put one unusual drive into an otherwise ordinary 17+3 group:

| Drive (AFR) | Group loss rate | Birnbaum | Criticality ≈ Fussell–Vesely | Risk reduction worth |
|---|---|---|---|---|
| Drive in its first 90 days after a SMART alarm (26 %/yr) | **4.6×** | 0.26× an ordinary drive | 5.0× | 5.7 |
| Worst large model (4.7 %/yr) | 1.5× | 0.72× | 2.5× | 1.9 |
| Best large model (0.36 %/yr) | 0.85× | 1.13× | 0.30× | 1.1 |

The measures disagree, and the disagreement is the point. **Birnbaum ranks the alarmed drive *lowest***: it depends
only on the other drives, and an alarmed drive's peers are healthy. It answers "which drive's reliability would
improve the group most at the margin". Criticality and Fussell–Vesely weight it by the drive's own unavailability
and rank the alarmed drive highest: it is involved in 5× an ordinary drive's share of loss events, and swapping it
for a perfect drive cuts the group's risk 5.7× (risk reduction worth). For deciding which drive to swap, those are
the right measures. Replacing on alarm protects the group as well as the drive.

**Degraded groups** (joint importance). The joint reliability importance of two drives, JRI(i, j) = P(m−1 of the
rest down) − P(m of the rest down), is positive here: one drive down makes every other drive about **720× more
important** (1,000× for 16+4, 1,100× for 8+2). Over a 7-day rebuild, a 17+3 group with one drive down loses data
with probability 9 × 10⁻⁹, with two down 8 × 10⁻⁶, with three down **0.44 %**. An 8+2 group with two down: 0.21 %.
So rebuilds of groups with two or more drives down should jump the queue, and planned work, including swapping an
alarmed drive, should wait until a degraded group is rebuilt: pulling a drive is a certain extra failure, while
leaving an alarmed one in adds about a 0.5 % chance of failure over the 7 days.

**How groups are filled** (the component-assignment problem, ch. 2.4). The loss rate is convex in the drives'
failure rates (λ⁴ for 17+3), so filling each group from one model gives more expected losses than mixing models
across groups, by Jensen's inequality. With the fleet's per-model AFRs (shrunk, so small models' noise doesn't
inflate the spread):

| Layout | Models mixed across groups | One model per group | One model and one batch per group |
|---|---|---|---|
| 17+3 | 1 (8 × 10⁻⁵ losses a year across 18,900 groups) | **11×** | **24×** |
| 16+4 | 1 | 33× | 121× |
| 8+2 | 1 | 4× | 6× |

With one model per group, two models, HUH721212ALN604 and ST24000NM002H, with 5 % of the drives, would carry half
the fleet's risk. Mixing models and batches across groups is free and worth an order of magnitude; it costs only
operational simplicity (one model per group makes capacity and replacement planning easier). Drive Stats doesn't
say how Backblaze fills its groups, so this is a design comparison, not a finding about its fleet.

## Latent sector errors: measuring what the datasheet only bounds

![Latent sector errors](reports/figures/33_latent_sector_errors.png)

The stripe-loss results above, and the FMEA's worst monitoring rating below, take the chance of an unreadable sector
from the datasheet: at most 1 per 10¹⁵ bits read. That is a limit, not a measurement. Drive Stats has a direct
proxy. SMART 197 counts **pending sectors**: sectors the drive failed to read, waiting to be rewritten or to read
back on a retry. While a sector is pending, reading it fails, so for a group with no parity left the question is
whether a surviving drive carries one on the day it is read ([`lse.py`](src/bbrel/lse.py)). 426,266 drives report
the counter (98 % of drive-days), and 28,254 of them showed a pending sector at some point.

* **1.26 % of drive-days carry a pending sector** over 2015–26 (95 % CI 1.23–1.28 %, with the drive as the sampling
  unit). The datasheet limit allows 10 % for the fleet's average 13.7 TB drive, so the field is **8× better than the
  bound**, equivalent to 1.2 × 10⁻¹⁶ per bit. The share has risen every year as the fleet aged: 0.77 % in 2021–22,
  0.99 %, 1.22 %, 1.64 % and **2.11 % in 2025–26**.
* **It is a model and age effect.** From 0.19 % (WUH722222ALE6L4) to **5.7 % (HUH721212ALN604)**; all 23 models
  with enough drive-days are below their datasheet bound (HUH721212ALN604's is 9.2 %). HGST drives run at 3.9 %;
  Seagate, Toshiba and WDC at 0.8–1.0 %. By age: 0.36 % in the first year, 0.67 % at 1–3 years, 1.9 % at 3–5,
  3.2 % at 5–7 and 4.0 % past 7. New episodes start at 2.7 per 100 drive-years (1.5–1.9 before 3 years, 4.1–4.9
  after).
* **Pending sectors stay pending.** Of 39,468 new episodes with 90 days of follow-up, 78 % were still pending after
  a week and **43 % after 90 days**; 39 % had cleared, and in 17 % the drive had failed. Prevalence is high because
  episodes are long, not because they are frequent: the onsets and durations seen reproduce 0.99 of the 1.26
  points with each episode capped at a year, and the rest is episodes that last longer.
* **What a critical rebuild meets.** Reading 17 surviving drives at the fleet's prevalence, **19 %** of rebuilds
  would meet a pending sector, against 93 % at the datasheet limit; for 8+2, 9.6 % against 72 %. That cuts 17+3
  stripe-loss events to a fifth: 6.7 × 10⁻⁷ per group-year, or one in about 69 years across 21,635 groups (8+2: 1.4
  a year). A group built from 17 HUH721212ALN604 drives would meet one 63 % of the time, another reason to mix
  models across groups. On the surviving tome-mates of an actual failure since July 2023 it is 35 %, the figure the
  fault tree now uses ([below](#a-fault-tree-for-data-loss)).
* **The repair deadline is the lever.** In steady state, prevalence is the onset rate times the mean time pending.
  If every pending sector were repaired (rewritten from parity) within a deadline, using the measured onset rate
  and episode durations:

  | Repair within | Drives carrying a pending sector | 17+3 rebuilds that meet one | 8+2 |
  |---|---|---|---|
  | as measured | 1.26 % | 19 % | 9.6 % |
  | 90 days | 0.39 % | 6.5 % | 3.1 % |
  | 30 days | 0.16 % | 2.7 % | 1.3 % |
  | 7 days | 0.05 % | 0.8 % | 0.4 % |

  The FMEA's target, a critical rebuild that gets through 95 % of the time, needs repair **within 63 days for 17+3**
  (180 days for 8+2). The fault tree, on today's higher rate and the tome-mates of a failure, needs 30 days for 1 in
  a million. This project's alarm policy already treats a pending sector as its top-tier alarm, and 23 % of drives
  with a pending or uncorrectable alarm fail within a year, so the trigger exists; what is missing is a deadline
  for acting on it.
* **In the FMEA**, the measurement moves 17+3 stripe loss from M10 to M5 and 8+2 from M8 to M4. Neither Action
  Priority changes (both High). Meeting the repair deadline takes both to M3, which makes 17+3 Medium at the 7-day
  rebuild and Low with a 1-day one; 8+2 stays High on frequency. On the tome-mates of an actual failure, where
  pending sectors are commoner, the same target needs 21 days ([below](#an-aiag-vda-fmea-scored-from-the-data)).
* **As the fleet ages** (figure 73, [`lse_projection.py`](scripts/lse_projection.py)). Two things moved differently.
  New episodes rose from 1.3 per 100 drive-years in 2020–21 to 3.8 in 2023–24, and have been level since: 3.1,
  then 3.5. What kept rising is how long they last: of the episodes that began in 2022–23, 33 % were still pending
  90 days later; of those that began in 2025–26, 52 %. Since a deadline caps the time pending, the onset rate is
  what sets it. At 2025–26's rate the FMEA's 17+3 target needs **45 days**, not the 63 that the 2015–26 average
  gives, and the fault tree needs 31.
  A regression on model and age, with each model's own slope, puts the fleet's onset rate at 5.1 in 2026–27 and 6.8
  in 2027–28 if exits and installs go on as in 2025–26; that would need 29 and 21 days for the FMEA, 19 and 13 for
  the tree. Retiring every drive at 7 years lowers it to 4.9 and 5.7 (30 and 25 days). Projecting the share of
  drive-days pending, the regression is close (within 6 % on the drive mix actually seen, 17 % high ex ante), but
  it has run high on onsets: **34 % high ex ante** for 2025–26, where holding the previous year's rate ran 11 %
  low. The drives that develop pending sectors leave first, so the age curve across models is steeper than any
  cohort's. The rate held and the regression bracket what is coming. The action plan's 30 days holds at the
  current rate; if onsets climb as the regression says, it would leave the tree at 1.3–1.4 in a million in 2026–27.

![Pending sectors as the fleet ages](reports/figures/73_lse_projection.png)

* **Why they stay pending** (figure 74, [`pending_episodes.py`](scripts/pending_episodes.py)). The mix of episodes
  didn't change it. A logistic regression of "still pending 90 days on" on onset year, model, age and the first
  day's count gives an odds ratio of **2.7** (2.4–3.0) for 2025–26 against 2022–23. Holding 2022–23's mix, the share
  pending at 90 days rises from 33 % to 56 %, more than the raw 52 %. It rose in all 11 large models with 100 or more
  episodes in both years, and in every datacenter Drive Stats names. What moved is where an episode ends: by 90
  days, 46 % had cleared in 2022–23 and 35 % in 2025–26, and in 20 % the drive had already been removed as failed,
  against 12 %. Drives removed while still pending stay under 1 %. So drives with a pending sector are kept in
  service longer, neither cleared nor pulled. The data can't say whether that is a policy or a backlog.
* **What a deadline costs.** At 2025–26's 11,603 onsets a year, acting on every pending sector still there after
  30 days means about **7,300 actions a year**, 20 per 1,000 drives in service; 21 days, 7,700; 63 days, 5,900. The
  choice between rewriting the sector and replacing the drive is easy. A drive still pending at 30 days fails within
  a year **31 %** of the time, against 1.5 % for its model, so replacing pays whenever an unplanned failure costs
  more than **3.4** planned swaps, well under this project's 10. Rewriting doesn't last either: 65 % of drives whose
  sector cleared start another episode within a year, against 2.7 % of drives that had none. In practice the
  deadline is a deadline for acting on the alarm the policy already raises: replace the drive.

![Why pending sectors stay pending, and what a deadline costs](reports/figures/74_pending_episodes.png)

* **What the counter can't see.** A sector that has gone bad but hasn't been read since isn't pending yet, so the
  true share is higher by whatever scrubbing hasn't found. Against that, a pending sector may hold no live data or
  read back on a retry. The count's unit differs by vendor, so only "any pending sector" is compared, never the
  count. Why sectors stay pending at Backblaze isn't in the data, and the deadline table assumes a repair removes
  the sector without changing how often new ones appear.

## Warranty

![Warranty](reports/figures/23_warranty.png)

Enterprise drives here carry a **5-year limited warranty from the vendor's ship date**, conditioned on a
**550 TB/yr workload** (Seagate's OEM and cloud-provider statement; Toshiba MG and WD Ultrastar datasheets); ST8000DM002 is
a desktop drive with a 2-year warranty and a 55 TB/yr limit. Drive Stats has no ship date, so the warranty clock runs from
power-on age, with 3- and 6-month shipping lags as sensitivity. Sources are in [`specs.py`](src/bbrel/specs.py).

* **Who pays, this year.** 46 % of failures came from drives past warranty, which were 28 % of the exposure. That is
  partly age mix, but not only: comparing each model with itself, drives fail **1.54× as often after expiry**
  (CI 1.47–1.61). With a 6-month lag the past-warranty share rises to 56 %.
* **Who pays, next year.** Splitting the failure forecast at each drive's expiry: **~2,240 in warranty, ~3,260 past
  it, ~540 in models whose ages can't be trusted** (8–12 TB drives launched in 2016–17, almost certainly past
  warranty). 34,400 drives lose coverage during the year. At Backblaze's own ~$14/TB, the past-warranty and
  unknown-age failures are about 48,000 TB of drives, **~$670,000** before labour.
* **That bill is a retirement decision.** MG07ACA14TA (~1,000), ST12000NM0008 (~630) and HUH721212ALN604 (~450) account
  for most of it: the same three models the replacement analysis already finds overdue. Steady retirement barely moves
  the total (~40 fewer failures at this year's rates), because Backblaze retires in campaigns, not drive by drive.
* **The manufacturer's side.** Summing the observed hazard over the first five years of age, the fleet makes
  **4.8 warranty claims per 100 drives** (4.6–5.0), 2.7× the 1.75 the datasheet AFR implies; 13 of 18 models are
  significantly above it. A vendor shipping 10,000 drives with this field profile should reserve for **423–536
  claims** (90 % prediction interval), not 175. Three quarters of ST16000NM001G's claims come in its first year:
  that is its 3.7 % defective subpopulation.
* **Warranty credit and retirement age.** A claim returns roughly one drive, about 8 % of a failure's cost when
  Cf/Cp = 10. Adding that credit moves the cost-optimal retirement age by at most 0.3 years and cuts the long-run
  cost by 0.3–4.8 %. Only when failures are cheap does warranty timing decide: for ST24000NM002H at Cf/Cp = 3, the
  optimum moves to exactly 5.0 years, retire at expiry.

![Workload](reports/figures/24_workload_vs_rating.png)

* **Workload, the second warranty dimension.** SMART 241/242 (LBAs written and read) give each drive's annualized
  workload for 15 models; three SAS models with impossible tails are excluded as having different counter units. No
  enterprise drive comes near 550 TB/yr (highest 99th percentile 373). The desktop ST8000DM002 sits right at its
  55 TB/yr limit, with 44 % of drives above it, years after its 2-year warranty ended.
* **Busier drives don't fail more often.** Workload is measured in the study's first 90 days and failures counted
  only afterwards, because measuring each drive over its own window is biased: drives that fail have shorter windows,
  which first made low-workload drives look 1.4× worse. Within model and age, the rate ratio is **0.95× per doubling
  of workload** (0.81–1.12, 11 models, 1,254 failures), and ST8000DM002 drives above their rating fail no more often
  (0.82×, 0.46–1.39).
* Seagate's OEM statement lets it charge **$50 for a return that tests within specification**. Backblaze counts
  proactive removals as failures, so some claims could come back no-fault-found; the data can't say how many.

## Does condition monitoring work, and for which drives?

![Condition monitoring by model and age](reports/figures/28_cm_applicability.png)

The alarm scores above pool every failure. Reliability-centered maintenance asks two narrower questions before
keeping an on-condition task (SAE JA1011; *Rules of Thumb for Maintenance and Reliability Engineers*, ch. 3): is it
**applicable** (a detectable potential failure, with a P-F interval long and consistent enough to act on at a
practical inspection interval), and is it **effective** (acting on it costs less than the failures it prevents)?
[`cm_efficacy.py`](src/bbrel/cm_efficacy.py) answers both from each drive's alarm history, using the recommended
policy above (pending or uncorrectable sectors, or reallocation growth) on the whole fleet.

* **Applicability depends on the drive model.** Of 3,731 failures, 78 % were preceded by the alarm. By model it runs
  from 96 % (HUH721212ALN604) down to **13 % for ST24000NM002H** (95 % CI 9–17 %): 87 % of that model's failures never
  showed a media error at all. It reports SMART normally (99.9 % of its drive-days); its failures are young (median
  1.15 years) and of a kind the counters don't see. That is the model the [early-warning screen](#which-models-are-really-worse-and-is-any-getting-worse)
  flags at 11× expected, and condition monitoring can't protect it: the levers are fleet-level (the screen, withdrawal,
  redundancy). Toshiba's MG08 family is the next weakest (61–74 %).
* **Wear-out warns, early failures don't.** The alarm precedes 46 % of failures under 3 months old, 56 % at 1–3 years,
  88 % at 5–7 and 95 % at 7–10 years. Within drive model, the odds of a warning rise 1.5× per doubling of age at
  failure (CI 1.35–1.70; unchanged without ST24000NM002H). This is RCM's textbook picture: on-condition tasks catch
  gradual degradation, not random or early-life defects. It also means monitoring and age replacement compete for the
  same failures, which is why their schedules have to be set together (next section).
* **Polling interval barely matters.** The catch rate when SMART is read only every k days, and an alarm must come at
  least L days before failure to be acted on:

  | Read every | act ≥ 1 day ahead | ≥ 7 days | ≥ 30 days |
  |---|---|---|---|
  | 1 day | 78.3 % | 76.0 % | 69.7 % |
  | 7 days | 76.2 % | 74.3 % | 68.3 % |
  | 30 days | 69.7 % | 68.1 % | 62.7 % |

  The short tail of the P-F curve suggested polling every 2–3 days, but an alarm, once raised, usually stays on, so a
  weekly read sees nearly all of them.
* **Stable over the year:** 76 %, 80 % and 79 % of failures caught in the second, third and fourth quarters.

![Acting on an alarm](reports/figures/29_cm_when_to_act.png)

**What an alarm means.** 16,058 drives raised their first alarm during the study (alarms already on at entry, and
those first seen on the failure day itself, are left out). Their failure rate, by time since the alarm:

| Days since first alarm | 0–7 | 7–30 | 30–90 | 90–180 | 180–365 | Never alarmed |
|---|---|---|---|---|---|---|
| Failures per drive-year | 41 % | 30 % | 22 % | 20 % | 14.5 % | 0.33 % |

So the risk decays but stays about 44× the baseline after six months: an alarm marks lasting damage. 16 % of alarmed
drives fail within a year (product-limit, censored at the drive's last day), and 13.7 % of the drives that survived
the first 30 days (the 30-day scoring's "false alarms") fail in the following 11 months.

**When replacing on an alarm pays.** Replacing costs Cp now; leaving the drive costs Cf with probability P(fail
within a year | alarm), against 0.33 % for its replacement. Replacing pays when Cf/Cp > 1 / (P − P₀):

* **Fleet:** P = 16 %, break-even Cf/Cp ≈ **6.4**.
* **By alarm type:** pending or uncorrectable sectors 23 % (break-even 4.3); reallocation growth alone 11 % (9.0).
* **By model**, from 41 % for ST12000NM0008 (break-even 2.5) and 32 % for MG07ACA14TA (3.2) to 5 % for MG08ACA16TA and
  MG11ACA24TE (~20) and 2 % for ST10000NM0086 (~50). MG08ACA16TA alone raised 3,335 first alarms, a fifth of the
  fleet's, and few of those drives went on to fail.

A single fleet-wide rule is therefore mis-calibrated: at a cost ratio near 10 it should replace on any alarm for
most models, but only watch (and keep out of a rebuild) a reallocation-growth alarm on MG08ACA16TA. The one-year
horizon is conservative; over a drive's remaining life the break-evens are lower.

**What it can't settle.** Backblaze counts SMART-driven pulls as failures, so some "caught" failures may be removals
the alarm caused. Caught and silent failures have the same weekday pattern (χ² p = 0.56), so the data can't separate
pulls from deaths, and the catch rates are best read as upper bounds.

**Is the catch drifting?** (figure 75, [`alarm_drift.py`](scripts/alarm_drift.py)). The FMEA's monitoring ratings
pool 2015–26, which could hide a decline. It hasn't declined; it has improved. Failures alarmed at least 7 days
ahead went from 57 % in 2019–20 to 76 % in 2025–26. Within the same model the odds rise by a factor of 1.50 a year
(1.47–1.54), and 1.41 with the failure mode held too. Of the 19-point rise, about half is fewer failures with no
precursor (35 % of failures, then 23 %) and half a better catch of those with one: **97 %** in 2025–26, which would
rate D1 M3 instead of the pooled M4. Failures with no precursor stay near 6 % (M10). The exception is
ST24000NM002H: 22 % in 2024–25, its first year with enough failures, and 15 % in 2025–26 (M9). The caveat above
matters more here: if drives are increasingly pulled on the alarm, the rule's catch grows with the habit of acting
on it.

![Catch in time by year](reports/figures/75_alarm_drift.png)

## Scheduled replacement and condition monitoring, together

![Policy simulation](reports/figures/25_policy_simulation.png)

The replacement analysis and the alarm analysis each answer half of "how do we keep drives from failing in service?".
They overlap: a drive retired at its replacement age can no longer alarm or fail, and a drive swapped on an alarm
resets the clock for its age replacement. So I simulated them together ([`policy_sim.py`](src/bbrel/policy_sim.py)).

**How it works.** Each of the 366,065 drives in service on 2026-09-30 is one slot, followed for five years. The drive
in a slot fails at a time drawn from its model's life model, conditional on its current age (the same Weibull or
constant-rate models as the forecast); a replacement drive follows the fleet's observed failure rate by age. Under
**monitoring**, 76 % of failures are preceded by the recommended alarm (pending or uncorrectable sectors, or
reallocation growth), with a warning time drawn from the 1,762 measured ones (median 86 days), and healthy drives also
alarm at the measured 4.5 % a year; every alarm is acted on. Under **age**, the eight wear-out models are replaced at
their cost-optimal age T\*, and drives already past it are replaced in a campaign over the first year. Whichever comes
first happens, the slot gets a new drive, and the loop repeats. **Later age + monitoring** recomputes T\* for a fleet
that is monitored: a failure there costs 0.76·Cp + 0.24·Cf on average, not Cf, so it pays to wait longer.
Three replications per setting; the Monte Carlo error is under 0.5 % of any cost.

* **Validation.** Running to failure gives ~5,900 failures in the first year, inside the forecast's 90 % interval
  (6,040, 5,470–6,640), which also carries parameter uncertainty. Failures then climb to ~13,900 in year 5 as the
  wear-out models age.
* **Each lever on its own** (Cf/Cp = 10): age replacement cuts unplanned failures by 56 % for 106,000 scheduled swaps,
  and costs 66 % of run to failure. Monitoring cuts them by 78 % and costs 47 %.
* **Together, the schedule has to move.** With the replacement ages set for running to failure, adding them to
  monitoring prevents the most failures (90 %) but costs 51 %, more than monitoring alone: the schedule retires drives
  the alarm would have caught anyway. Re-optimized for a monitored fleet, the ages roughly double for most models
  (HUH721212ALN604 6.3 → 15.3 y, ST12000NM0008 6.3 → 11.5 y; MG07ACA14TA's steep wall only moves to 7.8 y,
  ST24000NM002H 2.6 → 5.7 y), scheduled swaps fall from 99,000 to 40,000, and the policy is the cheapest at
  Cf/Cp ≥ 10: **45 % of run-to-failure cost, 85 % fewer unplanned failures**.
* **False alarms decide when monitoring pays.** Of 119,000 alarm swaps in five years, 82,000 are on drives that would
  not have failed. At Cf/Cp = 3, monitoring costs 4 % more than running to failure and age replacement alone is
  cheapest (94 %); at Cf/Cp = 2 nothing beats running to failure. But many "false" alarms aren't: an alarmed drive
  that survives the study still fails at 14.5 % a year (previous section). Holding that excess rate over the five
  years, 28 % of them would have failed within the horizon, so the dotted lines rerun the simulation with 0.72× the
  false alarms. Then monitoring is the cheapest choice from Cf/Cp = 3 (89 % of run-to-failure cost), and at
  Cf/Cp = 10 re-optimized ages with monitoring cost 41 % instead of 45 %.
* **What Backblaze's AFR would show.** Backblaze counts a proactive pull as a failure. Under monitoring its reported
  removals would rise from ~6,000 to ~24,000 a year while unplanned failures fall to ~1,400–2,800. A rising AFR can
  be a sign of better maintenance, so reported AFR should be split into failures and pulls.

## Which models are really worse, and is any getting worse?

![Shrunk model ratios](reports/figures/26_shrunk_model_ratios.png)

Raw AFR ranks models badly for two reasons: it mixes how good a model is with how old its drives are, and a small
model's AFR rests on a handful of failures. The "best" model, ST12000NM000J at 0.19 %, is two failures.
[`shrinkage.py`](src/bbrel/shrinkage.py) fixes both, with methods from reliability data banks and from drug-safety
signal detection.

* **Age standardization.** A model's expected failures are its drive-years in each half-year age band times the
  failure rate of *the other models* at that age. Leaving the model out matters: WUH722222ALE6L4 is most of the
  1.5–2.5-year exposure and would otherwise be its own yardstick.
* **Empirical Bayes shrinkage** (gamma-Poisson: the generic-prior update of Modarres et al., *Reliability and Risk
  Analysis*, §5.6, with the prior fitted to the data as in DuMouchel 1999). The fitted prior is worth about 1.2
  expected failures, so a model with hundreds of failures doesn't move and one with three does. ST12000NM000J's 0.19 %
  becomes **0.33 % (0.08–0.73 %)**, still better than its age peers (0.40×, CI 0.10–0.90), but nobody should quote
  0.19 %. ST8000NM000A (1 failure) drops from 3rd to 6th on shrinkage alone.
* **Age moves the ranking more than shrinkage does.** HUH721212ALE600, 7.3 years old with a raw 0.81 %, fails at
  **0.26× its age peers**, about 0.33 % at the fleet's age mix. MG07ACA14TA, overdue for replacement, is 0.60×: worn
  out, not a bad model. MG08ACA16TA's respectable 0.84 % is 1.19× (1.07–1.32) what drives its age do.
* **Validated forward.** Rates estimated on October–March predicted April–September failures. For the 23 models with
  fewer than 20 first-half failures, shrinkage cut the mean absolute error 9 % (2.22 → 2.02 failures); for large
  models it changes nothing, as it shouldn't.

![Early-warning screen](reports/figures/27_early_warning_screen.png)

**A monthly early-warning screen.** The control chart watches the whole fleet and the Weibull fits need a year of
data; a reliability team also needs to know each month whether any model is failing out of proportion. This is the
disproportionality analysis drug-safety agencies run on adverse-event reports (proportional reporting ratios, Evans et
al. 2001; shrunk ratios, DuMouchel 1999 and Norén et al. 2013), which vehicle-defect surveillance borrows.

* Every month, each model's failures over the last three months are compared with the count expected for drives of
  the same ages. The age profile comes from earlier months only, without the model itself. **The level comes from the
  other models in the same window**, so fleet-wide recording effects (the holiday, the April sweep) cancel. A model is
  flagged when the 5th percentile of its shrunk ratio is above 1.
* **Backtested:** a flag is confirmed when the *next* three months also show excess (exact 95 % bound). Of 48 flags
  from January to June, **79 % were confirmed**, and the screen caught 83 % of the model-quarters that were in excess.
  Keeping the earlier months' level instead lets the April sweep in (11 flags in May against 7) and confirms 75 %.
* **Shrinkage hardly changes the alarms.** The usual minimum of three failures does most of that work; the one raw
  flag that shrinkage removed (ST16000NM002J, 4 failures against 1.3 expected) was not confirmed. In this fleet
  shrinkage matters for estimates and rankings, not for flags.
* **What it sees that the year-long fits don't.** ST24000NM002H is flagged every month, at 4–7× its age peers until
  June and 11–12× since July as its own three-month AFR rose from 2.9 % to 4.8 %. Two large models are new:
  **WUH721816ALE6L4** from July (1.4–1.9×; its Weibull fit already shows wear-out) and **MG10ACA20TE** from August. The
  Weibull fit calls MG10ACA20TE constant-hazard and the forecast uses a constant 0.9 %, but its own rate doubled from
  0.46 % (Nov–Jan) to about 1.0 % since April and stayed there while its age peers didn't. It belongs on the watch
  list before the next forecast.

## An AIAG-VDA FMEA, scored from the data

![FMEA worksheet](reports/figures/32_fmea_worksheet.png)

An FMEA's ratings are usually a team's judgement. Here every frequency and monitoring rating comes from a measured
rate or catch rate ([`fmea.py`](src/bbrel/fmea.py)). The method follows the AIAG & VDA FMEA Handbook (2019), as
given in SAE J1739-2021.

* **Which FMEA.** The design FMEA's detection rating scores verification before release, which field data can't
  see. The handbook's supplemental **FMEA for monitoring and system response (FMEA-MSR)** scores faults that happen
  in service, are caught by a monitor and answered by the system. That is this fleet: SMART is the monitor and a
  planned swap the response, and the erasure code detects a lost drive and rebuilds it. FMEA-MSR rates severity (S),
  frequency (F) and monitoring (M), and ranks the risks with Action Priority (AP) instead of the RPN.
* **Scope and structure (steps 1–3).** The fleet in service as measured, stored in 17+3 groups with a 7-day rebuild,
  SMART read daily and a drive swapped on its first alarm. Structure: fleet → erasure-coded group → drive. Functions:
  keep customers' data; a group survives three lost drives and rebuilds within 7 days; monitoring warns at least 7
  days before a drive fails, the time a planned swap needs. 8+2 groups are rated alongside as the design alternative.
* **Rating scales.** The handbook leaves each company to write its own examples into the scales; these are this
  project's ([`fmea_scales.csv`](reports/tables/fmea_scales.csv)). S runs from 10 (permanent loss of customer data)
  through 7 (a group with no parity left) and 5 (an unplanned drive failure: reduced parity until rebuilt) to 4 (a
  planned swap with full redundancy). F is the probability per drive or group over a 5-year service life (F8 is
  5–10 %, F5 0.1–1 %), and below 0.1 % the expected count across the fleet (F2 is fewer than one). M is the share of
  occurrences detected and answered in time (M3 is 95–99 %, M10 under 10 %).

| | Cause → effect | S | F | M | AP | RPN | Basis |
|---|---|---|---|---|---|---|---|
| D1 | Media degradation with a SMART precursor → unplanned failure | 5 | 8 | 4 | **H** | 160 | 5.0 % of drives in 5 years (AFR 1.41 %, 73 % of failures with a media-error precursor); 93 % of those alarmed at least 7 days ahead |
| D2 | Failure with no SMART precursor (heads, electronics) → unplanned failure | 5 | 6 | 10 | **H** | 300 | 1.9 % in 5 years (27 % of failures); 6 % alarmed in time |
| D3 | Early-life defect (first 3 months) → unplanned failure | 5 | 5 | 9 | **H** | 225 | 1.15 % AFR in the first 3 months, 0.29 % of drives; 22 % alarmed in time |
| D4 | Wear-out, drive kept past 5 years → unplanned failure | 5 | 9 | 5 | **H** | 225 | 2.60 % AFR past 5 years, 12 % over 5 more years; 88 % alarmed in time |
| D5 | Design weakness, ST24000NM002H (highest AFR, lowest catch) → unplanned failure | 5 | 9 | 9 | **H** | 405 | 3.4 % AFR, 15 % in 5 years; 17 % alarmed in time |
| G1 | 17+3 group with all parity in use → whole group lost | 10 | 3 | 2 | M | 60 | 1.5 groups in 5 years reach that state; 0.46 % lose another drive before the 7-day rebuild ends |
| G2 | 17+3 group with all parity in use → stripe lost to an unreadable sector | 10 | 3 | 10 | **H** | 300 | reading 17 × 20 TB at the datasheet's 10⁻¹⁵ per bit meets an unreadable sector 93 % of the time |
| G3 | 8+2 group with all parity in use → whole group lost | 10 | 5 | 2 | **H** | 100 | 127 groups in 5 years (0.29 % of groups); 0.22 % lose another drive |
| G4 | 8+2 group with all parity in use → stripe lost | 10 | 5 | 8 | **H** | 400 | an unreadable sector 72 % of the time |

The drive-level rows overlap: one failure can be early-life, a weak model's and silent at once.

* **Every drive-level cause is High, and monitoring can't change that.** At a fleet's frequencies (F5–F9 over a
  5-year life), the AP table returns High for a severity-5 effect whatever M is. AIAG-VDA then requires the team to act
  or to document why the current controls suffice, and the design answer is already in place: erasure coding holds
  a drive failure's effect to S5 instead of data loss. What M does show is where SMART carries the load (93 % of
  failures with a media-error precursor, and 88 % of failures past 5 years, are alarmed in time) and where it can't
  (6 % of failures without one, 22 % in the first 3 months, 17 % of ST24000NM002H's). Those need controls that don't
  depend on SMART: model choice, and spreading weak models across groups (the importance analysis above).
* **Data loss is where monitoring and response decide the priority.** 17+3 whole-group loss is Medium: 1.5 groups
  in 5 years would have all parity in use, and 99.5 % of those finish the rebuild before another drive fails. Stripe
  loss is High at the same frequency: a rebuild that reads 340 TB at the datasheet limit of 10⁻¹⁵ per bit almost
  always meets an unreadable sector. In 8+2, 127 groups in 5 years would reach that state, and both chains are High.
  Of the nine rows, eight are High and one Medium.
* **Step 6: re-rating after the actions the analysis can quantify** (group chains only; no drive-level action moves
  a High):

  | Chain | Now | 1-day rebuild | 1-day rebuild and scrubbing |
  |---|---|---|---|
  | 17+3 whole group lost | M (F3, M2) | **L** (F2, M1) | L |
  | 17+3 stripe lost | H (F3, M10) | M (F2) | **L** (M3) |
  | 8+2 whole group lost | H (F5, M2) | **M** (F4, M1) | M |
  | 8+2 stripe lost | H (F5, M8) | H (F4) | **H** (F4, M3) |

  After the actions, six rows are High, one Medium and two Low. Scrubbing here means holding the effective
  unreadable-sector rate to 1.9 × 10⁻¹⁷ per bit for 17+3 (4.0 × 10⁻¹⁷ for 8+2), so that a critical rebuild gets
  through 95 % of the time. The
  [pending-sector measurement](#latent-sector-errors-measuring-what-the-datasheet-only-bounds) turns that into
  a deadline: repair pending sectors within 63 days (180 for 8+2). The worksheet keeps the datasheet limit, the
  conservative rating; on the measurement the two stripe chains are M5 and M4, with the same priorities. 8+2 stripe
  loss stays High because at F4 the table asks for reliable monitoring (M1) even to reach Medium; the layout has to
  change. The worksheet also keeps the 7-day rebuild it was scoped with; the measured time to a new drive, plus a
  day's fill, is 4 days ([`docs/location.md`](docs/location.md)), and the fault tree below uses it.
* **Rescored on the fault tree's measured inputs** (the second block of figure 32). The worksheet's group chains
  take an assumed 7-day rebuild, an install batch's frailty, independent failures and the datasheet's unreadable-
  sector rate. The fault tree replaced each with a measurement: 3.0 days to a new drive in the slot plus a day to
  fill it, a tome frailty of variance 1.09, the tome dependence κ = 1.12, and a 35 % chance that a 17-drive read of
  a failure's surviving tome-mates meets a pending sector. Rescored on the same model as the tree, which it
  reproduces exactly for 17+3:

  | Chain | As scoped | Measured | 30-day repair deadline | 1-day rebuild and 30-day deadline |
  |---|---|---|---|---|
  | 17+3 whole group lost | M (F3, M2) | M (F3, M2) | M | **L** (F2, M2) |
  | 17+3 stripe lost | H (F3, M10) | H (F3, M6) | H (M4) | **M** (F2, M4) |
  | 8+2 whole group lost | H (F5, M2) | H (F5, M2) | H | **M** (F4, M1) |
  | 8+2 stripe lost | H (F5, M8) | H (F5, M6) | H (M3) | **H** (F4, M3) |

  The shorter window and the stronger correlation nearly cancel: 0.23 17+3 groups a year reach all parity in use,
  against 0.31 as scoped, and 0.56 % of them lose another drive before the window closes (0.46 % at 7 days). The
  stripe chain is where measuring helps: 35 % of critical rebuilds meet a pending sector, against 93 % at the
  datasheet limit, so M10 becomes M6. The 30-day deadline brings that to 6.8 % (M4), just short of M3; **21 days**
  is the longest that gets 95 % of critical 17+3 rebuilds through (50 for 8+2), and with a 1-day rebuild it makes
  17+3 stripe loss Low. The worksheet's own 63 days came from the fleet's 2015–26 prevalence; the tome-mates of a
  failure carry more pending sectors than that. 8+2 stripe loss stays High on every input.
* **AP and RPN disagree on what comes first.** The RPN ranks ST24000NM002H's drive row (405, severity 5) above every
  data-loss chain, including 8+2 stripe loss (400, severity 10), and puts 17+3 whole-group loss (60) last although
  its severity is 10. Multiplying three ordinal scales lets frequent, moderate chains overtake rare, severe ones; the
  AP weighs severity first, then frequency, then monitoring.

## A fault tree for data loss

![Fault tree](reports/figures/36_fault_tree.png)

The FMEA works bottom-up from causes. A fault tree works top-down from the event that must not happen:
**customer data lost in a 17+3 group** ([`fta.py`](src/bbrel/fta.py)). Two branches can be quantified from the data.
*Whole group lost*: four or more of the 20 drives down together. *Stripe lost*: three down, and a pending sector on
one of the 17 survivors. A third branch is drawn as undeveloped, because nothing in Drive Stats can quantify it:
an enclosure, power or cooling event that takes several drives at once, a software or firmware defect, operator
error, the loss of a site.

* **5,985 minimal cut sets, all of order four**: 4,845 sets of four drives, and 1,140 sets of three drives plus the
  pending-sector event. No single, double or triple failure loses data, which is the design's defence in depth
  stated as a number.
* **Top event: 4.6 × 10⁻⁶ per group-year** (2.5–7.9), about one event in 12 years across the fleet's 17,461
  tomes, with the measured correlation included: a tome frailty of variance 1.09, 2.6 cluster weeks a year and the
  tome dependence κ = 1.12, from [`docs/location.md`](docs/location.md). A drive is down for the measured 3.0 days
  until a new drive reports in its slot, plus a day to fill it. The cut-set arithmetic reproduces the Markov model
  to within 0.3 % for whole-group loss and 0.6 % for stripe loss.
* **Checked against the tomes** (figure 71). Losses are too rare to count, but the tree's lower rungs aren't. In
  49,578 tome-years a failure found another tome drive still down 118 times, against 85 from the tree's earlier
  inputs (1.39×, 1.01–1.79 resampling vaults), and three down twice, against 0.32. Each model's own failure rate
  each year doesn't explain it (78 expected). Fitted to the count of two down, a tome's drives share a frailty of
  variance 1.09 (0.72–1.51), more than twice an install batch's 0.49. The stripe branch's other input moved too: a
  rebuild reading 17 surviving tome-mates meets a pending sector 35 % of the time (30–39 %), against the 19 % the
  tree took from the 2015–26 prevalence. Most of that is pending sectors growing more common since; the rest, 1.13×
  the same model's rate that day, is shared with pod-mates that hold none of the tome's data. Before the check the
  tree gave 1.2 × 10⁻⁶ and 50 years; at the assumed 7-day rebuild, the fleet's drives ÷ 20 as groups and no κ,
  2.9 × 10⁻⁶ and 16 years.
![The fault tree checked against the tomes](reports/figures/71_tome_overlap.png)

* **98 % of it is the stripe branch.** A stripe loss is far smaller than a group loss, but it is where the frequency
  is: the pending-sector event has a Fussell–Vesely importance of 0.998, against 0.15 for any one drive. The
  repair deadline for pending sectors is the highest-leverage action on the tree.
* **A 30-day repair deadline** (figure 72). Since July 2023, 63 % of pending-sector episodes were still pending after
  30 days and 24 % after a year. If every pending sector were repaired within D days, a 17-drive rebuild after a
  tome failure would meet one 7 % of the time at 30 days instead of 35 %, and the top event would be
  **0.96 × 10⁻⁶** (0.5–1.8), one event in about 60 years. 31 days is the longest deadline that keeps it at 1 in a
  million; the 63 days the FMEA's rebuild target asks for leaves 1.6 × 10⁻⁶, and a week 0.35 × 10⁻⁶. Whole-group
  loss sets a floor, 7.3 × 10⁻⁸, that no deadline moves. The deadline scales the pending rate against the 1.66 % of
  drive-days observed in the window; against the steady-state formula's 2.4 % it would buy more (49 days for 1 in a
  million). Details in [`docs/location.md`](docs/location.md).
* **If pending sectors keep getting commoner** (figure 73). The tree's chance of meeting a pending sector comes from
  July 2023 to September 2026, when episodes began at 3.45 per 100 drive-years; 2025–26's 3.51 keeps the 30-day
  deadline. At the 5.1 a model-and-age regression projects for 2026–27 (it ran 34 % high a year ahead), 30 days
  would leave 1.36 × 10⁻⁶, one event in 42 years, and 19 days would be needed for 1 in a million; at 2027–28's 6.8,
  13 days ([above](#latent-sector-errors-measuring-what-the-datasheet-only-bounds)).

![A repair deadline for pending sectors](reports/figures/72_pending_deadline.png)

* **Common cause.** Correlation multiplies whole-group loss by 53 and stripe loss by 9.3. Expressed as the beta
  factor of the textbook common-cause model, in which a fraction β of each drive's failures takes the whole group
  down at once, that is **β = 5.1 × 10⁻⁶**. A generic β of 1–5 %, a range commonly assumed for redundant
  equipment sharing an environment, would predict 2 to 12 whole-group losses a year in a fleet this size. The
  measured correlation is three to four orders of magnitude smaller, because batches and clusters raise drives' failure rates
  together without failing them at the same instant. The shared-instant causes sit in the undeveloped branch, and
  the standard defence against them is separation: Backblaze describes its Vault design as putting each of a
  group's 20 drives in a different storage pod.
* **Mixing models across a vault** (figure 76, [`model_mixing.py`](scripts/model_mixing.py)). A tome takes its
  models from its vault's pods, and a pod holds one model, so 94 % of a tome's drives are one model. Data loss is
  convex in a tome's failure and pending rates, so concentrating weak drives costs more than the fleet average
  shows. Priced per tome, with each drive at its model's failure rate and pending-sector share since July 2023
  (the cut-set sums are exact for unequal drives, and equal drives give the tree's numbers exactly):
  * **Recalibrated with the models in.** Model rates alone explain 76 % of the tomes seen with two drives down; the
    shared frailty left over has variance 0.32, against the tree's 1.09, and the base chance of meeting a pending
    sector is set so that its failure-weighted mean is the measured 35 %. The tomes as they stand reproduce the
    observed two-down count and expect 0.82 three-down events (2 seen; the tree said 0.72).
  * **The tree was low.** As they stand, the 15,402 full tomes come to **8.0 × 10⁻⁶** per tome-year, about one
    event in 8 years, against the tree's 4.6 × 10⁻⁶: weak models carry both more failures and more pending sectors.
    **HUH721212ALN604's 440 tomes carry 49 %** of the fleet's data-loss frequency, at 1.4 × 10⁻⁴ each.
  * **Mixing pods across a datacenter's vaults** cuts it to a third: 2.7 × 10⁻⁶ if pods are shuffled at random, 2.4
    if dealt so each vault gets as many models as it can (one event in 24–27 years). Today's vaults are already
    nearly as segregated as sorting by model would make them (96 %).
  * **Replacing the 9,328 HUH721212ALN604 drives** with average ones halves it, to 4.0 × 10⁻⁶.
  * **Under the 30-day deadline** (the read's chance of a pending sector at 6.7 %, refitted the same way), the
    tomes as they stand come to **2.0 × 10⁻⁶**, one event in 33 years, not the tree's 1 in a million, and
    HUH721212ALN604's share rises to 61 %. Replacing it as well takes the fleet to 0.78 × 10⁻⁶ (one in 83 years);
    dealing the pods, to 0.41; both, 0.29. The action plan now replaces that model in 2027 (action 2), and
    asks that new vaults mix models (action 5).

  Holding the residual frailty after mixing is cautious, since some of it may be the model too. Moving pods means
  migrating data between vaults, which the data can't price.

![Mixing models across a vault's pods](reports/figures/76_model_mixing.png)

* **The action plan priced per tome** (figure 77, [`plan_pricing.py`](scripts/plan_pricing.py)).
  * **Action 1 is already a deadline.** The SMART alarm includes any pending sector, so on a model under the alarm
    policy a pending drive is pulled at the next weekly poll, 1 to 8 days after onset. Only the two watch-only
    models at 10:1 (MG11ACA24TE, ST10000NM0086) and ST24000NM002H keep the 30 days. Together the fleet comes to
    **0.67 × 10⁻⁶** per tome-year, one event in 97 years, against 2.0 for the 30 days alone; pulls within 15 days
    leave 0.89. Most of action 4's 7,300 replacements a year are action 1's.
  * **How a swap is done matters more than when.** Action 1 more than doubles removals (6,010 to 13,950 a year in
    the policy simulation, 2,890 of them unplanned). If a planned swap takes the slot out for a rebuild, drives go
    down 2.3 times as often and the plan comes to **2.8 × 10⁻⁶**, worse than the 30 days alone. If the swap copies
    the drive before pulling it, only the unplanned failures take a slot out and it is **0.07 × 10⁻⁶**. The two
    bound the plan; the tree's rates are today's removals, which already include Backblaze's current pulls.
  * **HUH721212ALN604, under the plan,** is still 47 % of the risk; replacing it takes 0.67 to 0.35.
  * **Which of its drives first.** 9,104 of its 9,328 drives sit in nine vaults built wholly of it. Taking one pod
    from each of the nine in turn reaches **80 % of the cut with 4,200 drives**, against 7,290 oldest pod first and
    6,445 vault by vault: tome risk is convex in the count of weak drives, so the first pods out of every vault
    are worth the most. A greedy search pod by pod does barely better (4,010). Over a one-year programme the order
    changes the expected events by under 0.001, so it is worth following because it costs nothing.
  * **It pays on failures alone.** The drives are one cohort, 7.1 to 7.9 years old (median 7.45), and the monitored
    replacement age at 10:1 is 7.6 years: 3,010 are past it now and 8,816 within six months. Replacing all of them
    now costs about 193 planned swaps more over five years than waiting for each to reach it (1.7 %), so age order
    buys nothing and the order can follow the data-loss risk.

![The action plan priced per tome](reports/figures/77_plan_pricing.png)

## Qualifying a drive model: a sequential demonstration test

![Reliability demonstration](reports/figures/35_reliability_demonstration.png)

How long must a new model run before it can be accepted, or rejected? [`demo.py`](src/bbrel/demo.py) sets the test up
as a reliability demonstration: accept a model that fails at 1 % a year, reject one at 2 %, with a 10 % risk of each
wrong decision. A fixed-length test needs 1,006 drive-years and accepts on 14 or fewer failures. Wald's sequential
test checks the evidence every day and stops as soon as it is decisive.

* **Clustered failures break the textbook test.** The test assumes failures arrive independently. Simulated with
  this fleet's clustering (variance 2.07× the mean), it rejects a good model 16 % of the time and **accepts a bad one
  25 % of the time**, against the 10 % designed. Dividing the log likelihood ratio by the dispersion (a
  quasi-likelihood test) restores the risks to 9 % and 8 %, at the cost of a test about twice as long.
* **Still much shorter than a fixed test.** The fixed test, widened the same way, needs 2,080 drive-years. The
  sequential test averages 1,200 at the two design rates and far less away from them:

  | True failure rate | Drive-years to a decision | 1,000-drive pilot | 5,000-drive pilot |
  |---|---|---|---|
  | 0.5 % | 683 | 249 days | 50 days |
  | 1 % (accept rate) | 1,202 | 439 days | 88 days |
  | 2 % (reject rate) | 1,189 | 434 days | 87 days |
  | 4 % | 299 | 109 days | 22 days |

* **Replayed on the year.** Started on 1 October, the test accepts 14 of the 28 models with enough exposure and
  rejects 13. ST24000NM002H is rejected after 18 days (355 drive-years, 12 failures); WUH722222ALE6L4 is accepted
  after 5 days (542 drive-years, 1 failure). MG09ACA16TE, at 1.8 % on 603 drive-years, never reaches a decision.
* **Replayed from 49 start dates**, a week apart: the 10 models at or under 1 % for the year are wrongly rejected
  on 0.8 % of starts, and the 12 at or over 2 % wrongly accepted on 4.4 %. Most of those are one model:
  **ST8000NM0055 (2.4 %) is accepted on a third of start dates**, because its failures were concentrated in the April
  sweep (3.6× its usual rate) and a test that misses April sees a better drive.
* **What a pass means.** The test assumes a constant rate, and a qualification pilot runs on young drives, so it
  demonstrates early-life reliability only. WUH721816ALE6L4 is accepted on 98 % of start dates and is on the
  early-warning watch list. Acceptance needs the monthly screen behind it.

## Would burn-in pay?

![Burn-in](reports/figures/37_burn_in.png)

Burn-in runs new drives before they carry data, so that early failures happen on the bench.
[`burnin.py`](src/bbrel/burnin.py) asks what it would catch and what it would cost. A burn-in of b days catches
F(b), the chance of failing by age b, and idles b drive-days of capacity, so the price of each failure caught is
b / F(b) idle drive-days.

* **The early excess lasts two weeks.** The failure rate is 2.8 % a year in the first 14 days (26 failures), 1.3 %
  from 14 to 30 days and 0.99 % for the rest of the first year. The IDEMA 0–3 month band averages this away.
* **The best case is a 14-day burn-in, at 39 idle drive-years per failure caught** (interval 21–79). It would
  catch 1 drive in about 1,000. Without the early excess the figure would be 101, so the excess makes burn-in 2.6×
  more efficient, and still poor. If an idle drive-year costs a fifth of a drive's price (five-year straight-line,
  an assumption: Drive Stats has no prices), a failure in service would have to cost more than **about 8 new
  drives** for burn-in to pay. In an erasure-coded fleet it costs a swap and a rebuild.
* **Fleet-wide:** burning in the 42,766 drives first seen at under two weeks old for 14 days would idle 1,639
  drive-years of capacity to move 42 failures, 0.9 % of the year's, onto the bench.
* **It wouldn't touch the worst model.** Three of the six models with enough young drives show an early rate about
  3× their later one (MG10ACA20TE, MG11ACA24TE and ST16000NM001G, the last on 10 failures). The two WDC models show
  none. ST24000NM002H had **no failures in its first 30 days** (169 drive-years) and 2.8 % a year afterwards: its
  problem arrives later, and silently.
* **The cheaper control is where new drives go.** A group filled entirely with brand-new drives runs at 60× the
  whole-group loss rate of a settled group for its first two weeks (the rate enters to the fourth power), which is
  2.3 years' worth of risk in 14 days. Mixing new drives into existing groups removes that for nothing.

The data begin when a drive first reports, so failures in any test Backblaze already runs are not seen; this is the
hazard that remains. The first week rests on 5 failures.

## Failure against retirement

![Competing risks](reports/figures/38_competing_risks.png)

A drive leaves service by failing or by being retired, whichever comes first: 4,670 failed this year and 6,594 were
retired. Every survival estimate above treats retirement as censoring, which answers "what share would fail by age
t if none were retired". The share that actually fails in service is the cumulative incidence, estimated with the
Aalen–Johansen estimator for left-truncated data ([`comprisk.py`](src/bbrel/comprisk.py)).

* **By age 8: 13.0 % have failed, 6.8 % have been retired, 80.2 % are still in service.** By age 5 the figures are
  4.5 %, 4.1 % and 91.3 %.
* **Retirement barely changes the failure estimate.** One minus Kaplan–Meier gives 13.6 % failed by age 8, against
  13.0 %: the censoring treatment overstates by 0.6 of a point. Per model, over the ages each was observed, the
  largest gap is 0.3 of a point. The life models, replacement ages and warranty figures stand.
* **Past 8 years it does matter.** Of the drives that reach 8, most are retired within the next year, so the share
  that ever fails in service levels off near 13 %, while a Kaplan–Meier curve keeps climbing to 18–19 % by 10
  years. A lifetime failure projection has to stop at the retirement age. Fewer than 1,000 drives are observed past
  8, so that tail is indicative only.
* **By model**, retirement is largest for MG08ACA16TE (9 % of drives over the ages observed), MG08ACA16TA (6 %) and
  WUH722626ALE6L4 (4 %, all within its first year).

The fleet curve joins different models at different ages (old ages are old models), so it describes this fleet this
year, not the life of one drive. A drive counts as retired if it left without a failure flag more than a week before
the data end.

## What the data would need: a FRACAS specification

Most limits of this analysis are missing fields, not missing methods. A failure reporting, analysis and corrective
action system (FRACAS) is the standard remedy, and this analysis shows which fields would pay for themselves. The
pipeline already covers reporting and analysis (the control chart, the early-warning screen, the special-cause
investigation). What Drive Stats cannot show is the loop closing: the cause found, the action taken, the result
verified.

| Field to record | Why: what it limits today | What it would unlock |
|---|---|---|
| Reason for removal: failed in service, or pulled on a warning | "Failure" mixes the two, and its date is the maintenance date: failures follow the working week and almost stop over the holidays | True failure dates; the catch rate and false-alarm rate of monitoring measured directly; whether April was a sweep |
| Failure mode and failure-analysis finding (including no fault found) | The two failure modes are inferred from the shape of the hazard, with no cause information | Competing-risks life models per mechanism; an FMEA and fault tree with causes, not labels |
| Manufacturing lot or date code, and firmware version | Batches are inferred from install month and serial prefix | Batch effects tested directly; containment of a bad lot; firmware as a cause |
| Enclosure, slot and erasure-coding group of each drive | Which drives share a group or a pod is unknown, so group composition is a design comparison | Common-cause failure measured, not bounded; the importance and fault-tree results for real groups |
| Rebuild start and finish times | Rebuild time is swept from 1 to 14 days: the second-strongest lever on data loss is an assumption | Maintainability (MTTR), availability, and data-loss risk without a sweep |
| Work-order times: detected, pulled, replaced | The staffing rhythm is seen only through its effect on failure counts | Response-time distributions; the weekday effect separated from the drives |
| Reason for retirement | 7,700 drives left without a failure flag; an event study shows no excess failures around retirements | Censoring classified by record, not by inference |
| Scrub results and read-error logs | Only sectors a drive has already tried to read show as pending | Latent errors found by scrubbing, and how long they wait for repair |
| Ship date, warranty terms and RMA outcome | The warranty clock is swept and terms are public family-level terms | Claims and recoveries against the forecast |
| Burn-in results | Failures before a drive enters the data aren't seen | The true early-life hazard |
| Spares receipts, lead times and substitution rules | Lead time is swept; pooling is a design option | Stock levels for the actual supply chain |
| Corrective actions, with dates and verification | The loop's last step isn't visible | Whether an action worked: the control chart and screen, before and after |

The first two rows matter most. A reason-for-removal code alone would settle the largest open question in this
analysis, and it costs one field on a work order.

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

[`docs/xgboost.md`](docs/xgboost.md) enters XGBoost in the 7-day prediction contest, where it loses to logistic regression in every year,
and then uses its survival mode to rank which drives fail first over a year, where it beats the Cox regression.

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
| Data collection and FRACAS: field requirements derived from the analysis's limits | [README](#what-the-data-would-need-a-fracas-specification) |
| FMEA (AIAG-VDA, SAE J1739): FMEA-MSR with severity, frequency and monitoring rated from field data; Action Priority against RPN | [`fmea.py`](src/bbrel/fmea.py) |
| RCM task applicability and effectiveness: detectability by model and age, inspection interval vs. net P-F interval, post-alarm hazard, break-even cost ratio | [`cm_efficacy.py`](src/bbrel/cm_efficacy.py) |

## Read the analysis

**[notebooks/reliability_analysis.ipynb](notebooks/reliability_analysis.ipynb)** walks through every section with
its figures, tables and caveats. All tables are in [`reports/tables`](reports/tables) and all figures in
[`reports/figures`](reports/figures).

## Reproduce

```bash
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

One year of data limits precision at sparsely populated ages, and the intervals show it; replacement optima beyond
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
include a sensitivity sweep across ratios. This is an independent analysis of public data and is not affiliated with
Backblaze.

## License

The code is under the [MIT License](LICENSE). The data is Backblaze's and stays under its terms.

*Data: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), used under Backblaze's terms (cite Backblaze as the source; the data may not be sold).*

# XGBoost: one contest it loses, and one job it does well

XGBoost builds a prediction from hundreds of small decision trees, each one correcting the errors of those before it.
This page uses it twice. First it enters the study's existing 7-day failure prediction contest, under the contest's
rules. Then it is given a different job, ranking which drives fail first over a year, using its survival mode.

Code: `scripts/xgboost_study.py` (both parts, figure 95), `src/bbrel/ranking.py` (the concordance measure),
`tests/test_pgm.py`. Results: `reports/xgboost_study.json` and `reports/tables/xgboost_{contest,survival}.csv`.

![XGBoost in the contest and as a survival model](../reports/figures/95_xgboost.png)

## Short answer

- **In the 7-day contest, XGBoost beats the other boosting model and still loses to logistic regression.** It scores
  higher than scikit-learn's gradient boosting in 6 of 7 test years, and higher than logistic regression in
  none. Median PR-AUC: 0.057 for logistic regression, 0.050 for XGBoost, 0.041 for scikit-learn's.
- **Telling it that more errors never mean less risk did not help.** That constraint won in 2 of 7 years.
- **Over a year, with its survival mode, XGBoost is the best model here.** Ranking the 326,527 drives in service on
  October 1, 2025 by which fail first, it is right in 80 % of comparable pairs, against 77 % for a Cox
  regression on the same inputs and 64 % from age and maker alone.

## Part 1: the 7-day contest

The [contest](../README.md) asks which drive-days are followed by a failure within 7 days. Each model is trained on
the three years before a study year and tested on that year, seven times. The number of trees is chosen on the last
four weeks of the training window and the model is then refitted. XGBoost entered under exactly those rules, on the
published contest's own rows, so its scores sit beside the published ones:

| Test year | Logistic regression | scikit-learn boosting | XGBoost | XGBoost, monotone | Trees | Trees, monotone |
|---|---|---|---|---|---|---|
| 2019–20 | 0.050 | 0.032 | 0.036 | 0.026 | 380 | 6 |
| 2020–21 | 0.045 | 0.017 | 0.027 | 0.049 | 6 | 126 |
| 2021–22 | 0.072 | 0.041 | 0.050 | 0.050 | 13 | 200 |
| 2022–23 | 0.098 | 0.061 | 0.058 | 0.052 | 95 | 7 |
| 2023–24 | 0.067 | 0.056 | 0.065 | 0.062 | 597 | 7 |
| 2024–25 | 0.057 | 0.049 | 0.052 | 0.049 | 515 | 112 |
| 2025–26 | 0.039 | 0.029 | 0.032 | 0.026 | 441 | 599 |

Scores are PR-AUC: higher is better, and a model that guessed at random would score about 0.0002.

- **XGBoost improves on the study's boosting model** in 6 of 7 years. It differs in its regularization and in
  sampling rows and columns for each tree. I did not test which of those accounts for the gain.
- **It does not catch logistic regression in any year.** A failure within 7 days is signalled by a few counters
  moving, and a weighted sum of those counters is already most of the answer. Trees add little and overfit a little.
- **The monotone version is no better.** It is told that a higher value of 5 error counters, or of 6 week-on-week changes in
  counters, can only raise the risk. That is true of the physics, and it wins in only 2 of 7 years.
- **Choosing the number of trees is noisy.** In 5 of the 14 fits the four-week check picked fewer than 20 trees,
  out of up to 600. Four weeks hold a few hundred failures, too few to choose well. This is the contest's rule, and
  it applies to the published boosting model too.

## Part 2: which drive fails first

A different question, asked once a year: of the drives in service on October 1, which will fail in the next year, and
in what order? Each drive is one row, with its SMART readings that day, its age, capacity, maker and model. The
outcome is a time: days until it failed, or days until it was last seen still running.

That second kind of outcome is censored. A drive that left the data in March without failing is known to have lasted
at least that long, and a drive still running on September 30 at least a year. XGBoost has two objectives built for
this: accelerated failure time, which predicts the time itself, and Cox, which predicts relative risk. A yes/no
classifier has to call every such drive "did not fail".

All five models were fitted on the drives in service on October 1 of 2022, 2023 and 2024 (703,836 rows,
11,096 failures) and judged on October 1, 2025 (326,527 drives, 4,340 failures within the year):

| Model | Concordance | ROC-AUC at 90 days | PR-AUC over the year | Failures found in the riskiest 1 % |
|---|---|---|---|---|
| XGBoost, accelerated failure time | 0.801 | 0.837 | 0.232 | 28 % |
| XGBoost, Cox | 0.794 | 0.827 | 0.227 | 28 % |
| XGBoost, yes/no within a year | 0.790 | 0.828 | 0.228 | 28 % |
| Cox regression | 0.769 | 0.803 | 0.182 | 24 % |
| Cox regression, age and maker only | 0.644 | 0.633 | 0.026 | 2 % |

Concordance is the share of comparable pairs of drives in which the one that failed first had the higher risk score.
A coin flip gives 0.5.

- **SMART readings are worth a great deal.** Age and maker alone order 64 % of pairs correctly. Adding the SMART
  readings takes a Cox regression to 77 %.
- **XGBoost adds to that.** Its survival mode reaches 80 %, and the riskiest 1 % of drives by its score hold
  28 % of the year's failures, against 24 % for the Cox regression. Over a year, how the readings combine with
  age and drive model matters, and trees find those combinations without being told.
- **The survival mode's edge over yes/no is small:** 0.801 against 0.790. Few drives left early in the fitted years
  (387 of 703,836), so there was little censoring to make use of. What the survival mode does use is
  when each drive failed, not only whether.
- **It handles what a regression can't.** 302 test drives have no usable age and 9,634 are of a model the fit never
  saw. XGBoost takes missing values as they are. The regression needs them filled in and flagged.

## Why the two parts differ

In the 7-day contest a linear model wins; over a year, trees win. I can't prove the reason from these runs. The
likely one is that an imminent failure shows in a few counters at once, which a weighted sum captures, while a
failure months away depends on combinations (a few pending sectors on an old drive of a wearing-out model) that a
weighted sum can't express.

## Limitations

- **One test year for part 2.** The survival comparison is October 2025 only, and has no interval.
- **Only drive models still in service.** Drives of retired models are not in the data, which is why so few drives
  leave early in the fitted years. With more early leavers, the survival mode's advantage over yes/no would be larger
  or smaller; this data can't say.
- **Settings were not searched.** Depth, learning rate and sampling were set once, to ordinary values. A search might
  move XGBoost in the contest, and would need its own held-out year to be fair.
- **A ranking, not a calibrated chance.** Concordance says the order is good. It does not say that a drive scored at
  10 % fails one time in ten.
- **The classical comparison is this study's own Cox regression.** A widely used survival library gave wrong answers
  under this environment's newer data-frame library, so it was not used.

# Asking the landmark question directly

The survival model (`docs/survival-model.md`) ranks live drives well, but it over-predicts its riskiest tenth
about 2.4 times. It fits a Cox model on drive age with time-varying SMART covariates, then predicts by holding
the drive's SMART state on the landmark day fixed for the whole horizon. This study
fits two models on the question the prediction actually asks: given a drive's state today, will it fail in the
next 30 or 90 days? One is a landmark Cox model and the other a random survival forest. Both are scored against
the survival model on the same test drives.

Code: `src/bbrel/landmark.py`, `scripts/landmark_study.py` (study and figure 48). Results:
`reports/landmark.json`, `reports/tables/landmark_*.csv`; the earlier test years in
`reports/landmark_{2022,2023,2024}.json` and `reports/tables/landmark_{2022,2023,2024}_*.csv`. Environment: `environment-surv.yml` (scikit-survival
pins an older scikit-learn than the study environment, so the forest runs in its own).

![Landmark models](../reports/figures/48_survival_landmark.png)

## Short answer

- **The shape of the calibration is fixed, the level is not.** The survival model is about right in its lower
  deciles and over-predicts its top tenth 2.4 times. Both landmark models over-predict about evenly across the
  deciles. Their calibration slopes are 0.91–0.92 (landmark Cox) and 0.98–1.00 (forest), against 0.75–0.82; 1 is
  right. Their top tenth sees 0.54–0.66 of the failures they expect, against 0.38–0.41.
- **The level is the year, not the model.** In the test year the failure rate fell while the fleet's warning
  signs rose. 84% as many drive-landmarks failed within 97 days as in 2022–23, though the age-only hazard was 5%
  higher and 76% more drives had growing media errors. Every model fitted on earlier years over-predicts it; so
  does the age-only Weibull (0.81–0.84). A better model is not the fix, and neither is a yearly refit: refitted on
  the three years before each test year, the level still misses both ways ([below](#four-test-years)). The refit
  cadence study ([report](https://toddtakala.derkooh.com/projects/backblaze-reliability/), "How often to refit") finds a level correction from recent quarters does more.
- **Ranking: better overall, weaker at the very top.** ROC-AUC rises 0.8 to 1.4 points for the landmark Cox and
  1.2 to 2.2 for the forest, with drive-bootstrap intervals above zero in all four settings. PR-AUC falls 0.7 to
  1.5 points for the landmark Cox and 1.6 to 2.0 for the forest, intervals below zero. The survival model is
  better at picking out the few drives that are about to fail. The landmark models are better at ordering the
  rest.
- **Growing media errors are worth 6 to 9 times the hazard, not 44.** Read once at the landmark, media counters
  that grew in the last 28 days multiply the hazard over the next 30 days by 6.0 (95% interval 5.6–6.4), and
  over the next 97 days by 8.9 (8.4–9.5). The survival model applies 44× for as long as the state is held.

Repeated on the three test years before it ([below](#four-test-years)):

- **The calibration shape holds for the landmark Cox model.** Its slope is 0.91–1.06 in every year, against
  0.74–0.88 for the survival model. The forest's is 0.98–1.06 in the last three years but 1.19–1.23 in 2022–23,
  about as far from 1 as the survival model's.
- **The level follows the year, both ways.** The landmark Cox model under-predicts 2022–23 by 1.4 times, is about
  right in 2023–24 (1.05) and over-predicts 2024–25 and 2025–26 (0.55–0.77). 2022–23 was busier than the years it
  was trained on and the last two were quieter. In the one test year about as busy as its training, the level is
  about right.
- **The ranking result holds in three of four years.** In 2023–24 to 2025–26 the landmark models order drives a
  little better overall (ROC-AUC up to +2.0 points for the landmark Cox, +3.1 for the forest; the 30-day gain could
  be chance for the landmark Cox in 2023–24 with the first week kept, and for the forest in 2024–25) and pick out
  the top less well (PR-AUC −0.3 to −2.6 points for the landmark Cox, intervals below zero). In 2022–23 they are
  better on both at 90 days, though the forest's gain at the top could be chance with the first week kept.

## Method

**Training rows.** At the first of each month from October 2022 to June 2025 (33 landmarks), every drive of 4 TB
and up in service, of a drive model with an age-only Weibull: 8,188,352 drive-landmarks from 324,546 drives.
Each row holds the drive's SMART state that day, in the same terms as the survival model, and its follow-up in
days since the landmark, censored at the window. A drive is a row at every landmark it was alive on. The last
landmark's 97-day window ends before the training window does (2025-09-30). 33,243 rows fail within 97 days.

**Inputs (both models).** The six SMART terms of the survival model, the drive's log age, and the log of the
drive model's age-only Weibull hazard over the window: its expected failures from model and age alone, so one
number carries the drive model and its age.

**Landmark Cox.** Proportional hazards in days since the landmark, `h(t) = h0(t) exp(gamma · z)`. There is one
fit for each window, equal to the horizon plus the skipped days: 30, 37, 90 and 97 days. Its baseline is
Breslow's, on the day grid. Time since the landmark only runs from 0 to the window, which the training landmarks
cover, so the baseline needs no extrapolation. The fit uses every training row. Since every risk set is a day,
the partial likelihood needs only per-day sums, and a fit takes about 30 seconds on 8 million rows (`fit_cox`,
tested against lifelines). Intervals are a sandwich clustered by drive, because one drive appears at many
landmarks. Ridge penalty 1e-4 per unit weight.

**Random survival forest.** scikit-survival's `RandomSurvivalForest`, 300 trees, fitted once on the 97-day
window. It makes no proportional-hazards assumption, and its cumulative hazard is read at the days each
prediction needs. Its fit time grows faster than its rows, so it sees every failing row and one non-failing row
per failure, weighted back up: 66,274 rows. The leaf size and features per split were chosen by log loss on the
last six training landmarks (January–June 2025), fitting on landmarks up to September 2024 so the two follow-ups
never overlap:

| Leaf size | Features per split | Log loss | PR-AUC | Observed / expected |
|---|---|---|---|---|
| **25** | **3** | **0.01739** | **0.112** | **0.67** |
| 25 | 6 | 0.01763 | 0.112 | 0.63 |
| 100 | 3 | 0.01746 | 0.096 | 0.74 |
| 100 | 6 | 0.01750 | 0.098 | 0.70 |
| 400 | 3 | 0.02000 | 0.029 | 0.79 |
| 400 | 6 | 0.01977 | 0.029 | 0.77 |

**Test.** The survival study's test drive-landmarks unchanged: the first of each month from October 2025 to June
2026, 2.96 million drive-landmarks. Its two models are recomputed from `reports/survival.json`, and the run checks
their ROC-AUC against the published values. Every prediction is the chance of failing in (skip, skip + horizon]
days, given the drive is still in service at skip. The measures:

- ROC-AUC and PR-AUC on drives whose status at the horizon is known.
- The IPCW Brier score and cumulative/dynamic AUC at the horizon (scikit-survival).
- Observed over expected failures, where a drive that left early counts for the time it was seen, overall and by
  risk decile.
- A calibration line: a logistic regression of the outcome on logit(predicted risk), where intercept 0 and slope 1
  are perfect.

Intervals resample drives (200 draws).

## Results

| Horizon | First week | Model | ROC-AUC | PR-AUC | Brier ×1000 | Obs / exp | Top decile obs / exp | Calibration slope | Top 1%: share of failures |
|---|---|---|---|---|---|---|---|---|---|
| 30 days | kept | Weibull by model | 0.692 | 0.002 | 1.1 | 0.81 | 0.74 | 1.01 | 3% |
| | | survival model | 0.882 | 0.090 | 1.2 | 0.43 | 0.38 | 0.82 | 55% |
| | | landmark Cox | 0.890 | 0.082 | 1.1 | 0.55 | 0.59 | 0.91 | 49% |
| | | survival forest | 0.895 | 0.071 | 1.1 | 0.55 | 0.54 | 0.98 | 51% |
| 30 days | skipped | Weibull by model | 0.695 | 0.002 | 1.1 | 0.84 | 0.78 | 1.00 | 3% |
| | | survival model | 0.876 | 0.081 | 1.2 | 0.45 | 0.40 | 0.81 | 52% |
| | | landmark Cox | 0.886 | 0.073 | 1.2 | 0.56 | 0.61 | 0.92 | 47% |
| | | survival forest | 0.892 | 0.065 | 1.1 | 0.56 | 0.56 | 0.99 | 50% |
| 90 days | kept | Weibull by model | 0.695 | 0.007 | 3.3 | 0.83 | 0.76 | 1.00 | 3% |
| | | survival model | 0.855 | 0.156 | 3.5 | 0.48 | 0.40 | 0.75 | 45% |
| | | landmark Cox | 0.868 | 0.141 | 3.3 | 0.61 | 0.65 | 0.92 | 41% |
| | | survival forest | 0.876 | 0.136 | 3.2 | 0.58 | 0.58 | 0.99 | 43% |
| 90 days | skipped | Weibull by model | 0.696 | 0.008 | 3.4 | 0.84 | 0.78 | 1.00 | 3% |
| | | survival model | 0.851 | 0.146 | 3.6 | 0.49 | 0.41 | 0.76 | 44% |
| | | landmark Cox | 0.864 | 0.133 | 3.3 | 0.62 | 0.66 | 0.92 | 40% |
| | | survival forest | 0.872 | 0.129 | 3.2 | 0.58 | 0.59 | 1.00 | 42% |

Paired differences from the survival model, in points, with 95% drive-bootstrap intervals:

| Horizon | First week | Landmark Cox ROC-AUC | Forest ROC-AUC | Landmark Cox PR-AUC | Forest PR-AUC |
|---|---|---|---|---|---|
| 30 days | kept | +0.3 to +1.3 | +0.6 to +1.8 | −1.3 to −0.3 | −2.5 to −1.2 |
| 30 days | skipped | +0.6 to +1.6 | +1.2 to +2.3 | −1.1 to −0.3 | −2.1 to −1.1 |
| 90 days | kept | +0.9 to +1.8 | +1.7 to +2.6 | −2.0 to −1.1 | −2.6 to −1.4 |
| 90 days | skipped | +0.9 to +1.9 | +1.6 to +2.7 | −1.7 to −0.8 | −2.4 to −1.2 |

Observed / expected by risk decile, 90 days, first week skipped:

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| survival model | 0.99 | 1.13 | 1.41 | 0.74 | 1.04 | 1.15 | 0.87 | 0.69 | 0.67 | 0.41 |
| landmark Cox | 0.38 | 0.38 | 0.41 | 0.46 | 0.42 | 0.62 | 0.34 | 0.65 | 0.85 | 0.66 |
| survival forest | 0.68 | 0.58 | 0.53 | 0.71 | 0.65 | 0.56 | 0.54 | 0.44 | 0.55 | 0.59 |

Deciles 1–7 hold 140–430 failures each and the top decile about 7,000, so the top decile dominates every total.
The landmark Cox model's lower deciles wobble (0.34 to 0.62), more than chance alone would give.

**The quieter year.** By landmark year, October to September:

| Year | Drive-landmarks | Failed within 97 days | Media counters grew, last 28 days | Age-only hazard over 97 days |
|---|---|---|---|---|
| 2022–23 | 2,431,973 | 0.427% | 0.91% | 0.0041 |
| 2023–24 | 3,073,017 | 0.424% | 1.08% | 0.0041 |
| 2024–25 | 2,683,362 | 0.367% | 1.23% | 0.0041 |
| 2025–26 (test) | 2,961,693 | 0.360% | 1.60% | 0.0044 |

The over-prediction is not where the fleet's mix moved. Split into quarters by age-only hazard, the three
models that use SMART state over-predict in every quarter. The age-only Weibull does in the upper three and is
about right in the lowest. In 2024–25 the rate had already fallen, which is why every forest setting
over-predicted the validation months.

**Landmark Cox hazard ratios** (97-day window; counts per 2.7-fold rise, 95% intervals clustered by drive):

| Term | Landmark Cox | Survival model |
|---|---|---|
| media counters grew, last 28 days | 8.9 (8.4–9.5) | 44 (42–47) |
| pending sectors | 1.59 (1.55–1.63) | 1.50 |
| reallocated sectors | 1.19 (1.17–1.21) | 1.10 |
| reported uncorrectable | 1.10 (1.06–1.13) | 1.33 |
| command timeouts | 1.03 (1.02–1.03) | 1.04 |
| offline uncorrectable | 0.88 (0.86–0.91) | 0.91 |
| age-only hazard of model and age | 1.59 per 2.7-fold (coefficient 0.47) | (baseline) |

The growth effect is 6.0× for a 30-day window, 6.8× for 37, 8.9× for 90 and 97. It does not fade over the
following weeks. It is simply far smaller read once at the landmark than the survival model's 44×, which
compares a drive whose errors are growing now with one whose are not. The age-only hazard enters with coefficient
0.47, not 1: within the landmark rows, differences between drive models and ages carry about half the weight the
Weibull curves give them once the SMART state is known.

## Four test years

`landmark_study.py --year Y` repeats the study for the test year from October Y, trained on landmarks from October
Y−3 to June Y, with the forest tuned on the last six of them. It reads `reports/survival_<Y>.json`, so the survival
model and its Weibull curves are that year's (`docs/survival-model.md`, including the minimum Weibull shape that
leaves out a few degenerate drive models). The forest chose leaf size 25 in every year, with 6 features per split
in 2022–23 and 3 in the others.

Calibration, 90 days with the first week skipped:

| Test year | Slope: survival / landmark Cox / forest | Observed / expected: age-only Weibull / landmark Cox / forest | Top decile, landmark Cox |
|---|---|---|---|
| 2022–23 | 0.74 / 1.04 / 1.23 | 0.99 / 1.43 / 1.06 | 1.67 |
| 2023–24 | 0.80 / 1.01 / 1.05 | 1.07 / 1.05 / 0.87 | 1.21 |
| 2024–25 | 0.78 / 0.97 / 1.01 | 0.79 / 0.73 / 0.62 | 0.84 |
| 2025–26 | 0.76 / 0.92 / 1.00 | 0.84 / 0.62 / 0.58 | 0.66 |

Across the four settings the landmark Cox slope runs 0.91–1.06 and the forest's 0.98–1.23; the survival model's
0.74–0.88. The landmark Cox model fixes the shape every year. The forest does in the last three; in 2022–23 its
slope is 1.19–1.23, about as far from 1 as the survival model's 0.74–0.85.

Their level is another matter, and it follows how busy the test year is against its training years. The share of
drive-landmarks failing within 97 days, by landmark year (October to September):

| 2019–20 | 2020–21 | 2021–22 | 2022–23 | 2023–24 | 2024–25 | 2025–26 |
|---|---|---|---|---|---|---|
| 0.29% | 0.25% | 0.32% | 0.43% | 0.42% | 0.37% | 0.36% |

2022–23 was a step up from the three years before it, and the landmark Cox model under-predicts it 1.4 times;
2023–24 was about as busy as 2022–23, the busiest of its training years, and the level is about right; the two
quieter years that followed are over-predicted. The age-only Weibull tracks the level better (0.79–1.07), since
part of the change is the fleet ageing, which its curves carry. The landmark models learn a rate given SMART state
from the training years and carry it forward as it stands.

Ranking, paired differences from the survival model in points (95% drive-bootstrap intervals, the four settings):

| Test year | Landmark Cox ROC-AUC | Forest ROC-AUC | Landmark Cox PR-AUC | Forest PR-AUC |
|---|---|---|---|---|
| 2022–23 | +1.0 to +4.7 | +4.3 to +7.5 | −1.7 to +2.0 | −3.2 to +1.9 |
| 2023–24 | −0.5 to +1.5 | +0.4 to +3.1 | −2.6 to −1.0 | −2.3 to −0.3 |
| 2024–25 | 0.0 to +2.0 | −0.2 to +2.0 | −2.0 to −0.6 | −2.0 to +0.2 |
| 2025–26 | +0.3 to +1.9 | +0.6 to +2.7 | −2.0 to −0.3 | −2.6 to −1.1 |

The landmark models never rank clearly worse overall, and the forest is the best overall ranker in every year but
2024–25, when the landmark Cox model is level with it or slightly ahead. At the top of the ranking the survival
model is better in the last three years, though its lead over the forest in 2024–25 could be chance at 90 days with
the first week skipped; in 2022–23, the year the landmark models under-predict, the landmark Cox model is better at
the top for 90 days too (+0.3 to +2.0) and not clearly worse for 30. The forest is better for 90 days (−0.1 to
+1.9), though with the first week kept that could be chance, and worse for 30.

The growth effect, read once at the landmark, rises over the years: 3.5× (30-day window) and 5.6× (97-day) in the
2019–22 fit, then 4.5× and 7.3×, 5.6× and 8.9×, and 6.0× and 8.9× in 2022–25. The survival model's time-varying
effect stays at 44–47×.

## What it means

- For a replacement trigger, the first-alarm catch rate depends on ranking the top few drives, where the survival
  model is still best. A risk threshold set from a predicted probability depends on calibration, where the
  landmark models are better in shape. The risk-policy study's decision-rule threshold was too cautious (0.10
  against 0.028 in hindsight). Run through the same policy simulation, the landmark Cox model makes that worse,
  not better: its calibrated 30-day risks put far fewer drives over 1 / cost ratio (81% of run-to-failure cost at
  10:1, against 67%), and at matched false alarms it costs about the same as the SMART rule (59.1% against 60.5%).
  The rule's real flaw is that it counts only the month's risk; see `docs/risk-policy.md`.
- The forest buys the best overall ranking in three of four years, and the best slope in 2025–26, at the cost of
  the very top and a slower fit: 3.5 minutes on a 66,000-row sample, against 30 seconds on all 8 million rows. The
  landmark Cox model is a fair middle: almost the survival model's top-end precision, near-right slope, and a
  30-second fit.

## Caveats

- Four test years. In the one as busy as its training (2023–24) the level is about right; the shape comparison
  holds in all four for the landmark Cox model, and in the last three for the forest.
- The forest sees a sample of non-failing rows (one per failure). More rows might lift its PR-AUC, but its fit
  time grows faster than its rows.
- The landmark Cox model assumes proportional hazards within each window. The rising growth effect from 30 to 97
  days says the assumption is only approximate, which is why each horizon gets its own fit.
- As everywhere in this study, a failure is a removal. Drives pulled on a warning count, which is why every
  horizon is also scored with the first week skipped.

## Reproduce

```
conda env create -f environment-surv.yml        # once
conda activate bbrel-surv
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/landmark_study.py   # about 25 minutes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/landmark_study.py --figure
```

For an earlier test year (about 15 minutes), after `survival_study.py --year 2024`:

```
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/landmark_study.py --year 2024
```

Needs `reports/survival.json` (or `reports/survival_<year>.json`) from `scripts/survival_study.py`, and the
processed data. The training and test
landmarks are cached in `data/survival/`, which is not committed.

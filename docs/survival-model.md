# Does a drive's SMART state sharpen its life model?

The study's life models (Weibull by drive model, `bbrel.weibull`) give a hazard by drive model and age, so two
drives of one model at one age get the same risk even when one of them is piling up bad sectors. This study
adds each drive's SMART state to the life model and asks how much it sharpens the forecast for
an individual drive.

Code: `src/bbrel/survival.py`, `scripts/survival_study.py` (study and figure 46). Results: `reports/survival.json`,
`reports/tables/survival_*.csv`; the earlier test years in `reports/survival_{2022,2023,2024}.json` and
`reports/tables/survival_{2022,2023,2024}_*.csv`.

![Life model with SMART state](../reports/figures/46_survival_cox.png)

## Short answer

SMART state turns a fleet-level life curve into a drive-level one. At monthly landmarks through the 2025–26 test
year:

- Ranking which live drives fail within 90 days, ROC-AUC rises from 0.70 (drive model and age only) to 0.85, and
  within 30 days from 0.69 to 0.88. The paired gain is +0.14 to +0.20 in every setting, with drive-bootstrap
  intervals well clear of zero. PR-AUC rises about 19-fold, from 0.008 to 0.146 at 90 days.
- The gain barely changes when the first week after the landmark is left out, so it is not the drives a
  technician was about to pull on a warning (see `docs/technician-rule.md`).
- The riskiest 1% of drives hold 44–54% of the next failures, against 3% for the age-only model. The riskiest
  tenth hold 68% of 90-day failures, against 29%.
- What moves a drive's hazard, comparing drives of the same model and age: media counters that grew in the last
  28 days (45×, 95% interval 42–48×), then pending sectors (1.5× per 2.7-fold rise) and reported uncorrectable
  errors (1.3×). Old reallocations that have stopped growing barely matter (1.1×).
- Calibration is the weak point. The lower nine risk deciles are roughly right, but the top decile predicts 2.5
  times the failures seen. The prediction holds the drive's SMART state fixed over the horizon, and the 45× "grew"
  state rarely lasts.

Repeated on the three test years before it ([below](#four-test-years)), the ranking gain holds every year and
grows: ROC-AUC +0.11 to +0.17 in 2022–23, rising to +0.15 to +0.19 in 2025–26, every interval above zero. The
growth effect is 45–48× in all four fits. The top decile over-predicts in every year, 1.5–1.7 times in 2022–23
and 2023–24, 2.1 times in 2024–25 and 2.5 times in 2025–26.

## Method

**Model.** A proportional-hazards model on drive age, with each drive model's own baseline:

    h_i(a) = h0_model(i)(a) * exp(beta · x_i(a))

where x_i(a) is the drive's SMART state at age a: log1p of reallocated sectors, pending sectors, reported
uncorrectable, offline uncorrectable and command timeouts (missing as 0), and whether any of the four media
counters grew over the last 28 days.

**Data.** Drives of 4 TB and up with a usable power-on-hours age, observed between 2022-10-01 and 2025-09-30, the
sequence study's training years. Each drive's history is read on a weekly grid and cut into rows of constant
SMART state (start age, stop age, failed at stop): 664,351 rows for 335,119 drives and 11,646 failures. A drive
already old when it enters the window starts at its entry age, so the fit is left-truncated, as the study's
Weibull fits are.

**Fit, in two steps.**

1. The coefficients beta come from a Cox partial likelihood stratified by drive model (lifelines
   `CoxTimeVaryingFitter`, ridge penalty 1e-4 because Seagate reports pending and offline uncorrectable as the same
   number). The partial likelihood needs no assumption about the baseline's shape. 37 drive models have failures
   in the window.
2. Each drive model's baseline is a Weibull. Its shape comes from the age-only Weibull fit on the same window,
   which with beta = 0 reproduces the study's fit exactly. Its scale is refitted with the SMART terms as offsets,
   in closed form: eta^b = sum of exp(x·beta)(stop^b - start^b) over the model's rows, divided by its failures.
   32 drive models have the 2 failures this needs; drives of the others (2.6% of test rows) are left out of both
   models.

Two simpler routes failed, and why is part of the result:

- The Cox model's own baseline (Breslow's estimator, a step function) can't predict past the oldest age it saw.
  In the test year every drive model is a year older than anything in the training window: a quarter of test
  drive-landmarks were past their model's oldest training age, and the lowest fifth got zero predicted hazard,
  yet they held about 3,000 failures. Near the oldest ages, where few drives were
  at risk, the step function also jumped erratically. As a predictor it ranked at chance.
- Fitting each drive model's Weibull shape freely alongside the SMART terms is not identified in a 3-year window.
  ST8000DM002, for example, is only seen between about 6 and 9 years old; once SMART state explains much of the
  variation, the likelihood barely changes for shapes from 0.05 to 0.2, and one model's fit ran off to a
  degenerate corner.

**Test.** At the first of each month from October 2025 to June 2026, every in-scope drive in service: 2.92 million
drive-landmarks. Each drive's risk of failing in the next 30 or 90 days uses its SMART state that day and its
age:

    P = 1 - exp(-(H0(a + skip + H) - H0(a + skip)) * exp(beta · x))

with skip = 0 or 7 days. Ranking metrics use drives whose status at the horizon is known (failed within it, or
seen to its end). Intervals resample drives (200 draws). Calibration compares observed failures with expected
ones by risk decile, where a drive that left service early counts for the time it was seen.

## Results

| Horizon | First week | Model | ROC-AUC | PR-AUC | Top 1%: share of failures | Observed / expected |
|---|---|---|---|---|---|---|
| 30 days | kept | Weibull by model | 0.69 | 0.002 | 3% | 0.79 |
| | | plus SMART state | 0.88 | 0.089 | 54% | 0.42 |
| 30 days | skipped | Weibull by model | 0.70 | 0.003 | 3% | 0.81 |
| | | plus SMART state | 0.88 | 0.081 | 52% | 0.44 |
| 90 days | kept | Weibull by model | 0.70 | 0.008 | 3% | 0.81 |
| | | plus SMART state | 0.85 | 0.156 | 45% | 0.47 |
| 90 days | skipped | Weibull by model | 0.70 | 0.008 | 3% | 0.82 |
| | | plus SMART state | 0.85 | 0.146 | 44% | 0.48 |

Observed / expected by risk decile, 90 days, first week skipped:

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Weibull by model | 1.01 | 1.05 | 1.44 | 0.64 | 0.58 | 0.81 | 0.54 | 0.88 | 0.90 | 0.81 |
| plus SMART state | 1.18 | 0.95 | 1.48 | 0.68 | 0.85 | 1.33 | 0.81 | 0.69 | 0.68 | 0.40 |

The age-only model also over-predicts overall (0.82): failure rates in the test year ran below the training
years. The SMART model's extra over-prediction sits in the top decile.

**One drive model at one age.** For WUH722222ALE6L4 at 1.0 year, the commonest test model at its median age, the
predicted chance of failing within a year is 0.46% from model and age alone; 0.40% with no media errors; 0.61%
with 100 reallocated sectors that have stopped growing; and 35% with 8 pending sectors and growing. The last
figure is too high for the reason above, but the order of the four is the point: the same model and age can mean
very different futures.

## Four test years

The same study on each test year from October to September, trained on the three years before it:
`survival_study.py --year Y` (2025 is the published year). Each year has its own Cox fit, its own Weibull curves and
its own landmarks on the first of October to June.

One change was needed. A drive model with a couple of failures early in a long, quiet window drives the age-only
Weibull fit toward a shape of 0 (ST16000NM002J in 2020–23: 2 failures by day 99 of 312 drives, none to day 475, gave
a shape of 0.001 and an infinite cumulative hazard). Drive models whose age-only shape falls below 0.2 are now left
out, as those with fewer than 2 failures already were; every model in the published fit has a shape of 0.38 or
more, so 2025–26 is unchanged. The rule drops one model in 2022–23 (WUH721816ALE6L0), one in 2023–24
(ST16000NM002J) and two in 2024–25 (ST16000NM002J, ST12000NM0117). Test drive-landmarks of models without a curve
are left out: 1.0–2.6% a year.

| Test year | Drive-landmarks | Failures, 90 days | ROC-AUC 30 d: Weibull → + SMART | ROC-AUC 90 d, first week skipped | Gain, 95% intervals (all settings) |
|---|---|---|---|---|---|
| 2022–23 | 1.75 M | 7,084 | 0.634 → 0.799 | 0.636 → 0.742 | +0.09 to +0.18 |
| 2023–24 | 2.18 M | 8,527 | 0.647 → 0.832 | 0.644 → 0.784 | +0.13 to +0.20 |
| 2024–25 | 2.63 M | 8,902 | 0.686 → 0.864 | 0.681 → 0.814 | +0.13 to +0.19 |
| 2025–26 | 2.92 M | 9,831 | 0.693 → 0.881 | 0.697 → 0.850 | +0.14 to +0.20 |

| Test year | Growth hazard ratio (95%) | Top 1%: share of 30-day failures | Observed / expected, all | Top decile |
|---|---|---|---|---|
| 2022–23 | 47.7 (43.1–52.8) | 51% | 0.76–0.82 | 0.58–0.65 |
| 2023–24 | 46.4 (42.7–50.4) | 51% | 0.71–0.84 | 0.64–0.67 |
| 2024–25 | 47.6 (44.6–50.9) | 56% | 0.51–0.55 | 0.46–0.48 |
| 2025–26 | 44.9 (42.3–47.7) | 54% | 0.42–0.48 | 0.37–0.40 |

- **Ranking holds and improves.** SMART state adds 0.09 to 0.20 of ROC-AUC in every year and setting. The age-only
  model also gets a little better over the years (0.63 to 0.70), and the SMART model more so.
- **The coefficients are stable.** Growing media errors are worth 45–48× in all four fits; pending sectors 1.4–1.5×,
  reported uncorrectable 1.3×, old reallocations 1.1–1.2×.
- **The top decile over-predicts every year,** relative to the rest as well as overall. The over-prediction is
  structural, from holding the state fixed, not a quirk of 2025–26. Its size tracks the year's level: the age-only
  Weibull is about right in 2022–23 and 2023–24 (observed / expected 0.97–1.04) and over-predicts 2024–25 and
  2025–26 (0.74–0.82), the quieter years.

## Caveats

- **Fixed state over the horizon.** Each prediction holds the landmark's SMART state for 30 or 90 days. That is
  what overstates the top decile. A landmark model, fitted on training-window landmarks with the same horizon,
  estimates the risk given today's state directly: in `docs/landmark-model.md` it puts growing media errors at
  6–9× rather than 45×, and its top decile is no longer singled out.
- **Shape borrowed from the age-only fit.** The age-only Weibull shape includes ageing that SMART counts also
  capture, so the SMART model may slightly overstate how fast risk rises past the training ages.
- **Four test years,** and the failure date is still a removal date. The first-week skip guards against the
  technicians' rule; it doesn't remove the label's dependence on Backblaze's practice.
- **Proportional hazards** is assumed and not yet checked: the 45× growth effect may differ between young and old
  drives.

## Next

- `docs/risk-policy.md` feeds the per-drive risk into the replacement-policy simulation.
- `docs/landmark-model.md` fits a landmark Cox model and a random survival forest on the question the prediction
  asks, which removes the top-decile over-prediction but not the test year's lower failure rate.

## Reproduce

```
conda activate bbrel
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/survival_study.py   # about 25 minutes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/survival_study.py --figure
```

For an earlier test year (about 15 minutes each), writing `reports/survival_<year>.json` and
`reports/tables/survival_<year>_*.csv`; figure 46 stays on 2025–26:

```
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/survival_study.py --year 2024
```

The training rows and landmarks are cached in `data/survival/`, which is not committed.

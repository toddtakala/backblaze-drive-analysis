# What is a per-drive life forecast worth in the replacement policy?

The survival model (`docs/survival-model.md`) ranks drives by their chance of failing far better than drive model
and age alone: ROC-AUC 0.85 against 0.70 over 90 days. This study asks what that is
worth when it decides which drives to replace, inside the study's policy simulation (`bbrel.policy_sim`).

Code: `scripts/risk_policy_study.py` (study and figures 47 and 49), `survival.first_alarms`, `survival.fit`,
`landmark.fit_cox`, `policy_sim.params_from_alarms`. Results: `reports/risk_policy.json`, `reports/tables/risk_policy_*.csv`.

![The life forecast as a replacement trigger](../reports/figures/47_risk_policy.png)

## Short answer

Little beyond a good SMART rule, unless failures are cheap.

- At the same false-alarm rate, a risk-threshold alarm catches the same share of failures as the study's SMART
  rule: 62% against 61%. Monitoring with it costs 59.4% of running to failure at 10:1, against 59.8%. The
  survival model's advantage over age alone is the SMART signal, and the rule already acts on it.
- Its value is that it is a dial. At 2:1 and 3:1 the SMART rule costs more than running to failure (147% and
  111%), because its false alarms outweigh the cheap failures it prevents; a risk alarm set by the decision rule
  stays below (95% and 89%). At 10:1 and 20:1 the fixed rule wins (60% against 66%, 49% against 53%).
- The obvious threshold is too cautious. Replacing when the 30-day failure probability exceeds 1 / cost ratio
  ignores the risk beyond the month that a swap also removes: at 10:1 it sets 0.10, where the threshold that
  turned out best was 0.028. Even that threshold, chosen on the test data itself, beats the rule by only 2.4
  points (57.4% against 59.8%).
- A better-calibrated model does not help. The landmark Cox model (`docs/landmark-model.md`), whose top decile is
  no longer over-predicted, ties the rule at matched false alarms (58.5%) and makes the decision rule worse, not
  better: 81% at 10:1, against 66%. See [the landmark Cox model as the trigger](#the-landmark-cox-model-as-the-trigger).
- The verdict depends on how alarms are credited. If an alarm counts only when the failure follows within 90 days,
  the rule's early alarms become false alarms, monitoring with it barely beats running to failure (99%), and the
  risk alarm, which fires closer to the failure, cuts cost to 75–76%.

## Method

The simulation describes monitoring by three measured numbers: the share of failures an alarm catches, how long
before the failure it fires (drawn from the measured lead times), and how often healthy drives alarm. These are
measured for two alarms on the same drives and period, with `policy_sim.params_from_alarms`, which reproduces the
study's own numbers exactly:

- **SMART rule:** the study's recommended alarm: pending or offline-uncorrectable sectors, reported uncorrectable
  errors, or reallocations grown within 7 days.
- **Risk alarm:** the survival model's predicted chance of failing within 30 days, recomputed daily for every drive
  from its SMART state and age, reaches a threshold. The daily computation in DuckDB agrees with the Python model
  for 99.96% of drives.

Each pair of measurements then runs through `policy_sim.simulate`, unchanged: the 365,900 drives in service on
2026-09-30, followed for 5 years, 3 seeds, alone and with age replacement at the cost-optimal ages. Cost is planned
swaps plus the cost ratio times unplanned failures.

**Two designs.** A failure is credited to an alarm only if it follows within a fixed link, and the outcome must be
known, so the test period has to be longer than the link.

| Design | Survival model fitted on | Alarms measured on | Link | Drives | Failures |
|---|---|---|---|---|---|
| Main | Oct 2019 – Sep 2022 (229,381 drives, 4,539 failures) | Oct 2022 – Sep 2025 | 365 days, as the study | 265,411 | 11,173 |
| Sensitivity | Oct 2022 – Sep 2025 (the published model) | Oct 2025 – Sep 2026 | 90 days | 347,503 | 4,479 |

Refitted on the earlier window, the hazard ratios hardly move (growth in the last 28 days 48× against 45×;
pending sectors 1.54× against 1.50×).

**Three thresholds:**

- **Decision rule:** 30-day risk above 1 / cost ratio, where the failure cost a swap averts equals its cost.
  Not tuned on outcomes.
- **Matched:** the lowest threshold whose false-alarm rate is no higher than the SMART rule's. Not tuned on costs.
- **Best in hindsight:** the lowest simulated cost over 40 thresholds, chosen on the test period itself. An upper
  bound.

## Results

**The alarms,** main design:

| Alarm | Catch | False alarms per drive-year | Median lead (10th–90th percentile) |
|---|---|---|---|
| SMART rule | 61.4% | 0.026 | 86 days (7–286) |
| Risk, matched (threshold 0.015) | 61.8% | 0.026 | 85 days |
| Risk, decision rule at 10:1 (0.10) | 41.8% | 0.007 | 39 days |
| Risk, best in hindsight at 10:1 (0.028) | 59.2% | 0.018 | 71 days |

**Cost, % of running to failure,** main design:

| Policy | 2:1 | 3:1 | 5:1 | 10:1 | 20:1 |
|---|---|---|---|---|---|
| Age replacement | 100 | 106 | 101 | 90 | 75 |
| Monitoring: SMART rule | 147 | 111 | 82 | 60 | 49 |
| Monitoring: risk, matched | 147 | 110 | 81 | 59 | 48 |
| Monitoring: risk, decision rule | 95 | 89 | 79 | 66 | 53 |
| Monitoring: risk, best in hindsight | 95 | 86 | 73 | 57 | 48 |
| Age + SMART rule | 147 | 118 | 89 | 65 | 46 |
| Age + risk, matched | 147 | 117 | 89 | 64 | 46 |

At 10:1 the seed-to-seed standard deviation of the 5-year cost is 0.2–0.5% of running to failure, so differences
under about a point are noise. In the sensitivity design at 10:1: SMART rule 99%, risk matched 96%, decision rule
76%, best in hindsight 75%, age replacement 90%.

## The landmark Cox model as the trigger

The landmark Cox model (`docs/landmark-model.md`) asks the question a 30-day trigger asks: given a drive's SMART
state today, will it fail in the next 30 days? Its calibration slope at 30 days is 0.91–0.92 where the survival model's
is 0.81–0.82, so it was the obvious fix for the too-cautious decision rule. It was run through the same simulation:

- **Fit.** The 30-day landmark Cox model of `landmark_study.py`, on monthly landmarks: Oct 2019 – Jun 2022
  (4.2 million drive-landmarks, 3,660 failures within 30 days) for the main design, Oct 2022 – Jun 2025 (8.1
  million, 9,918) for the sensitivity design. The second reproduces `reports/landmark.json`'s hazard ratios exactly.
  Its log-base-hazard term uses each design's own age-only Weibull curves.
- **Alarm.** Risk recomputed daily, `1 - exp(-H0(30) exp(gamma · z))`, in the same DuckDB pass as the survival
  model's, on the same drives. On the 320,558 drives seen on 2025-10-01, it agrees with the Python model at that
  landmark for 99.3% of drive-thresholds (98.8% at the worst threshold); the daily growth flag compares with the
  28-day minimum, the landmark rows with the count 28 days earlier.
- The SMART rule's and the survival model's numbers are unchanged from the tables above.

**The alarms,** 10:1:

| Design | Alarm | Threshold | Catch | False alarms per drive-year | Median lead |
|---|---|---|---|---|---|
| Main | Survival risk, matched | 0.015 | 61.8% | 0.026 | 85 days |
| Main | Landmark risk, matched | 0.0019 | 61.5% | 0.024 | 83 days |
| Main | Survival risk, decision rule | 0.10 | 41.8% | 0.007 | 39 days |
| Main | Landmark risk, decision rule | 0.10 | 21.4% | 0.0007 | 17 days |
| Main | Survival risk, best in hindsight | 0.028 | 59.2% | 0.018 | 71 days |
| Main | Landmark risk, best in hindsight | 0.0019 | 61.5% | 0.024 | 83 days |
| Sensitivity | Survival risk, decision rule | 0.10 | 34.4% | 0.013 | 28 days |
| Sensitivity | Landmark risk, decision rule | 0.10 | 23.7% | 0.006 | 25 days |

The landmark threshold steps are coarse near the rule (the next lower one, 0.0012, has false alarms of 0.047), so
its matched point has slightly fewer false alarms than the rule's.

**Cost, % of running to failure:**

| Policy | 2:1 | 3:1 | 5:1 | 10:1 | 20:1 | 10:1, sensitivity |
|---|---|---|---|---|---|---|
| Monitoring: SMART rule | 147 | 111 | 82 | 60 | 49 | 99 |
| Survival risk, matched | 147 | 110 | 81 | 59 | 48 | 96 |
| Landmark risk, matched | 141 | 107 | 79 | 58.5 | 48 | 98 |
| Survival risk, decision rule | 95 | 89 | 79 | 66 | 53 | 76 |
| Landmark risk, decision rule | 98 | 95 | 90 | 81 | 74 | 82 |
| Survival risk, best in hindsight | 95 | 86 | 73 | 57 | 48 | 75 |
| Landmark risk, best in hindsight | 91 | 82 | 73 | 58.5 | 48 | 80 |
| Age + landmark risk, matched | 141 | 114 | 87 | 63 | 46 | 97 |

![The landmark Cox model's risk as a replacement trigger](../reports/figures/49_risk_policy_landmark.png)

What it shows:

- **Calibration moves the decision rule the wrong way.** The survival model holds a growing-error state for the
  whole horizon (45× the hazard), so its 30-day risks for the drives that matter are too high. The landmark
  model's are right (6×), and far fewer drives cross 1 / cost ratio: at 10:1 it catches 21% against 42%, and costs
  81% against 66%. The threshold that turned out best for it at 10:1 is 0.0019 in the main design and 0.046 in the
  sensitivity design, 50 and 2 times below the decision rule. The survival model's inflated top had been offsetting
  the rule's real flaw, that it counts only the month's risk while a swap removes the drive's risk for the rest
  of its life. A calibrated model exposes the flaw; it does not fix it.
- **At matched false alarms it is a tie again.** 58.5% against the rule's 59.8% and the survival risk's 59.4% at
  10:1, within about a point; the seed-to-seed standard deviation is 0.4–0.6%.
- **The ranking results carry over.** In the main design the landmark alarm catches more at strict thresholds
  (36% against 25% at 0.003 false alarms per drive-year), which wins at 2:1 and 3:1 (91% and 82% against 95% and
  86%). In the sensitivity design, scored on the year the landmark study tested, it catches less at every false-
  alarm rate (28% against 33% at 0.01), as its lower PR-AUC predicted, and its best threshold costs 80% at 10:1
  against 75%.

The study's conclusion stands, and is sharper: what a risk trigger needs is a threshold set on the cost of the
decision over the drive's remaining life, not a better-calibrated 30-day probability. That threshold is tested in
`docs/life-threshold.md`: on a calibrated risk over the link it matches the best threshold in hindsight.

## Why the ranking gain doesn't become a cost gain

- The survival model beats age alone because of the SMART terms, mostly fresh growth in the media counters, and
  the rule fires on exactly those counters. At the false-alarm rate the rule runs at, the two alarms flag nearly
  the same drives.
- The simulation credits any alarm that comes in time, so an alarm that fires earlier gains nothing as long as it
  comes before the failure; it only adds the chance of being counted false. A finer ranking near the top matters
  less than whether the drives that will fail are flagged at all.
- Where the risk alarm does help is at the low-threshold end of the trade-off: it can be tuned to fire rarely and
  late, which is what cheap failures call for, and the rule can't be.

## Caveats

- The simulation treats catch, lead and false-alarm rate as fleet-wide constants. A risk alarm's catch depends on
  the drive model and age, which the simulation does not carry.
- The survival model over-predicts its top decile (see `docs/survival-model.md`). The landmark Cox model removes
  that, and moves the decision-rule threshold the wrong way (see above).
- Both alarms are measured on drives of the drive models the survival model was fitted on (25 drive models in the
  main design).
- As in the study, a proactive pull counts as a failure in the data, and the link length is a modelling choice.
  That is why both designs are reported.

## Reproduce

```
conda activate bbrel
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/risk_policy_study.py   # about 10 minutes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/risk_policy_study.py --figure
```

Needs `reports/survival.json` from `scripts/survival_study.py`. The run builds the main design's landmark rows
(Oct 2019 – Jun 2022) on first use; the sensitivity design reuses `landmark_study.py`'s. Rows and alarm days are cached in `data/survival/`.

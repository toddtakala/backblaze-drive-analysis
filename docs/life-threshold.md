# A replacement threshold from the drive's remaining life

The risk-policy study (`docs/risk-policy.md`) found its decision rule, "replace when the 30-day failure risk
exceeds 1 / cost ratio", too cautious, and a better-calibrated model (the landmark Cox) made it worse. The rule
prices only the month. This study sets the threshold from what a swap buys over the
rest of the drive's life, as the policy simulation counts it.

Code: `scripts/life_threshold_study.py` (study and figure 50), reusing `risk_policy_study.py`'s models and
simulation, `scripts/wait_option_study.py` (the option to wait, figure 60), `scripts/wait_memory_study.py` (memory,
the recalibrated risk and the link length, figure 61), `scripts/policy_bootstrap.py` (the noise, figure 62),
`scripts/policy_paths.py` (the triggers scored on the drives' histories, figure 63), `scripts/yearly_policy_study.py`
(one test year at a time, figure 64) and `scripts/bootstrap_refit.py` (the bootstrap with refitted thresholds,
figure 65). Results: `reports/{life_threshold,wait_option,wait_memory,policy_bootstrap,policy_paths,yearly_policy,
bootstrap_refit}.json` and the matching `reports/tables/*.csv`.

![The life rule against the 30-day decision rule](../reports/figures/50_life_threshold.png)

> "The SMART rule" on this page is the alarm rule plus growth, not the rule now in use. See [the note on the
> risk-policy page](risk-policy.md).

## Short answer

The rule sets the threshold right, but only on a calibrated model, and the calibrated model ranks drives less well.

- With the landmark Cox model's risk over the link, the rule lands on the best threshold without looking at the
  outcomes: within 0.1 points of the best in hindsight from 2:1 to 10:1 in the main design (at 10:1 the rule's
  0.109 is itself the best), and within 2 points at every cost ratio in the sensitivity design.
- With the survival model's risk (SMART state held fixed for the whole link), the same rule fires far too often:
  its best threshold at 10:1 is 0.29, not 0.11, and it costs 75.8% of running to failure against 57.2% at the
  best threshold.
- The landmark model's risk over a year ranks drives less well at the false-alarm rates that matter: at about 0.0122
  false alarms per drive-year it catches 47% of failures, against 52% for the survival model's 30-day risk. So the
  best trigger chosen without hindsight depends on the cost ratio. From 2:1 to 5:1 it is the life rule on the
  landmark Cox model (92.2%, 84.1%, 76.8%, against 95.8%, 90.1%, 79.9% for the 30-day decision rule). At 10:1 and
  20:1 it is still the SMART rule (60.5% and 49.3%, against 65.2% and 61.3%).
- The rule ignores the option to wait a month and decide again (below). A dynamic programme on how the risk moves
  month to month raises the threshold 1.4 to 6 times. On the landmark Cox model that helps in the 1-year test and
  costs 1 to 7 points in the 3-year test. The split follows the test period, not the link: in the 3-year test waiting
  costs more at every link from 30 to 365 days. Giving the chain a memory of the drive's past risk doesn't change it.
  The 1-year test's saving, 0.3 to 1.8 points, is within the noise once whole drive models are resampled.
- On the recalibrated survival model, waiting is the cheapest trigger without hindsight at 5:1 and 20:1 in the 1-year
  test, and within 0.3 points of the 30-day decision rule at 10:1: 85.0%, 76.0% and 70.4% of running to failure at 5,
  10 and 20:1, within 0.6 points of the best threshold in hindsight. That is 11 points under its own life rule at 10:1
  and 20:1, and 3 to 7 points under both landmark Cox triggers, and those gaps hold when drive models are
  resampled. The test year failed about half as often as the models predicted above 10% risk, which a higher
  threshold rewards. In the 3-year test the recalibrated life rule stays best at 5:1 and 10:1, and waiting costs more.
- Many of the study's one- and two-point differences are noise. Resampling drive models gives a policy's cost a
  standard deviation of about 4 points. The life rule against the best threshold in hindsight is a tie at every cost
  ratio in both tests. Refitting the recalibration, chains and best threshold inside each replicate widens the
  intervals by a median of 3% and changes whether a comparison is clear in 5 cases of 100.
- Scored on the drives' own histories instead of the simulation, waiting is clearly cheaper in only one case: on the
  recalibrated risk at 2:1 in the 1-year test, which is also the 2025-26 test year, by 2.0 points, and that is no longer
  clear once the thresholds are refitted. The simulation's 11-point saving at 10:1 from waiting on the recalibrated risk
  becomes a cost of 0.9. In the simulation the four years split two and two on waiting. On the drives the recalibrated
  life rule is clearly beaten without hindsight only by that case, by the SMART rule at 20:1 in the 3-year test (barely),
  and by itself recalibrated on the latest twelve months.
- A check on the twelve months before each year doesn't tell the years apart: the fleet's failure rate kept falling,
  and the check lagged it. Recalibrating the risk on those twelve months before applying the life rule is a small
  gain on the drives (up to 3.5 points; clearly worse in 1 case of 40, by 0.1 points).
- Every result here prices a swap's replacement as a generic new drive. A new drive put into a failed drive's slot
  fails 4.0 times as often, 13 times in its first month (`docs/location.md`). Repriced for that, in the simulation and
  on the drives, no clear comparison between triggers flips. If the excess follows every removal, SMART pulls
  included, false alarms cost more and a higher threshold is the safer side (`scripts/slot_repricing.py`, figure 69).

## The rule

The simulation (`policy_sim.params_from_alarms`) books an alarm as a catch if the drive fails within the link L
after it (365 days in the main design, 90 in the sensitivity design), turning a failure costing c into a planned
swap costing 1. Otherwise the alarm is false and costs 1. The new drive in the slot can fail within L too. For a
drive in state x today:

    keep:  c · P(fail within L | x)          swap:  1 + c · P_new(L)

    swap when  P(fail within L | x)  ≥  1 / c + P_new(L)

P_new(L) is a new drive's chance of failing within L, from the fleet's failure rate by age year: 0.0089 over 365
days, 0.0022 over 90. The rule needs the risk over L, not over 30 days. Two models supply it:

- **Landmark Cox** (`landmark_study.py`'s model), fitted directly on an L-day window, on the design's training
  landmarks with a full L days of follow-up. Main design: Oct 2019 – Sep 2021, 2.7 million drive-landmarks, 26,366
  failures within 365 days. Sensitivity design: Oct 2022 – Jun 2025, 8.2 million, 30,825 failures within 90 days.
- **Survival model** (Weibull baseline, SMART state held fixed), over L days: the 30-day alarm's model, read
  further out.

Each model's L-day risk is recomputed daily for every drive (`survival.first_alarms`, as in the risk-policy study),
on a grid of 44 thresholds plus the rule's, and run through `policy_sim.simulate` unchanged: the same 365,902 slots,
5 years, 3 seeds. The run-to-failure and SMART-rule costs reproduce `risk_policy_summary.csv` exactly (the script
checks this).

## Results

**Cost, % of running to failure,** main design (3-year test, 365-day link):

| Policy | 2:1 | 3:1 | 5:1 | 10:1 | 20:1 |
|---|---|---|---|---|---|
| SMART rule | 149.9 | 112.7 | 82.8 | 60.5 | 49.3 |
| 30-day risk > 1 / c, survival model (risk-policy study) | 95.8 | 90.1 | 79.9 | 67.1 | 53.8 |
| 30-day risk > 1 / c, landmark Cox (risk-policy study) | 98.1 | 95.1 | 90.4 | 81.5 | 74.6 |
| **Life rule, landmark Cox** | **92.2** | **84.1** | **76.8** | **65.2** | **61.3** |
| Life rule, survival model | 109.3 | 93.9 | 77.4 | 75.8 | 64.9 |
| Landmark Cox, best threshold in hindsight | 92.2 | 84.1 | 76.7 | 65.2 | 57.9 |
| Survival model (365-day), best threshold in hindsight | 99.2 | 86.5 | 72.5 | 57.2 | 48.0 |
| Age + life rule, landmark Cox | 92.2 | 91.3 | 82.4 | 67.2 | 57.6 |

Sensitivity design (1-year test, 90-day link), 10:1: SMART rule 99.3%, 30-day decision rule 75.7%, life rule on
the landmark Cox 82.2% (best in hindsight 80.5%), life rule on the survival model 88.4%. Seed-to-seed standard deviations at
10:1 are 0.1–0.5% of running to failure.

**The thresholds,** on the risk of failing within the link:

| Cost ratio | Life rule | Best, landmark Cox (main / sensitivity) | Best, survival model (main / sensitivity) |
|---|---|---|---|
| 2:1 | 0.51 / 0.50 | 0.51 / 0.90 | 0.90 / 0.90 |
| 3:1 | 0.34 / 0.34 | 0.34 / 0.51 | 0.68 / 0.68 |
| 5:1 | 0.21 / 0.20 | 0.29 / 0.29 | 0.51 / 0.38 |
| 10:1 | 0.109 / 0.102 | 0.109 / 0.164 | 0.29 / 0.29 |
| 20:1 | 0.059 / 0.052 | 0.010 / 0.142 | 0.21 / 0.29 |

## What it shows

- **The rule is right; the month was wrong.** On a calibrated model, the threshold that the simulation's own
  bookkeeping implies is the one that turns out best. The risk-policy study's gap between the decision rule
  (0.10) and the best 30-day threshold (0.028, or 0.0019 for the landmark model) was the gap between one month's
  risk and the risk over the link.
- **Calibration is now what matters for the threshold.** Held fixed for a year, the survival model's SMART state
  inflates its risk, so its best threshold sits 1.8–3.5 times above the rule. At 20:1 the landmark model's
  best is far below the rule (0.010 against 0.059), where 36% of the drives alarm on their first day in the window
  and aren't counted as false alarms (see Caveats). In the sensitivity design, scored on the quieter test year that
  every model over-predicts (`docs/landmark-model.md`), its best thresholds sit above the rule at every cost
  ratio. The rule's thresholds still cost within 2 points of those.
- **Ranking is what is left.** The survival model's 30-day and 365-day risks rank drives almost the same (panel d),
  and both beat the landmark model's year risk where most failures are caught. The landmark model wins only at
  strict thresholds (34% against 24% for the 30-day survival risk at 0.003 false alarms per drive-year), which is
  why it wins when failures are cheap. This study does not settle why its year risk ranks worse in the middle.

The next step follows: rank with the survival model and set the threshold on a calibrated version of its risk over
the link (for instance a recalibration of its L-day risk on the training landmarks), so that the trigger has both
the better ranking and the right threshold.

## The option to wait

![The option to wait against the life rule](../reports/figures/60_wait_option.png)

The life rule compares swapping today with keeping the drive for the whole link. There is a third choice: keep it a
month and decide again. A drive whose risk is high now may be lower next month, and one whose risk keeps climbing
can still be swapped then. Waiting is worth most where the risk moves a lot from month to month, and it does (panel
a). The bins are narrow, each about 20% wider than the last. But from a 7% to a 66% risk over the link, about half the
drives or more are in another bin a month later, in both designs.

`scripts/wait_option_study.py` puts every drive on the design's monthly training landmarks into one of 34 bins of
the landmark Cox model's risk over the link. The life study's model is refitted the same way. Main design: 4.0
million drive-landmarks and 3,507 failures within a month. Sensitivity design: 7.9 million and 9,785. From one
landmark to the next, the data give each bin's chance of failing within the month and of moving to each other bin.
Drives that leave without failing drop out. The chain's own risk over the link comes within 4 to 7% of the model's
overall. Two problems are solved on it.

- **The option to wait**, on the life rule's own bookkeeping, which is how the simulation counts. Compared with never
  swapping, a swap in bin s is worth 1 + c P_new(L) − c P_L(s), with P_L the chain's own risk over the link. Waiting
  a month costs nothing extra if the drive fails in it, since it would have failed anyway, and otherwise leads to next
  month's choice. Value iteration gives the best policy. The life rule is this problem with no second chance, so
  waiting can only raise the threshold.
- **Full renewal**, with no link. A swap (cost 1) or a failure (cost c) puts a new drive in the slot, drawn from the
  bins of drives under 31 days old. Every later failure of the drive counts, not only those within the link. Relative
  value iteration gives the cheapest average cost per slot-month.

In every case the option to wait swaps above one risk level and waits below it. Each threshold is the point where
swapping and waiting cost the same, interpolated between bins. Both thresholds go through the same simulation as the
life rule (`wait_option_summary.csv`).

**Thresholds** on the risk of failing within the link (`wait_option_thresholds.csv`):

| Cost ratio | Life rule (main / sensitivity) | Option to wait | Full renewal | Best in hindsight |
|---|---|---|---|---|
| 2:1 | 0.51 / 0.50 | 0.69 / 0.70 | 0.40 / 0.22 | 0.51 / 0.90 |
| 3:1 | 0.34 / 0.34 | 0.49 / 0.47 | 0.24 / 0.053 | 0.34 / 0.51 |
| 5:1 | 0.21 / 0.20 | 0.41 / 0.30 | 0.10 / 0.035 | 0.29 / 0.29 |
| 10:1 | 0.109 / 0.102 | 0.37 / 0.18 | 0.028 / 0.027 | 0.109 / 0.164 |
| 20:1 | 0.059 / 0.052 | 0.34 / 0.16 | 0.012 / 0.004 | 0.010 / 0.142 |

**Cost, % of running to failure,** in the simulation:

| Design | Policy | 2:1 | 3:1 | 5:1 | 10:1 | 20:1 |
|---|---|---|---|---|---|---|
| 3-year test, 365-day link | life rule | 92.2 | 84.1 | 76.8 | 65.2 | 61.3 |
| | option to wait | 94.8 | 85.2 | 78.0 | 72.1 | 68.6 |
| | full renewal | 92.0 | 86.2 | 77.7 | 97.4 | 64.4 |
| | best in hindsight | 92.2 | 84.1 | 76.7 | 65.2 | 57.9 |
| 1-year test, 90-day link | life rule | 99.3 | 95.5 | 88.7 | 82.2 | 77.4 |
| | **option to wait** | **97.9** | **94.3** | **88.4** | **80.5** | **75.7** |
| | full renewal | 111.4 | 133.2 | 118.1 | 96.9 | 85.1 |
| | best in hindsight | 97.8 | 94.1 | 88.1 | 80.5 | 75.4 |

What it shows:

- **In the sensitivity design it lands on the best threshold in hindsight.** There, every best threshold
  in hindsight sat above the life rule. The option to wait moves the threshold up by about that much, with no
  outcomes used: it comes within 0.3 points of the best at every cost ratio. Against the life rule it saves 1.4, 1.2,
  0.3, 1.8 and 1.7 points at 2, 3, 5, 10 and 20:1. Those savings don't survive resampling drive
  models (next section).
- **With a year's link it overshoots.** In the main design the best thresholds sit at or a little above the life
  rule from 2:1 to 10:1, and far below it at 20:1. Waiting moves the threshold well above them, to 0.37 at 10:1
  against 0.109, and costs 7 points there and 7 at 20:1. The chain moves the
  threshold most at high cost ratios, which is where the simulation punishes it most.
- **The chain forgets.** It treats a drive that has dropped to a bin as no riskier than any other drive in that bin,
  and the data say otherwise (`wait_option_memory.csv`, `--memory`). In the main design, drives at 1–3% risk whose
  risk was 10% or more on one of the last six landmarks failed at 0.61% a month, against 0.07% for the rest. That is
  nine times as often, at about twice the mean risk (0.026 against 0.012), on 4,104 drive-landmarks. And above 10%,
  a drive that was high before fails less often than one newly high: 4.6% a month against 8.1%, though its risk is
  higher (0.32 against 0.21). In the sensitivity design, drives under 1% risk that were high before fail at 1.7% a
  month, against 0.05%. A new rise means more than a lasting one, which a chain on today's risk can't tell
  apart. That suggested the overshoot came from the long link, where the error would compound. The next section
  tests it, and it doesn't hold.
- **Counting every later failure lowers the threshold, and the simulation can't credit it.** Without a link, a swap
  also removes the failures a lasting high risk would bring after the link, and the new drive is much safer. That
  lowers the threshold 1.3 to 12 times below the life rule. The simulation books a failure past the link as uncaught,
  so it can't credit those savings. There the full-renewal thresholds cost up to 38 points more than the life rule
  (at 3:1 in the sensitivity design). Whether they would pay in practice depends on how long a drive's high risk lasts, which is
  where the chain is weakest.

So the option to wait moves the threshold the right way in one test and the wrong way in the other. The next section
asks why, and whether either difference is real.

## Memory, a better ranking, the link, and the noise

![The option to wait across links and test windows](../reports/figures/61_wait_memory.png)

`scripts/wait_memory_study.py` asks three questions with one machinery. Each (test window, link) gets its own
landmark Cox model, recalibration and chain, all fitted on the design's training landmarks, and one daily pass for
every alarm. The two designs at their own links reproduce the earlier studies to 0.0 points
(`wait_memory_checks.csv`).

- **Memory.** The chain's state becomes (risk bin, memory band). The band is the drive's highest risk on the previous
  six monthly landmarks, cut at the 98th, 99.5th and 99.9th percentiles of the training risk. Solving the same
  stopping problem gives one threshold per band. In the alarm, the band comes from the drive's highest daily risk over
  the previous 182 days (`survival.first_alarms`, new `memory` option). Cells with few drive-landmarks borrow 100
  pseudo-rows from their bin pooled over bands.
- **A better ranking.** The same chains on the survival model's risk, recalibrated over the link as in
  `recalibrated_trigger_study.py`. It ranks drives better than the landmark Cox model.
- **The link.** Links of 30, 90, 180 and 365 days on the 3-year test window, and 30 and 90 days on the 1-year
  window. The two designs differed in both window and link, and this separates them.

**Cost at 10:1, % of running to failure** (`wait_memory_summary.csv`; every cost ratio is in the table):

| Test window, link | SMART rule | Landmark: life rule | wait | wait + memory | best | Recalibrated: life rule | wait | best |
|---|---|---|---|---|---|---|---|---|
| 3-year, 30 days | 104.0 | 89.8 | 92.8 | 90.8 | 88.7 | 89.5 | 89.6 | 89.5 |
| 3-year, 90 days | 90.5 | 80.9 | 82.7 | 83.2 | 80.6 | 80.4 | 79.7 | 79.2 |
| 3-year, 180 days | 77.7 | 74.6 | 76.9 | 78.1 | 74.6 | 70.4 | 73.3 | 69.8 |
| 3-year, 365 days | 60.5 | 65.2 | 72.1 | 72.8 | 65.2 | 57.7 | 65.3 | 57.2 |
| 1-year, 30 days | 112.3 | 91.4 | 93.0 | 92.0 | 90.9 | 90.6 | 90.3 | 89.6 |
| 1-year, 90 days | 99.3 | 82.2 | 80.5 | 81.0 | 80.5 | 86.8 | **76.0** | 75.4 |

What it shows:

- **The split is the test period, not the link.** On the landmark Cox model, waiting costs more than the life rule at
  every link in the 3-year test (panel a): +1.6 to +3.1 points at 30 days, +0.2 to +2.3 at 90, +0.5 to +5.4 at 180,
  +1.1 to +7.4 at 365. At the same 90-day link in the 1-year test it saves up to 1.8. At 30 days, waiting at 2:1 and
  3:1 means never swapping, because the chain's own month risk never reaches the rule's threshold.
- **The life rule holds across links.** In the 3-year test it is within 1.1 points of the best threshold in hindsight
  at 17 of 20 (link, cost ratio) pairs. The exceptions are 1.6 and 2.8 points at 30 days (3:1, 5:1) and 3.3 at
  365 days (20:1).
- **Memory doesn't fix the overshoot.** It lowers the threshold for a fresh rise and raises it for a drive that has
  been high. That is the direction the earlier check found: a fresh rise means more. At 10:1 with the 365-day link,
  the fresh-rise threshold is 0.29, against 0.37 without memory and 0.11 for the life rule. It is still far above the
  best threshold, and the simulated cost is about the same or worse than waiting without memory, except at the 30-day
  link, where memory saves up to 2.0 points: −2.0 to +2.0 points across the 3-year test's links (+0.5 to +2.0 at 365
  days), and −0.2 to +1.1 in the 1-year test at 90 days.
- **On the recalibrated risk, waiting is the cheapest of these triggers in the 1-year test** (panel d):
  97.4, 93.5, 85.0, 76.0 and 70.4% from 2:1 to 20:1. Its best thresholds in hindsight are 97.2, 93.0, 85.0, 75.4 and 70.2%,
  and its own life rule costs 99.7, 94.8, 89.3, 86.8 and 81.2%. In the 3-year test, waiting on it costs more than its life rule at
  365 days (+0.5 to +7.7) and is a wash at 30 to 180 days (−3.0 to +2.9).
- **Calibration explains part of it** (panel c, `wait_memory_calibration.csv`, `--calibration`). On the 1-year test
  window, drives above 10% risk fail about half as often as predicted. The landmark Cox model's observed ÷ expected is
  0.67 at 10–30% and 0.48 above; the recalibrated risk's is 0.58 and 0.49. A higher threshold suits an over-predicting
  model. On the 3-year window at the 365-day link, drives at 10–30% risk fail 1.6 times as often as predicted
  (landmark Cox) and 2.0 times (recalibrated). That makes a lower threshold pay, and waiting raises it.
- **But not all of it.** At the 90-day link the 3-year window also over-predicts at the top (0.80 and 0.57), and
  waiting still costs 0.2 to 2.3 points there. A change in how risk moves between the training years and the test
  isn't the cause either (`wait_memory_drift.csv`, `--drift`). A chain built on the 3-year test window's own landmarks,
  in hindsight, puts the 10:1 threshold even higher: 0.35 against 0.20 at 90 days, and 0.39 against 0.37 at 365 days.
  In that window, the monthly stopping problem and the simulation's crediting of alarms disagree, and this study
  doesn't say why.

### Which differences are real

![Paired bootstrap of the simulated cost](../reports/figures/62_policy_bootstrap.png)

`scripts/policy_bootstrap.py` reruns the comparisons 200 times. Each replicate resamples the test drives, recomputes
every trigger's catch, warning times and false-alarm rate from the same resample, and simulates every trigger with
the same seed. So a difference between two triggers is paired, and what they share cancels. Two resampling units:

- **Drives**: drives drawn with replacement, which treats them as independent.
- **Drive models**: whole models drawn with replacement. Failures cluster by model (a bad batch, a firmware bug), so
  this is the fair test of whether a result would hold on another fleet.

The thresholds stay as the studies chose them, so the intervals cover measurement and simulation, not refitting
the models. Resampling drives, a policy's cost has a standard deviation of about half a point (0.29 to 1.8).
Resampling drive models, it is about 4 points (half of them between 3.1 and 6.0), so most one- and two-point
differences are then not clear.

**Paired differences, points of running-to-failure cost, with 95% intervals from resampling drive models**
(`policy_bootstrap_pairs.csv`, which also has the drive intervals):

| Comparison | Test | 2:1 | 5:1 | 10:1 | 20:1 |
|---|---|---|---|---|---|
| Landmark: wait − life rule | 3-year, 365 days | +2.6 (−0.6, +8.2) | +1.2 (−4.3, +4.2) | **+6.9 (+1.0, +11.2)** | +7.4 (−12.8, +21.6) |
| | 1-year, 90 days | −1.4 (−4.7, +0.8) | −0.3 (−3.4, +1.7) | −1.8 (−5.5, +0.9) | −1.7 (−8.1, +5.4) |
| Landmark: memory − no memory | 3-year | +0.7 (−0.0, +1.2) | **+0.7 (+0.3, +1.2)** | **+0.6 (+0.1, +1.0)** | +0.5 (−0.0, +1.0) |
| Landmark: life rule − best in hindsight | 3-year | +0.3 (−1.8, +3.2) | +0.1 (−2.1, +3.3) | +0.0 (+0.0, +0.0) | +3.3 (−11.5, +18.8) |
| | 1-year | +1.5 (−1.2, +5.6) | +0.9 (−0.8, +3.2) | +1.8 (−0.6, +4.9) | +2.0 (−5.0, +8.4) |
| Recalibrated: wait − life rule | 3-year | +1.2 (−5.0, +9.1) | +2.3 (−4.7, +9.2) | +7.7 (−2.8, +18.5) | +2.8 (−19.9, +20.1) |
| | 1-year | **−2.4 (−6.1, −0.0)** | −4.3 (−11.1, +0.1) | **−10.8 (−19.8, −5.0)** | **−10.8 (−16.9, −5.4)** |
| Recalibrated wait − landmark life rule | 1-year | −1.9 (−4.5, +0.0) | **−3.8 (−6.8, −1.1)** | **−6.5 (−11.4, −2.8)** | **−7.1 (−13.0, −3.0)** |
| Life rule: recalibrated − landmark | 3-year | +7.1 (−3.1, +27.1) | −4.3 (−14.1, +4.5) | −7.6 (−18.0, +1.2) | −4.3 (−10.3, +1.3) |
| Landmark life rule − SMART rule | 3-year | **−57.7 (−95.7, −31.8)** | −6.0 (−22.5, +8.0) | +4.8 (−5.6, +15.6) | **+12.0 (+1.4, +27.1)** |

Bold: the interval excludes zero. What survives:

- **The SMART rule against the life rule.** The life rule wins at 2:1 and 3:1 in both tests, and in the 1-year test
  at every ratio. The SMART rule wins at 20:1 in the 3-year test.
- **Waiting on the recalibrated risk in the 1-year test**, against its own life rule (10:1, 20:1) and against both
  landmark Cox triggers (5, 10 and 20:1). Against its best threshold in hindsight it is a tie at every ratio
  (0.0 to +0.6).
- **Waiting on the landmark Cox model at 10:1 in the 3-year test** costs more. So does adding memory, by 0.6 to 2.0
  points, at three of five ratios.

What doesn't: the landmark Cox model's 0.3 to 1.8-point saving from waiting in the 1-year test; the recalibrated
life rule's 4 to 8-point lead over the landmark Cox life rule in the 3-year test; the SMART rule's lead at 10:1 in the
3-year test; and every gap between the life rule and the best threshold in hindsight. Resampling drives alone would
have called almost all of these real.

So the life rule stays the default: it is never clearly beaten by its best threshold in hindsight. Waiting on the
recalibrated risk is worth having where the model over-predicts the top, as it did in the 1-year test. That can be
checked on recent data before switching, but the check tried below would not have told the two tests apart in
advance.

## On the drives' histories, and one year at a time

The paired bootstrap left three questions. Does what the simulation credits happen on the drives? Which test period
is typical? Could a rule have told the periods apart in advance? And it held the thresholds fixed.

### Scoring the alarms on the drives themselves

![The triggers scored on the drives' histories](../reports/figures/63_policy_paths.png)

Every result so far goes through the policy simulation. It reduces an alarm to three fleet-wide numbers: the share
of failures caught within the link, the warning times, and the false-alarm rate. It applies them to the 2026 fleet
for five years. `scripts/policy_paths.py` scores the same alarm days on the test window's drives as they happened:

- A drive swapped on its first alarm day, before it fails, costs 1. Any later failure in the window is averted, and
  its replacement adds c × the new-drive hazard to the slot's end.
- A drive that fails with no alarm before it costs c, and its replacement adds c × the new-drive hazard to the
  window's end.
- The slot ends at the window's end, or when a drive that never failed left the data.

Cost is against the same sum with no swaps. There is no link: a swap is credited with every failure it averts in the
window, however late. What the scoring lacks is the simulation's five-year horizon. Intervals come from 1,000
replicates resampling whole drive models, paired across triggers. "Best on the paths" is the best threshold in
hindsight on this scoring, a floor for its risk.

**Cost on the drives' histories at 10:1, % of running to failure** (`policy_paths_summary.csv`, which also has the
simulated cost and every link):

| Test window, link | SMART rule | Landmark: life rule | wait | full renewal | best on the paths | Recalibrated: life rule | wait | best on the paths |
|---|---|---|---|---|---|---|---|---|
| 3-year, 365 days | **49.7** | 64.3 | 72.3 | 88.9 | 63.7 | 54.2 | 64.5 | 52.1 |
| 1-year, 90 days | 84.1 | 63.2 | 65.7 | 71.3 | 62.5 | 61.4 | 62.3 | 57.2 |

What it shows:

- **The simulation's gains from waiting mostly don't appear on the drives** (panel a). Waiting on the recalibrated risk
  in the 1-year test saved 10.8 points at 10:1 in the simulation. On the drives it costs 0.9 more (−5.4, +6.5), and at
  5:1 it costs 3.5 more. Only at 2:1 is it clearly cheaper, by 2.0 points (−4.4, −0.3).
  On the landmark Cox model waiting costs more on the drives at every cost ratio from 3:1 in that test,
  clearly so at 5:1 (+3.4) and 20:1 (+9.3). At 87 of the 93 (test window, link, risk, cost ratio) points, waiting
  does worse against the life rule on the drives than in the simulation.
- **Full renewal is worse than the life rule**, by 8 to 38 points in the 1-year test, clear at 2, 3, 5 and 20:1.
- **The life rule is close to the best threshold on the drives.** On the landmark Cox model it is within 0.9 points of
  it at every ratio in the 1-year test and within 0.9 in the 3-year test from 2:1 to 10:1, none of it clear. On the
  recalibrated risk it is within 2.1 points in the 3-year test from 2:1 to 10:1, and 1.0 to 4.2 points above it in the
  1-year test except at 3:1, clear at two ratios (2:1 and 10:1).
- **The SMART rule is stronger on the drives in the 3-year test.** At 10:1 it costs 49.7% against 64.3% for the
  landmark Cox life rule (+14.6, from +2.2 to +26.0) and 54.2% for the recalibrated one (+4.5, crossing zero). The
  simulation had it at 60.5% against 65.2% and 57.7%. One likely reason, not tested here: the simulation credits a
  swap only for a failure within the link, and the drives' histories credit it for any later failure in the window,
  which helps a rule that alarms early. In the 1-year test the SMART rule still loses at every ratio up to 10:1.
- **Shorter horizons rank better** (panel d). On the 3-year window at 10:1, the landmark Cox model's best threshold on
  the drives costs 51.1% on the 30-day risk, 51.7% on the 90-day, 57.6% on the 180-day and 63.7% on the 365-day. The
  recalibrated risk is flat at 50.6 to 52.1%.

### One test year at a time

![The triggers by test year, and the check before each](../reports/figures/64_yearly_policy.png)

`scripts/yearly_policy_study.py` reruns the comparison on four single test years, October to September, 2022-23 to
2025-26, with a 90-day link. Each year gets its own survival model fitted on the three years before, and its own
landmark Cox model, recalibration and chains fitted on the monthly landmarks of those years. The 2025-26 year is the
1-year design of the earlier studies, and reproduces it.

**Cost at 10:1, % of running to failure, in the simulation and on the drives' histories**
(`yearly_policy_summary.csv`, `policy_paths_summary.csv`):

| Test year | SMART rule | Landmark: life rule | wait | Recalibrated: life rule | wait | recent recalibration | best |
|---|---|---|---|---|---|---|---|
| Simulation | | | | | | | |
| 2022-23 | 83.5 | 76.0 | 79.5 | 73.3 | 74.4 | 74.1 | 72.9 |
| 2023-24 | 86.5 | 78.9 | 81.3 | 77.9 | 78.4 | 78.2 | 76.0 |
| 2024-25 | 84.7 | 75.9 | 77.1 | 78.2 | **71.9** | 76.3 | 70.5 |
| 2025-26 | 99.3 | 82.2 | 80.5 | 86.8 | **76.0** | 83.0 | 75.4 |
| Drives' histories | | | | | | | |
| 2022-23 | 61.2 | 68.8 | 74.6 | 58.4 | 66.8 | 58.2 | 56.8 |
| 2023-24 | 61.2 | 69.9 | 77.1 | 57.0 | 70.0 | 56.5 | 55.8 |
| 2024-25 | 69.5 | 62.0 | 68.1 | 56.6 | 60.7 | 55.6 | 53.9 |
| 2025-26 | 84.1 | 63.2 | 65.7 | 61.4 | 62.3 | 58.1 | 57.2 |

"Best" is the recalibrated risk's best threshold in hindsight, on the simulation or on the drives.

- **In the simulation, waiting on the recalibrated risk wins in two years of four.** It saves 6.2 points at 10:1 in
  2024-25 and 10.8 in 2025-26, and costs 0.5 more in 2023-24 and 1.1 more in 2022-23. At 2:1 in 2022-23 its chain
  never swaps.
- **On the drives, waiting wins in one case.** On the recalibrated risk it costs more than its life rule at 10:1 and
  20:1 in all four years, clearly in 2022-23 and 2023-24 (+8.4 to +21.7) and at 20:1 in 2024-25. It is clearly cheaper
  only at 2:1 in 2025-26 (−2.0, from −4.5 to −0.2). On the landmark Cox model it is clearly worse in 14 of the 16
  (year, ratio) cases from 3:1 up.
- **The recalibrated life rule is the cheapest trigger on the drives without hindsight at 10:1 in every year**, with or
  without the recent recalibration below, and within 1.2 to 4.2 points of its best threshold there. It clearly beats
  the landmark Cox life rule at every ratio in 2023-24 and at 10 and 20:1 in 2022-23. It clearly beats the SMART rule
  at 2 to 5:1 every year and at 10 and 20:1 in 2024-25 and 2025-26, and ties it at 10 and 20:1 in the first two years.

So on the drives the four years agree from 3:1 up: waiting doesn't pay. Without hindsight, only three triggers clearly
beat the recalibrated life rule, there or in the 3-year window with its 365-day link: waiting at 2:1 in 2025-26, the
SMART rule at 20:1 in the 3-year window (by 17.7 points, but the interval, 0.0 to 57.1, all but touches zero), and
the same rule recalibrated on the latest twelve months (below). In
the simulation the years split two and two. Neither test window was the odd one; the simulation's crediting of the
waiting rule is what disagrees with the drives.

### A check before each year

Two rules are decided at the start of each year from data before it. **Recent recalibration** refits the risk's scale
on the latest twelve monthly landmarks with a full link of follow-up (logistic, as in the recalibrated trigger study)
and applies the life rule to it. **Switch** uses the option to wait if, on those landmarks, drives above 10% risk
failed less than 0.8 times as often as predicted, and the life rule otherwise.

**Observed ÷ expected failures above 10% risk** (`yearly_policy_calibration.csv`, `--calibration`):

| Test year | Landmark Cox: the 12 months before | the year itself | Recalibrated: the 12 months before | the year itself |
|---|---|---|---|---|
| 2022-23 | 0.98 | 1.13 | 1.05 | 0.76 |
| 2023-24 | 1.03 | 0.78 | 1.04 | 0.76 |
| 2024-25 | 0.96 | 0.68 | 0.90 | 0.57 |
| 2025-26 | 0.82 | 0.56 | 0.82 | 0.53 |

- **The switch never fires.** The check stays above 0.8 every year, just above it (0.82 on both) before 2025-26. The
  fleet's failure rate fell year after year, and a check on the year before lags it: the recalibrated risk
  over-predicted the top in every test year (0.53 to 0.76) and the check said so only in the last two.
- **Calibration doesn't pick the years.** In the simulation, waiting on the recalibrated risk wins in 2024-25 and
  2025-26 (top 0.57 and 0.53), but not in 2023-24 at 0.76 or 2022-23 at 0.76. On the drives it wins only at 2:1 in
  2025-26. A switch on the recalibrated risk set at 0.9 would have fired before 2024-25 (0.897) and 2025-26 (0.82): years
  where waiting wins in the simulation, and on the drives costs 4.1 and 0.9 points more at 10:1.
- **Recent recalibration is a small gain on the drives.** Against its own life rule it is clearly worse in
  only 1 of 40 cases, on the landmark Cox model at 2:1 in 2025-26, by 0.1 points. On that model it is clearly
  cheaper at every ratio in 2022-23 (1.3 to 2.6 points) and at 3, 10 and 20:1 in 2023-24 (1.7 to 3.5).
  On the recalibrated risk it is clearly cheaper at 2 and 10:1 in 2025-26 (1.0 and 3.3) and in 2024-25
  (0.6 and 1.0), and at 5:1 in 2022-23 (0.7). In the simulation it moves the cost by −3.7 to +1.1
  points at 10:1; its largest saving, 3.7 in 2025-26, is a third of what waiting saved there.

### Refitting the thresholds inside the bootstrap

![Paired intervals with the thresholds fixed and refitted](../reports/figures/65_bootstrap_refit.png)

The paired bootstrap held every threshold as the studies chose it. `scripts/bootstrap_refit.py` refits, in each of
200 drive-model replicates, every step that sets a threshold from data: the recalibration, the option-to-wait chains,
and the best threshold in hindsight (over a grid of 120). The same draw of drive models, with its multiplicity,
weights the training rows and the test drives. Each replicate is scored both ways, with the thresholds fixed and
refitted, in the simulation and on the drives' histories. The two risk models themselves stay fixed: refitting them
too would take about 20 hours.

**Paired differences at 10:1, points of running-to-failure cost, 95% intervals** (`bootstrap_refit_pairs.csv`, every
ratio and pair):

| Comparison | Test | Simulation, fixed | refitted | Drives' histories, fixed | refitted |
|---|---|---|---|---|---|
| Landmark: wait − life rule | 3-year | **+7.0 (+0.3, +12.2)** | **+6.5 (+0.7, +11.5)** | **+8.6 (+0.1, +14.7)** | +8.0 (−2.7, +14.4) |
| | 1-year | −2.3 (−5.4, +0.7) | −2.2 (−5.6, +1.5) | +2.6 (−0.1, +5.0) | +2.8 (−0.3, +8.3) |
| Recalibrated: wait − life rule | 3-year | +7.3 (−3.4, +18.8) | +4.1 (−15.8, +15.4) | +10.7 (−5.5, +28.1) | +7.5 (−26.3, +25.9) |
| | 1-year | **−11.3 (−17.9, −4.4)** | **−10.8 (−17.0, −3.6)** | +1.2 (−6.6, +7.4) | −0.1 (−8.6, +11.5) |
| Life rule: recalibrated − landmark | 3-year | −7.2 (−16.3, +0.9) | −4.8 (−16.0, +14.0) | −10.0 (−21.8, +1.2) | −7.5 (−23.5, +26.2) |
| | 1-year | +4.8 (−0.2, +10.4) | **+4.6 (+0.1, +9.2)** | −1.0 (−10.5, +6.9) | −1.3 (−10.5, +6.2) |

- **Refitting barely widens the intervals.** Across the 100 comparisons that involve a refitted threshold (both tests,
  five ratios, simulation and drives, best in hindsight aside), the median interval is 3% wider. Nine in ten are at
  most 1.8 times as wide, and the means move by a median of 0.4 points. With the thresholds fixed 26 are clear and with
  them refitted 27, 24 of them the same. Three become clear, all in the 1-year simulation: waiting on the
  recalibrated risk against the landmark life rule at 3:1 (−2.2) and against its own life rule at 5:1 (−4.8), and the recalibrated
  life rule's extra cost over the landmark one at 10:1 (+4.6). Two on the drives stop being clear: waiting on the
  recalibrated risk at 2:1 in the 1-year test (−1.7, its interval just reaching zero), and landmark Cox waiting
  at 10:1 in the 3-year test (+8.0, down to −2.7).
- **The simulation's verdicts on waiting survive the refit.** Waiting on the recalibrated risk in the 1-year test
  still saves 11 points at 10:1, and landmark Cox waiting in the 3-year test still costs 6. So their gap from the
  drives' histories isn't noise in the thresholds either.
- **The life rule's thresholds hardly move.** On the landmark Cox model they don't depend on the data. On the
  recalibrated risk the 95% range at 10:1 is 0.100 to 0.119 in the 1-year test and 0.126 to 0.318 in the 3-year test.
  The best threshold in hindsight moves far more: 0.009 to 0.238 on the landmark Cox model in the 3-year test at 10:1.
  Re-picked on each replicate, it beats the life rule there by 4.0 points (0 to 13.5) in the simulation, and by 1.3
  to 3.1 at every ratio in the 1-year test; by construction it never loses in the simulation. On the drives the same
  re-picked thresholds do worse than the life rule on average: −10.5 points (−90.1, +19.8) at 10:1 in the 3-year test
  and −2.3 (−6.1, +3.8) in the 1-year test, life rule minus best.

## Caveats

- As in the risk-policy study, the simulation treats catch, lead and false-alarm rate as fleet-wide constants, and
  the link length is a modelling choice; the rule inherits it, which is the point (it prices what the simulation
  counts), and also a limit.
- At low thresholds on a year's risk, most drives alarm on their first day in the window; such alarms are excluded
  from the false-alarm rate, as in the study. Figure 50's panel d shows only thresholds where under 1% of drives
  do. The simulated costs use every threshold.
- The rule ignores the option to wait and swap later. The sections above price it: in the simulation it pays in the
  1-year test and costs in the 3-year test at every link, with or without memory; on the drives' histories it is
  clearly cheaper only at 2:1 in the 1-year test.
- The refit bootstrap refits every threshold-setting step but holds the two risk models fixed; refitting them could
  widen the intervals further. Four single test years are still four draws of the fleet's year-to-year swings, all
  in a period when the failure rate fell.
- Scoring on the drives' histories sees only failures within the test window, so a swap's benefit after the window
  is lost, and a year is short for the 365-day risk. It credits a swap for any later failure in the window, where the
  simulation credits only those within the link. Neither is the truth: they bracket how much a swap is worth, and apart
  from 2:1, the option to wait does well only under the simulation's crediting.
- The option-to-wait chain is Markov on 34 bins of one model's risk, fitted on the training landmarks. Drives that
  leave without failing are dropped, and the chain's own risk over the link runs 4 to 7% above the model's.

## Reproduce

```
conda activate bbrel
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/life_threshold_study.py   # about 10 minutes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/life_threshold_study.py --figure
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/wait_option_study.py      # about 30 minutes
PYTHONPATH=src python scripts/wait_option_study.py --memory
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/wait_option_study.py --figure
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/wait_memory_study.py      # about an hour
PYTHONPATH=src python scripts/wait_memory_study.py --calibration
PYTHONPATH=src python scripts/wait_memory_study.py --drift
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/wait_memory_study.py --figure
PYTHONPATH=src python scripts/policy_bootstrap.py                                                        # about 50 minutes, 20 processes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/policy_bootstrap.py --figure
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/yearly_policy_study.py    # about an hour
PYTHONPATH=src python scripts/yearly_policy_study.py --calibration
PYTHONPATH=src python scripts/policy_paths.py                                                            # a few minutes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/policy_paths.py --figure
PYTHONPATH=src python scripts/yearly_policy_study.py --figure
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/yearly_policy_study.py --figure
PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB BBREL_DUCKDB_THREADS=16 python scripts/bootstrap_refit.py        # about 2.5 hours, 20 processes
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/bootstrap_refit.py --figure
```

Needs `reports/survival.json` and `reports/tables/risk_policy_summary.csv` (from `scripts/risk_policy_study.py`).

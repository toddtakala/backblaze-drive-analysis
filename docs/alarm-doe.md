# A designed experiment on the alarm rule

The alarm rule has settings: which SMART counters it listens to, how many pending sectors it tolerates, whether an
alarm must hold for two days. This page tests all of them at once with a two-level factorial experiment, the way a
process engineer would test machine settings, and asks which setting changes lower the cost of running the fleet.

It is a computer experiment. The factors are settings of the rule, which this study controls. Nothing is done to a
drive: each rule is replayed on what Backblaze recorded.

Code: `src/bbrel/doe.py` (the design and the effects), `scripts/alarm_doe.py` (the experiment, figure 89),
`tests/test_abtest.py`. Results: `reports/alarm_doe.json` and `reports/tables/alarm_doe_*.csv`.

![The experiment's effects, and how they change with time](../reports/figures/89_alarm_doe.png)

## Short answer

- **No setting change beats the rule in use.** Of the 64 rules, the one in use (a pending or offline-uncorrectable
  sector, or a reported uncorrectable error) is the cheapest on the six years used to pick, and again on the three
  later years that played no part in picking.
- **The rule this study recommended earlier costs more.** Adding reallocated-sector growth raises the share of
  failures caught from 59 % to 66 % on the three most recent years, which is why it was recommended. It also raises cost, by 5.6 planned swaps per
  1,000 drives a year on the first six years and 12.2 on the last three, because the extra alarms swap many drives
  that would not have failed that year.
- **How long you watch changes the answer.** Raising the pending-sector threshold to 8 looks like a saving after three
  months and is a loss after twelve. A swap is paid for on the day of the alarm, and the failure it prevents often
  comes months later.

## The design

| Factor | Low setting | High setting |
|---|---|---|
| pending | any pending or offline-uncorrectable sector | 8 or more |
| uncorrectable | reported uncorrectable errors ignored | listened to |
| reallocated | growth in reallocated sectors over 7 days ignored | listened to |
| timeouts | growth in command timeouts over 7 days ignored | listened to |
| CRC | growth in interface CRC errors over 7 days ignored | listened to |
| two days | alarm on the first day of a signal | only if it holds two days running |

- **Runs.** Every combination: 2⁶ = 64 rules. A rule alarms on the first day any signal it listens to appears.
- **Drives.** Those in service on 30 September with none of the six signals in the 30 days before, of the drive models
  still in service in 2026. Every rule starts from the same drives, about which a technician has nothing yet.
- **Response.** Cost per 1,000 drives over the following year, in planned swaps. A swap on the first alarm costs 1. A
  failure with no alarm on an earlier day costs 10, the study's usual ratio.
- **Blocks.** Each of the study's nine test years (October to September, 2017–18 to 2025–26) is one block, in which
  all 64 rules are run. A block gives one estimate of every effect, and the spread across blocks gives its interval.
  A rule's result is exact given its year, so run order is not randomized and there is no other error term.
- **Screening and checking.** The first six years pick the rule. The last three check the pick.
- **Many terms.** Six main effects and fifteen two-factor interactions are tested. A term counts as established only
  if its interval still excludes zero after it is widened for 21 tests (Bonferroni). With six blocks that is a strict
  standard, and the table says which terms meet it.

## What the six screening years show

The average rule costs 86.5 per 1,000 drives a year. An effect is the average cost at the high setting minus the
average at the low setting, so a negative effect is a saving.

| Term | Effect on cost per 1,000 | 95 % interval | Years with that sign | From 16 runs |
|---|---|---|---|---|
| timeouts | +7.46 | -0.31 to +15.22 | 6 of 6 | +7.16 |
| uncorrectable | -7.30 | -12.01 to -2.59 | 6 of 6 | -7.31 |
| uncorrectable × reallocated | +6.39 | +1.49 to +11.29 | 6 of 6 |  |
| two days | +2.70 | +0.56 to +4.83 | 6 of 6 | +2.24 |
| **CRC** | +2.37 | +1.36 to +3.38 | 6 of 6 | +2.37 |
| reallocated | -1.48 | -13.80 to +10.83 | 1 of 6 | -1.49 |
| pending | +1.34 | -0.55 to +3.23 | 4 of 6 | +1.33 |
| uncorrectable × timeouts | +0.90 | +0.08 to +1.72 | 5 of 6 |  |
| timeouts × CRC | -0.86 | -1.73 to +0.01 | 6 of 6 |  |
| reallocated × timeouts | +0.81 | -0.07 to +1.68 | 5 of 6 |  |
| pending × reallocated | -0.42 | -1.05 to +0.22 | 3 of 6 |  |
| uncorrectable × two days | +0.31 | -0.30 to +0.92 | 4 of 6 |  |

Bold marks the one term that meets the strict standard: listening to CRC errors costs more, in every year. Three more
exclude zero at 95 % and have the same sign in all six years, so they are likely real: listening to uncorrectable
errors saves about 7 per 1,000, waiting for a second day costs about 3, and reallocated-sector growth costs more when
uncorrectable errors are already listened to (the interaction, +6.4).

That interaction is why the reallocated-sector factor has a wide interval and a main effect near zero. Where a rule
ignores uncorrectable errors, reallocated growth stands in for them and helps. Where a rule already listens to them,
as the rule in use does, reallocated growth mostly adds swaps. One number can't describe a factor whose effect
depends on another, and a one-factor-at-a-time study would have missed it.

**The pick.** Every likely-real effect points to the setting the rule in use already has, and no rule of the 64 has a
lower average cost: the rule in use costs 72.1, the next three 74.0 (pending raised to 8), 75.4 (CRC added) and 75.7
(two days), and the worst 99.6. So the experiment picks no change, and the same procedure picks no change at cost ratios of 5 and 20.

## A quarter of the runs would have found the main effects

The last column of the table is from a 16-run fraction of the design (a 2⁶⁻² design, with CRC = pending ×
uncorrectable × reallocated and two days = uncorrectable × reallocated × timeouts). Its six main effects are within
0.5 of the full experiment's. What it can't do is separate uncorrectable × reallocated from two other interactions
that share its column (pending × CRC and timeouts × two days), and that interaction is the one that matters for the
rule this study had recommended. Sixty-four runs were cheap here. On a real machine they often aren't, and the
fraction is the design you would run first.

## How long you watch

The same six main effects, measured after 3, 6, 9 and 12 months of each screening year:

| Setting | 3 months | 6 months | 9 months | 12 months |
|---|---|---|---|---|
| pending | -0.22 | +0.22 | +0.82 | +1.34 |
| uncorrectable | -0.91 | -2.53 | -4.48 | -7.30 |
| reallocated | +2.44 | +2.64 | +2.00 | -1.48 |
| timeouts | +1.36 | +2.44 | +4.37 | +7.46 |
| CRC | +1.05 | +1.42 | +2.18 | +2.37 |
| two days | +0.68 | +1.17 | +1.77 | +2.70 |

The pending threshold changes sign: tolerating up to 7 pending sectors saves swaps in the first quarter and costs
failures by the end of the year. The benefit of listening to uncorrectable errors grows eightfold from 3 to 12
months. An experiment or an A/B test that stopped after one quarter would have picked the wrong pending threshold.
The A/B test in [ab-test.md](ab-test.md) runs for a year for this reason.

## The check on three later years

The rule in use is the cheapest of the 64 again on 2023–24 to 2025–26 (61.8 per 1,000 a year). The rule this study
recommended earlier, the rule in use plus reallocated-sector growth, ranks 27th (74.0). Both rules scored on every
drive:

| Year | Drives | Rule in use | Challenger | Difference | z |
|---|---|---|---|---|---|
| 2023-09-30 to 2024-09-30 | 223,071 | 67.83 | 75.37 | +7.54 | +12.0 |
| 2024-09-30 to 2025-09-30 | 273,218 | 57.79 | 69.96 | +12.18 | +25.7 |
| 2025-09-30 to 2026-09-30 | 313,758 | 59.71 | 76.67 | +16.97 | +38.3 |

It costs more in each of the three years. That rule becomes arm B of the A/B test, which asks the same question on
data that did not exist when this was written.

## Limitations

- **A replay, not an intervention.** A swap is counted, not carried out. The drive that would have replaced a swapped
  one is not followed, and a technician's swap might itself change what is recorded.
- **Drives that start clean.** Drives already showing a signal are left out, about 4 % of the fleet at the latest
  freeze. The result says which rule to apply to new alarms, not what to do with drives already alarming.
- **One cost ratio at a time.** The pick was the same at 5, 10 and 20 planned swaps per unplanned failure. A much
  higher ratio would favour more alarms.
- **A year is still a cut-off.** A swap in month eleven has one month to prove itself. A longer horizon would favour
  sensitive rules a little more than this does.
- **Six blocks.** The intervals rest on six yearly estimates of each effect. The fleet was far smaller in the early
  years (25,000 tested drives in 2017–18 against 314,000 in 2025–26), and each year counts equally.
- **The levels are this study's choice:** 8 sectors, 7 days, two days. Other levels could behave differently.

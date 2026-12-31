# Did any drive model get more reliable over time?

Mostly the data can't say, and where it can, the answer is usually no. This is growth *tracking*: Drive Stats records no design
changes or fixes, so it can show whether failures changed, never why.

**The question.** At the same age, do drives of one model installed later fail less than the ones installed first? Install date (first
day seen, less power-on age) stands in for build date, which isn't published.

**The method** (`bbrel.growth`). Each drive's expected failures come from its own model's rate at each age, and from how the rest of the
fleet did in the same months, so aging and bad months aren't read as decline. What is left over is compared by install month. The intervals
leave out one install month at a time, because drives installed together fail together. Results are corrected for testing many models.

## Results

28 models have 20 or more failures with a trusted age.

| Verdict | Models |
|---|---|
| No clear change | 23 |
| Improving | None |
| Getting worse | 1: HUH721212ALN604, 1.53× the failures per year of later installation (1.34–1.73) |
| Can't tell: installed too close together | 4 |

Pooled over the 24 models with enough spread, the ratio is 0.97 per year (0.81–1.15): no general trend.

![Reliability growth](../reports/figures/80_reliability_growth.png)

**The usual growth chart misleads here.** Crow-AMSAA plots failures against accumulated drive-years. On that clock 15 models look worse
and 2 better, because the drives grew older. On a clock of *expected* failures, which allows for age, 1 looks worse and 4 better.

**One model came close to improving.** ST12000NM001G's change is 0.64 per year (0.46–0.87), but after correcting for testing many models its p is
0.065, so it isn't clear. Until December 2026 the study's age rule left out 5,452 brand-new drives whose first day has no reading, and without
them this model did look clearly better (0.62). HUH721212ALN604 got worse under both rules.

## What it can't show

- **Two explanations can't be separated.** At a fixed age, a drive installed a year later is also seen a year later. "Later drives are
  better" and "conditions improved" give the same data. The rest of the fleet helps with the second, not fully.
- **"No clear change" isn't "no change".** On made-up fleets, a model improving 40 % a year was detected 26 % of the time, and one
  improving 15 % a year, 2 %. Only large changes show.
- The method itself holds up on made-up fleets: its 95 % intervals covered the truth 93–99 % of the time, and it called a change in
  0–2 % of the fleets that had none. The drive-years chart called 80–100 % of those same fleets worse.

Tables: `growth_by_model.csv`, `growth_curves.csv`; headline numbers in `reports/growth.json`.
Run: `PYTHONPATH=src python scripts/growth_study.py`.

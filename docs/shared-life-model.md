# One life model for all drive models at once: tried, not adopted

Today each drive model gets its own Weibull life model, or a constant rate when it has too few failures. 24 of 49 models have a Weibull.
Here all 49 get one, and they inform each other (a hierarchical Bayesian Weibull, `bbrel.hierarchical`): a model with many failures keeps
its own answer, and one with few leans toward what drives usually do.

**The test was fixed first.** At every half-year from April 2018 the data are frozen and failures forecast six months ahead. The shared
model would replace today's if its error across drive models were lower at 13 or more of the 17 half-years.

## Result: it isn't better

| Six months ahead, 17 half-years | Shared model | Today's models | Last quarter's rate | Last year's rate |
|---|---|---|---|---|
| Median error across drive models | 36 % | 37 % | 31 % | 30 % |
| Shared model's error is lower at | | 10 of 17 | 5 of 17 | 4 of 17 |

At 12 months it beats today's models at 8 of 16. Today's life models stay, and so do the frozen forecasts.

![Shared life model](../reports/figures/81_shared_life_model.png)

**Why sharing doesn't help here.** The whole fleet's rate moves a lot from year to year, and no life model by age can see that. The simple recent rates win because they follow it. Both life models missed 2020 by the same margin.

**Where it does help: models with few failures.** For models with under 20 failures so far, the total error is 0.73 failures per actual
failure, against 1.17 for today's method. This wasn't the deciding test, so it is a lead, not a finding.

**What it adds for reading, not forecasting:** a life model with honest uncertainty for all 49 drive models. 19 almost surely wear out (over
95 % probability), 8 almost surely fail less with age, and the other 22 can't be called.

**The answer doesn't depend on the age rule.** The rule used until December 2026 left out 5,452 brand-new drives (see the reliability growth page). Under it the shared
model beat today's models at 8 of 17 half-years: also short of 13.

## Checks

- On 60 made-up fleets with known answers, its 90 % intervals held the true value 88–92 % of the time.
- Chains were run until they agreed (R-hat at most 1.013, at least 430 effective samples) at every half-year. A first, shorter run had not
  converged at the earliest ones; under the old age rule both runs gave 8 of 17.
- On made-up data, models with 40,000 drives keep the shape they get on their own, within 5 %.

Run: `PYTHONPATH=src python scripts/hierarchical_study.py`. Tables: `hierarchical_*.csv`; headline numbers in `reports/hierarchical.json`.

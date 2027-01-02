# An A/B test of two alarm rules, frozen before the data

An A/B test assigns units to two treatments at random and compares one metric. This page runs one on the SMART
alarm rule. It covers the parts of A/B testing that most often go wrong: how many false alarms the test itself
raises, how large a test needs to be, when you may look at the results, and how long the test must run.

**It is a shadow test.** Nobody outside Backblaze can act on a drive, so no drive is really swapped. Each arm is
scored by its own rule on what Backblaze recorded. Everything else is as in a live test: the drives were assigned at
random, and the rules, the metric, the looks and the stopping boundaries were written down before the outcome data
existed.

Code: `src/bbrel/abtest.py` (the arithmetic), `scripts/ab_test.py` (the rehearsals, the freeze and the scorer, figure
88), `tests/test_abtest.py`. Results: `reports/ab_test.json`, `reports/tables/ab_test_*.csv`. The frozen design:
`predictions/ab_test_2026-09-30.json` and the drive list beside it.

![A/A tests and the yearly difference](../reports/figures/88_ab_test.png)

## Short answer

- **The planned test raises false alarms 4.8 % of the time,** against the 5 % it allows. This was measured by 2,000
  random splits of each of nine past years in which both halves got the same rule (A/A tests).
- **Two common shortcuts break it.** Looking every week and stopping at the first significant result finds a
  difference that is not there 32 % of the time. Counting each drive-day as its own drive finds one 89 % of the time.
- **The test is large enough, if the recent past repeats.** With 175,000 drives in each arm it has an 88 % chance of
  showing the average difference of the last three years at the first look, and near certainty by the second. The
  difference was smaller in earlier years: averaged over all nine, the chance is 48 % at the first look and 94 % at
  the fourth.
- **It has to run for a year.** After one quarter even the rule in use costs slightly more than doing nothing (14.7
  against 14.4 per 1,000 drives). After a year it costs a third less (61.8 against 92.3).
- **Expected result:** rule B costs more. The [designed experiment](alarm-doe.md) found it does, by about 12 planned
  swaps per 1,000 drives a year on the three most recent years.

## The design, as frozen

| | |
|---|---|
| Question | Over a year, does rule B cost less per drive than rule A? |
| Arm A | The rule in use: a pending or offline-uncorrectable sector, or a reported uncorrectable error |
| Arm B | Rule A, or reallocated sectors that grew in the last 7 days. This study recommended it earlier because it catches more failures |
| Drives | The 350,252 drives in service on 30 September 2026 with no signal in the 30 days before (of 365,902 in service) |
| Assignment | By a hash of each serial number: 175,044 drives to A and 175,208 to B. Anyone can recompute it, and nobody could steer it |
| Metric | Cost per drive in planned swaps: 1 for a swap on the arm's first alarm, 10 for a failure with no alarm on an earlier day |
| Test | Difference in mean cost, B minus A, over its standard error; two-sided, 5 % |
| Looks | Four: 31 December 2026, then 31 March, 30 June and 30 September 2027. The test stops at the first look whose boundary is crossed |
| Guardrails | Share of failures caught, swaps and unplanned failures per 1,000 drives; the arm sizes (a fair split has p above 0.001) |

The two arms are alike before the test: mean age 3.84 years in both, mean capacity 16.65 and 16.68 TB, the same 49
drive models, and each manufacturer's share within half a percentage point. The split's sample-ratio check gives
p = 0.78.

The design was written on 31 December 2026. Backblaze had not published any of the quarter it first looks at: the
archive's address returned 404 that day. The file carries a checksum, the drive list has its own, and the scorer
refuses to run if either has changed.

## Does the test itself cry wolf? A/A tests

Before trusting a test, run it where the true difference is zero. Each of the nine past years (October to September,
2017–18 to 2025–26) was treated as a run of the test: the drives in service at its start were split at random 2,000
times, and both halves were scored by rule A. A sound test should find a difference in about 5 % of the splits.

| Way of testing | Splits that found a difference | Range over the nine years |
|---|---|---|
| One look, at the end of the year | 4.7 % | 3.9–5.3 % |
| A look every week, each at 1.96 | 31.8 % | 28.4–35.5 % |
| The four quarterly looks, each at 1.96 | 12.3 % | 9.7–14.1 % |
| The four quarterly looks, at their planned boundaries | 4.8 % | 4.0–5.6 % |
| Alarm days over drive-days, each day counted as its own drive | 88.7 % | 87.7–90.3 % |

- **One look, or the four planned looks at their boundaries, hold 5 %.** Failures on this fleet come in clusters, but
  a cluster hits both arms alike when drives are assigned at random, so it does not fool the test.
- **Looking often and stopping when it looks significant does not.** Four looks at the usual 1.96 raise the rate to
  12 %, and weekly looks to 32 %. The planned boundaries are strict early and near 1.96 at the end (4.05, 2.86, 2.34,
  2.02, the O'Brien-Fleming shape), which spends the 5 % once across all four looks.
- **The unit of the test must be the unit that was assigned.** Drives were assigned, so drives are compared. Comparing
  alarm days over drive-days, as if each day were a separate drive, treats one drive's hundred alarm days as a hundred
  independent results. It reports a difference in 89 % of splits where there is none.

## How large a test has to be

Failures are rare, so a test on the failure rate itself needs a great deal of exposure. For drives that start clean
the rate is 0.97 % a year, and to detect a cut in it with 80 % power at 5 %:

| Cut in failure rate | Drive-years in each arm |
|---|---|
| 50 % | 4,863 |
| 30 % | 15,308 |
| 20 % | 36,470 |
| 10 % | 153,983 |

The test here compares cost, not the failure rate, and both rules see the same failures, so it needs less. From the
three most recent years, with the frozen arm sizes:

| Look | Through | Boundary on z | Standard error per 1,000 | Expected B − A | Smallest difference seen 80 % of the time | Chance of seeing the expected one |
|---|---|---|---|---|---|---|
| 1 | 2026-12-31 | 4.048 | 1.00 | +5.19 | 4.88 | 88 % |
| 2 | 2027-03-31 | 2.862 | 1.39 | +8.15 | 5.16 | 100 % |
| 3 | 2027-06-30 | 2.337 | 1.72 | +10.34 | 5.46 | 100 % |
| 4 | 2027-09-30 | 2.024 | 2.05 | +12.23 | 5.87 | 100 % |

The expected difference is the one both rules show when scored on every drive of those years. If rule B really costs
about 5 more per 1,000 drives in the first quarter, the test has an 88 % chance of showing it at the first look. That
5 is the average of the last three years. Year by year, with today's arm sizes (from `ab_test_years.csv`), the chance at
the first look runs from almost none in 2018–20 to 98 % in 2025–26.

## Why the test runs for a year

A swap is paid for on the day of the alarm. The failure it prevents may be months away. Average of the three most
recent years, cumulative cost per 1,000 drives at each look:

| Look | Cost per 1,000: run to failure | Rule A | Rule B | Caught, A | Caught, B |
|---|---|---|---|---|---|
| 1 | 14.4 | 14.7 | 19.9 | 41 % | 48 % |
| 2 | 34.6 | 29.0 | 37.2 | 51 % | 58 % |
| 3 | 61.4 | 44.3 | 54.6 | 58 % | 65 % |
| 4 | 92.3 | 61.8 | 74.0 | 59 % | 66 % |

At the first look the rule in use has cost slightly more than running every drive to failure. By the fourth it has
cost a third less. A test stopped at one quarter would conclude that alarms don't pay. The designed experiment shows
the same thing for a single setting, whose effect changes sign between 3 and 12 months.

## The test, run on nine past years

The frozen design, rerun on each past year with its own random assignment:

| Year | Drives | Failures | Run to failure | Rule A | Rule B | B − A, every drive | B − A, split test | Split stopped at look |
|---|---|---|---|---|---|---|---|---|
| 2017-09-30 to 2018-09-30 | 25,374 | 194 | 76.5 | 58.4 | 68.7 | +10.29 (z +4.4) | +16.65 (z +1.9) |  |
| 2018-09-30 to 2019-09-30 | 51,253 | 968 | 188.9 | 128.3 | 119.2 | -9.17 (z -3.1) | -2.21 (z -0.3) |  |
| 2019-09-30 to 2020-09-30 | 75,768 | 706 | 93.2 | 69.6 | 78.0 | +8.39 (z +5.7) | +5.95 (z +1.2) |  |
| 2020-09-30 to 2021-09-30 | 112,844 | 740 | 65.6 | 48.4 | 58.3 | +9.93 (z +11.6) | +8.09 (z +2.3) | 2 |
| 2021-09-30 to 2022-09-30 | 152,376 | 1,501 | 98.5 | 62.8 | 69.6 | +6.77 (z +9.3) | +0.60 (z +0.2) |  |
| 2022-09-30 to 2023-09-30 | 186,215 | 2,001 | 107.5 | 65.3 | 72.4 | +7.14 (z +10.8) | +8.84 (z +3.0) | 2 |
| 2023-09-30 to 2024-09-30 | 223,071 | 2,533 | 113.6 | 67.8 | 75.4 | +7.54 (z +12.0) | +5.92 (z +2.2) | 4 |
| 2024-09-30 to 2025-09-30 | 273,218 | 2,409 | 88.2 | 57.8 | 70.0 | +12.18 (z +25.7) | +9.21 (z +4.1) | 1 |
| 2025-09-30 to 2026-09-30 | 313,758 | 2,360 | 75.2 | 59.7 | 76.7 | +16.97 (z +38.3) | +14.03 (z +6.6) | 1 |

- **Direction.** At the end of the year, the split test's sign agreed with the every-drive answer in all nine years.
- **Stopping.** The boundary was crossed in five years: at the first look twice, at the second twice and at the
  fourth once. In four of the first five years it was never crossed. The tested fleet was then at most half its
  present size, and the test said "no difference shown", which is the right answer for a test that small.
- **One year disagrees.** In 2018–19 rule B was cheaper, by 9.2 per 1,000. Failures ran at about twice their usual rate
  that year, and extra alarms paid. So the expected result is likely, not certain.
- **What the split costs.** The every-drive column scores both rules on every drive, which no live test can do: a
  drive can only be handled one way. Its intervals are several times narrower than the split's. The split is the
  price of a test whose arms really are treated differently.

## Scoring it

When Backblaze publishes a quarter, after the steps in [live-forecasts.md](live-forecasts.md) have built
`data/processed_live`:

```sh
PYTHONPATH=src python scripts/ab_test.py score --through 2026-12-31 \
    --drive-days data/processed_live/drive_days.parquet --drives data/processed_live/drives.parquet
```

It checks the checksums, scores each listed drive by its arm's rule, and writes
`reports/ab_test_score_2026-12-31.json` with the difference, its z, the look's boundary and the decision. It also
reports both rules on every drive, as the benchmark. Commit the result whatever it says.

**How to read the looks** (note added 1 January 2027; the frozen design is unchanged). The fourth look, after a full year,
answers the question that matters: which rule costs less over a year. An earlier stop says only which rule was ahead by
then, and a swap's saving can arrive months after its cost.

## Limitations

- **A shadow test.** A rule's swap is counted, not carried out. The comparison says which rule would have warned
  better and cost less on these drives. It cannot show that acting on a rule saved a drive, and it does not follow
  the replacement drive.
- **Drives that start clean.** The 4 % of drives already showing a signal on the freeze date are not in the test.
- **The cost ratio is assumed.** Ten planned swaps per unplanned failure is the study's usual figure. The result is
  also reported at 5 and 20.
- **The looks are assumed equally informative.** The boundaries are for four equal steps of information. The A/A
  tests check that this holds well enough here: 4.8 %, with a range of 4.0–5.6 % over the nine years.
- **Written late in the first quarter.** The design was frozen on the last day of the quarter its first look covers,
  before any of that quarter was published. Nothing in it could have used that data.

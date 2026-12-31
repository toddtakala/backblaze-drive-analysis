# Failure rates over time: trend, seasons and what is left

A time series of failure rates mixes three things: a slow drift, patterns that repeat with the calendar, and
everything else. This page separates them for the fleet and for each current drive model, with a small neural
network built in Keras (TensorFlow). It also reports two designs that did not work, because they are the more
useful half of the lesson.

Code: `src/bbrel/ratedecomp.py` (the model), `scripts/rate_decomposition.py` (the fits, figures 93 and 94),
`tests/test_ratedecomp.py`. Results: `reports/rate_decomposition.json` and `reports/tables/rate_decomposition_*.csv`.

![The fleet's failure rate, taken apart](../reports/figures/93_rate_decomposition.png)

## Short answer

- **The seasons are the solid result.** Failures are recorded 1.48 times as often on a Thursday as on a
  Sunday, and at 0.59 of the usual rate over the year-end shutdown. Both agree with what the study found by
  other methods, and both describe when people work, not when drives break.
- **The trend is slow and matches the classical method's.** The fleet's rate rose from 0.67 % in October 2017 to a
  peak of 2.04 % in May 2019, and stood at 1.37 % in September 2026. Its correlation with the trend from a
  classical decomposition (STL) is 0.95.
- **What is left finds the clusters.** Of the 23 weeks with the most failures left unexplained, 13 are weeks the study had
  already marked as clusters.
- **It does not forecast better than last year's rate.** Asked for the year after its data ended, the network's
  forecast was 8,808 failures against 4,669 actual. Last year's rate carried forward gave 4,924.
- **A neural network is not needed for one series.** A Poisson regression with the same seasons fits the fleet as
  well. The network earns its place with 23 drive models at once, sharing the seasons and learning a trend for each.

## The model

For each day, with E drive-years of exposure:

    failures ~ Poisson(E × trend × weekday × time of year × holiday)

- **Counts, not rates.** Most days a drive model has no failures. Dividing small counts by exposure gives a jumpy
  rate; a Poisson model of the count does not, and it weighs a day by how many drives were running.
- **Exposure is given, not learned.** The fleet grew from 25,568 drives to 366,077 over the period. With exposure fixed in the formula,
  growth cannot be mistaken for a trend.
- **Trend.** A weighted sum of fixed slow shapes: a level, a straight line, and sine and cosine waves. The network
  learns the weights from a small vector it also learns for each series.
- **Seasons.** One multiplier for each day of the week, 6 sine and cosine terms for the time of year, and one
  multiplier for December 19 to January 4, the year-end shutdown. They are shared by every series, and centred so that
  the weekday and time-of-year multipliers average to 1.

It is trained on 3,286 days and 22,850 failures, from October 2017, when the fleet was large enough.

## How far the trend may bend

A trend that can bend quickly will follow anything. The number of waves was chosen by leaving out blocks of
8 weeks, fitting on the rest, and scoring how well each choice filled the blocks in (lower is better):

| Waves in the trend | Shortest wave | Deviance on the weeks left out |
|---|---|---|
| 1 | 12 years | 7,342 |
| 2 | 6 years | 6,976 |
| 4 | 3 years | 6,697 |

4 waves were chosen, the most offered. I did not offer more: a wave shorter than 3 years is no longer what anyone
means by a trend.

## What it found

**Trend.** 0.67 % a year in October 2017, 2.04 % at its peak in May 2019, 1.37 % in September 2026. This is the
rate of the whole fleet at an average time of week and year. It mixes the fleet's aging with which models were bought
when; the study's life models separate those.

**Day of the week.**

| Day | Failures recorded, against the trend |
|---|---|
| Monday | 0.96 |
| Tuesday | 1.11 |
| Wednesday | 1.07 |
| Thursday | 1.12 |
| Friday | 1.11 |
| Saturday | 0.95 |
| Sunday | 0.76 |

**Time of year.** Lowest in early February (0.86×) and highest in late April (1.16×). The year-end
shutdown is a further 0.59× for its 17 days. The study's own test of that window, year by year, gave 0.55×.

**What is left.** In the 23 cluster weeks, failures ran at a median of 1.78 times what the trend and seasons
expected. In all other weeks the median is 0.96. The largest leftover is the week ending 2017-12-10
(3.6×), when the fleet was still small.

## Against the classical methods

| | Deviance on the fleet's 3,286 days (lower is better) |
|---|---|
| No trend and no seasons | 8,894 |
| Poisson regression: the same seasons, a straight-line trend that may turn each October | 7,313 |
| The network | 7,404 |

The two fit about equally. For a single series, the network is a Poisson regression fitted by gradient descent, and
the regression is quicker and gives intervals. The network's trend also agrees with STL, the standard classical
decomposition, at a correlation of 0.95.

## A trend for each drive model

![Trends by drive model](../reports/figures/94_rate_trends_by_model.png)

One network was fitted to the 23 current drive models with at least 100 failures. Each has its own trend. The seasons
are shared, and come out the same as for the fleet alone: 1.49 between the busiest and quietest day, and
0.59× over the shutdown. From its first day in the data to September 2026, the trend rose by more than a quarter for
13 models, fell by more than a fifth for 6, and stayed within those bounds for 4.

## Two designs that did not work

**A free-form trend.** My first design let a small network of two hidden layers draw the trend freely. It fits the
data better (deviance 6,121) and that is the problem: its trend swings between 0.5 % and 4.2 %, because
it bends to follow each cluster. With the clusters inside the trend, nothing is left over to find them: only
4 of its 23 largest leftover weeks are cluster weeks, against 13 for the design above. A decomposition is only useful if
each part means something, so the trend was rebuilt from fixed slow shapes.

**Forecasting by continuing the trend.** A forecast needs a rule for the trend after the last fitted day. I picked
the rule on one year and judged it on the next:

| Rule for the trend | Weekly error, year to Sep 2025 (used to pick) | Fleet forecast, year to Sep 2026 | Weekly error | Error across drive models |
|---|---|---|---|---|
| Last value | 0.25 | 4,966 | 0.29 | 0.46 |
| Last year's average | 0.23 | 5,008 | 0.29 | 0.26 |
| **continued** (picked) | 0.19 | 8,808 | 0.96 | 11.38 |
| Poisson regression | | 4,154 | 0.27 | |
| Last year's rate carried forward | | 4,924 | 0.31 | 0.22 |
| Actual | | 4,669 | | |

The rule that won on the first year lost badly on the second. Continuing fitted waves past the data worked once by
luck. Holding the trend where it ended would have matched last year's rate, and nothing here beat it across drive
models. This is the third forecast in the study to lose to last year's rate. The model is for describing the
history, not for predicting next year.

## Limitations

- **The trend is calendar time, not age.** A rising trend for a drive model is mostly that model getting older.
- **Trends flare at the ends.** Where a model has few drives left, or has just arrived, its curve is drawn from little
  data and can swing, as ST12000NM0007's does at the end of 2026.
- **The seasons are assumed the same every year and for every model.** The study found the shutdown dip varies between
  years.
- **One year judged the forecasts,** and I had looked at that year with two earlier designs before settling this one.
  The forecast rule was still picked on the year before, as the table shows.
- **A "failure" here is a recorded removal.** The weekday and shutdown patterns are the maintenance calendar.

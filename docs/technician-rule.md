# Does the failure model predict drives, or technicians?

A Backblaze "failure" is the day a drive was removed, and drives pulled on a SMART warning count as failures. A
model that predicts failure within 7 days from SMART readings could therefore score well by learning when
technicians act, not when drives break. This study measures how much of the 7-day model rests on that.

Method: the prediction service's model (logistic regression, `bbrel.service_model`) fitted with the full
history's yearly recipe, on each of the 7 test years from 2019–20 to 2025–26. Code `src/bbrel/leakage.py` and
`scripts/leakage_study.py`; tables `reports/tables/leakage_*.csv`; summary `reports/leakage.json`. Ranges below
are across the 7 years unless stated.

![Does the model predict drives, or technicians?](../reports/figures/44_technician_rule.png)

## Short answer

The model predicts real deterioration, and technicians decide when it is recorded.

- A drive the model flags that is *not* removed within the week still fails at 60–102 times the rate of unflagged
  drives in the following 3 weeks, and 33–62 times in the 2 months after that.
- Drives whose first warning came during the holiday shutdown, when nobody pulls drives, go on to fail at the same
  rate as drives warned in the weeks around it: 32 % against 33 % within a year for pending sectors. They fail a
  few days later, not less.
- What the technicians do affect is the label's *timing*. That inflates the headline numbers a little and makes
  the probabilities depend on staffing, but it does not create the skill.

## The evidence

### 1. The failure day is 15 % of the positives and a quarter of the PR-AUC

The 7-day label counts the failure day itself, whose SMART reading is the one a technician sees when deciding to
pull the drive. Those rows are 15 % of positives (median), and leaving them out lowers PR-AUC to 74–79 % of the
headline in every year (median 0.043 against 0.057).

But the model does not depend on them. Refitted with failure-day positives removed from training, it scores
92–102 % as well on the remaining rows (median 0.040). And recall falls gently with lead time, not off a cliff
after the failure day:

| Days before failure | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Recall at the alarm threshold (median of 7 years) | 53 % | 48 % | 47 % | 45 % | 44 % | 43 % | 42 % |

### 2. It is a fresh-warning detector

Each drive-day falls into one of three states: a **fresh** warning (SMART 5, 187, 197 or 198 grew in the last
7 days), an **older** warning (one of them above zero, not growing), or **silent** (all zero).

| State | Share of healthy drive-days | Share of failures within 7 days | Recall | Share of the model's alarms | ROC-AUC within the state |
|---|---|---|---|---|---|
| Fresh warning | 0.3–0.8 % | 44–53 % | 75–86 % | 34–50 % | 0.69–0.74 |
| Older warning | 3.1–6.0 % | 14–26 % | 21–40 % | 45–59 % | 0.58–0.80 |
| Silent | 93–97 % | 24–41 % | 0.2–2 % | 1–7 % | 0.49–0.64 |

Half the failures come from the half-percent of drive-days with a fresh warning, and the model catches most of
them. A quarter to two fifths of failures give no SMART warning at all, and the model can't see them: within
silent drive-days its ranking is close to chance. Without the 7-day change features, PR-AUC falls to about half
(42–63 %), so growth in the error counts is the model's main signal.

This is where a technicians' rule could hide: a fresh warning is also what a technician would act on. Sections 3
and 4 separate the two.

### 3. Holidays: the label depends on people, the ranking doesn't

Between Dec 19 and Jan 4, recorded failures fall (the special-cause analysis found 0.17× the normal rate in
2025–26, with no catch-up in January). Drives don't take holidays; technicians do. So in that window:

| Holiday ÷ normal weeks | Median | Range | Years below 1 |
|---|---|---|---|
| Base rate of failure within 7 days | 0.71 | 0.29–0.99 | 7 of 7 |
| Precision of the model's alarms | 0.70 | 0.32–1.37 | 6 of 7 |
| Lift (precision ÷ base rate) | 1.11 | 0.90–1.38 | 2 of 7 |

The model flags the same drives at the same rate and ranks them just as well, but fewer of its alarms turn into a
recorded failure within the week because nobody is there to record it. The probabilities it gives are calibrated
to staffed weeks: in 2025–26 an alarm on a holiday day was a third as likely to be followed by a recorded failure
within 7 days as one in October.

### 4. Warned drives that nobody acted on still fail

If removals on a warning were the technicians' rule rather than the drive's condition, drives warned while nobody
acts would fail less, in the end. They don't. First warnings seen during the shutdown, against first warnings in
the weeks around it (Nov 20 – Feb 3), all years pooled:

| Share failed after the first warning (95 % interval) | 7 days | 30 days | 90 days | 1 year |
|---|---|---|---|---|
| Pending or uncorrectable, during the shutdown (916 drives) | 3.1 % (2.1–4.4) | 8.8 % (7.1–10.8) | 16.8 % (14.6–19.4) | 32.0 % (29.0–35.2) |
| Pending or uncorrectable, around it (3,425) | 3.8 % (3.2–4.5) | 9.5 % (8.6–10.5) | 16.6 % (15.4–17.9) | 33.2 % (31.7–34.9) |
| Reallocation growth only, during the shutdown (1,160) | 1.3 % (0.8–2.1) | 4.3 % (3.2–5.6) | 7.7 % (6.3–9.4) | 17.8 % (15.6–20.2) |
| Reallocation growth only, around it (4,197) | 1.6 % (1.3–2.1) | 4.2 % (3.7–4.9) | 8.3 % (7.5–9.1) | 19.8 % (18.6–21.1) |

The holiday curves sit a little lower in the first two weeks and overlap from a month on. Only 2–4 % of warned
drives fail within a week, so there is no "pull on the first warning" rule to learn either.

This shows that the warnings mark real damage. It doesn't show how many recorded failures were pulls: technicians come back
in January, and some of the failures in the later columns may be their removals. The data can't separate the two.

And drives the model flags that are not removed within the week, the ones a technician did not pull, keep failing:

| Failure share in the days after a drive-day | Flagged | Not flagged | Ratio (range over years) |
|---|---|---|---|
| Days 7–30 | 4.9 % | 0.056 % | 89× (60–102) |
| Days 31–90 | 9.2 % | 0.15 % | 51× (33–62) |

## What it means

- **For the published numbers:** the 7-day PR-AUC includes failure-day rows, which a deployed system can't act
  on. Report the strictly-future figure beside it (0.043 median against 0.057), and the share of failing drives
  flagged at least a day ahead, which the study already does.
- **For the service:** the probability is "recorded removal within 7 days, in a staffed week". The model card
  should say so, and over the holidays the alarm's precision is lower though its ranking is not. An alarm that
  isn't acted on doesn't expire: risk stays 50–90× baseline for months.
- **For the limits of SMART:** a quarter to two fifths of failures come with no warning, and no model on these
  inputs predicts them. That share, not the model, caps what condition monitoring can catch.
- **What the data can't settle:** Backblaze doesn't record why a drive was removed. The holiday comparison is the
  closest thing to an experiment, and it rests on about 2,100 drives first warned during a shutdown, over
  all the winters in the history. Removal reasons in
  the data (the FRACAS specification in the README asks for them) would answer it directly.

## Rerun

```sh
conda activate bbrel
PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/leakage_study.py   # about 3 minutes
```

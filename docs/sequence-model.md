# Does reading a drive's history beat the one-day model?

The 7-day failure model (`bbrel.service_model`, logistic regression) sees one day: that day's SMART values and their
7-day change. This study gives neural networks the last 30 or 90 days of each drive's daily
readings and asks whether they predict failure better, on the same rows and with the same split discipline.

Code: `src/bbrel/sequences.py` (windows), `src/bbrel/seqmodel.py` (networks and training),
`scripts/sequence_study.py` (study and figure 45). Results: `reports/sequence_2025.json`,
`reports/tables/sequence_2025_*.csv`; the earlier test years in `reports/sequence_{2022,2023,2024}.json`, and
the longer-training check in `reports/sequence_2025_e16.json`; the comparison at matched alarm rates
(`scripts/sequence_matched.py`, figure 58) in `reports/sequence_matched.json` and
`reports/tables/sequence_matched_*.csv`. Environment: `environment-dl.yml` (PyTorch, CPU).

![Sequence models against the one-day model](../reports/figures/45_sequence_model.png)

## Short answer

Over four test years, the networks don't reliably rank drive-days better than the one-day model, and where they
do, the gain is mostly the failure day itself. What holds every year is that at the alarm threshold they catch more
failing drives in time: the 30-day networks catch 64–68% against 50–55%.

The 2025–26 test year, with all four networks:

- On all test rows, every network beats the logistic model: PR-AUC 0.047–0.049 against 0.039, with every paired
  interval above zero (+0.2 to +1.8 points).
- Without the failure-day rows, the readings a technician acts on (see `docs/technician-rule.md`), the gain is gone:
  0.030–0.031 against 0.029, with paired intervals from −0.5 to +0.7 points.
- At each model's alarm threshold, set the same way and flagging about the same share of drive-days (0.68–0.76%
  against 0.65%), the networks catch 63–65% of the failing drives before their failure day against 52%. The 30-day
  GRU catches 671 drives the logistic model misses; the logistic model catches 108 that it misses (McNemar
  p ≈ 10⁻¹⁰⁰). Leaving out failure-day rows, alarm recall is 57% against 45% and precision 1.46% against 1.23%.
- 90 days of history add nothing over 30. The GRU and the transformer score the same.
- On drive models the training window never saw, the networks do worse (PR-AUC 0.07–0.14 against 0.16), but on only
  220 positive rows.

Across the four test years (2022–23 to 2025–26, [below](#four-test-years)):

- The GRU beats the logistic model on PR-AUC only in 2025–26. The transformer does in 2024–25 and 2025–26, and
  ties in the two earlier years. Without failure-day rows, only the 2024–25 transformer is ahead.
- The drive-level gain is in every year: 11–15 points more failing drives caught before their failure day, at about
  the same flag rate, with alarm precision as good or better. At exactly matched flag rates it holds too: 9–14
  points at 0.65% of drive-days flagged, every interval above 7 points, and 4–14 points anywhere from 0.1% to 3%
  ([below](#at-matched-flag-rates)).
- Twice as many epochs (16) leave the 2025–26 result where it was: the GRU rises from 0.049 to 0.053, the
  transformer stays at 0.049, and without failure-day rows both still tie.

So the history buys alarm coverage, not better ranking at the very top. Whether that is worth a network in
production is a cost question: the logistic model scores a drive in under a millisecond from one day's reading,
and the networks need the drive's last 30 days.

## Method

**Samples.** The rows of `features_all.parquet`, the same rows the yearly prediction study uses: every drive-day
with a failure in the next 7 days, plus 1% of the others at weight 100. Capacity 4 TB and up. Training rows are
dated 2022-10-01 to 2025-09-23 (three years, ending 8 days before the test year so their labels are known); test
rows 2025-10-01 to 2026-09-24. 4.1 million windows: 2.85 million training, 1.26 million test, with 26,311 positive
test rows from 4,166 failing drives.

**Windows.** For each row, the drive's last 90 days of readings ending on the row's date, 21 channels a day: the
10 SMART attributes of the logistic model (signed log1p), a missing flag for each, and a flag for whether the drive
reported that day. Days without a report are zeros with the reported flag off. Readings are bucketed by a hash of
the serial number so the build fits in memory (`sequences.bucket_days`, then `sequences.build`); every window has
its own day's reading, and windows average 87.6 reported days out of 90. Static inputs: manufacturer, one-hot as in
the logistic model, and log capacity.

**Networks.** A 2-layer GRU (64 units) reading the window day by day, and a 2-layer transformer (width 64, 4 heads)
reading 3-day patches with a learned position embedding and the unreported patches masked. Both take their last
step's state (and, for the transformer, the mean over reported patches) with the static inputs into a small
head. 56,000 parameters for the GRU, 80,000 for the transformer.

**Training.** AdamW, learning rate 1e-3 with cosine decay, batch 1,024, 8 epochs, unweighted cross-entropy. Each
epoch uses every positive and a fresh quarter of the negatives; the probability is shifted back to fleet prevalence
by the case-control offset (log of 1 / 0.0025). The epoch is chosen by weighted PR-AUC on the last 28 days of the
training window, with the network fitted on rows ending 8 days before them, as the yearly study chooses gradient
boosting's iterations. The alarm threshold is the logistic model's rule: the 99.5th weighted percentile of healthy
drive-days' scores in the last 28 days of training. 15–41 minutes per network on 24 CPU threads.

**Comparison.** The logistic model is refitted on the same training rows with the service recipe and reproduces the
published PR-AUC of 0.0392 exactly. PR-AUC uses the inverse-sampling weights. Intervals are a paired bootstrap that
resamples drives (200 draws). A failing drive is caught if any of its rows before the failure day is above the
threshold.

## Results

| Model | PR-AUC | without failure day | ROC-AUC | alarm recall* | alarm precision* | flagged | drives caught |
|---|---|---|---|---|---|---|---|
| Logistic (one day) | 0.039 | 0.029 | 0.85 | 45% | 1.23% | 0.65% | 52% |
| GRU, 30 days | 0.049 | 0.030 | 0.91 | 57% | 1.46% | 0.69% | 65% |
| GRU, 90 days | 0.048 | 0.031 | 0.91 | 57% | 1.47% | 0.68% | 65% |
| Transformer, 30 days | 0.049 | 0.031 | 0.92 | 55% | 1.28% | 0.76% | 64% |
| Transformer, 90 days | 0.047 | 0.030 | 0.92 | 53% | 1.39% | 0.68% | 63% |
| SMART rule | 0.001 | 0.001 | 0.83 | 73% | 0.15% | 8.4% | 76% |

\* Failure-day rows left out. "Flagged" is the weighted share of test drive-days above the threshold.

Why the whole-curve gain disappears but the alarm gain stays: PR-AUC is dominated by the top of the ranking, and
there the one-day model already finds the drives with a fresh warning, the half-percent of drive-days that produce
half of all failures. What the networks add at the top is the failure-day reading, the one that triggers the pull.
Around the alarm threshold they do better on the rows before the failure day too. A likely reading, not tested here,
is that the history tells a drive with a sustained problem from one with a one-off blip.

## Four test years

Each earlier year repeats the 2025–26 design with the 30-day networks: three years of training rows ending 8 days
before a test year that runs October to September, 8 epochs, the same threshold rule, and the logistic model refitted
on the same rows. The windows come from one day-bucket build covering 2019-07-01 to 2026-09-24.

PR-AUC on all test rows, and the paired difference from the logistic model (95% interval, points):

| Test year | Failing drives | Logistic | GRU | Transformer | GRU − logistic | Transformer − logistic |
|---|---|---|---|---|---|---|
| 2022–23 | 3,151 | 0.101 | 0.086 | 0.112 | −3.2 to +0.2 | −0.8 to +3.1 |
| 2023–24 | 4,232 | 0.075 | 0.072 | 0.079 | −1.3 to +0.9 | −0.7 to +1.7 |
| 2024–25 | 4,245 | 0.058 | 0.056 | 0.083 | −1.3 to +0.8 | **+1.3 to +3.7** |
| 2025–26 | 4,166 | 0.039 | 0.049 | 0.049 | **+0.4 to +1.7** | **+0.4 to +1.8** |

Without the failure-day rows:

| Test year | Logistic | GRU | Transformer | GRU − logistic | Transformer − logistic |
|---|---|---|---|---|---|
| 2022–23 | 0.079 | 0.065 | 0.085 | −3.0 to +0.1 | −1.4 to +2.5 |
| 2023–24 | 0.059 | 0.057 | 0.060 | −1.5 to +0.8 | −1.3 to +1.3 |
| 2024–25 | 0.044 | 0.041 | 0.057 | −1.1 to +0.4 | **+0.5 to +2.2** |
| 2025–26 | 0.029 | 0.030 | 0.031 | −0.4 to +0.6 | −0.5 to +0.6 |

At each model's alarm threshold, failing drives caught before their failure day, and alarm recall and precision
without failure-day rows:

| Test year | Caught: logistic / GRU / transformer | Recall | Precision |
|---|---|---|---|
| 2022–23 | 53% / 64% / 66% | 47% / 57% / 59% | 1.98% / 2.10% / 2.04% |
| 2023–24 | 50% / 65% / 65% | 44% / 58% / 57% | 1.96% / 2.22% / 2.29% |
| 2024–25 | 55% / 68% / 66% | 47% / 59% / 56% | 1.37% / 1.75% / 1.87% |
| 2025–26 | 52% / 65% / 64% | 45% / 57% / 55% | 1.23% / 1.46% / 1.28% |

In every year each network catches 2.7–6.2 times as many drives the logistic model misses as the reverse (the GRU in
2023–24: 767 against 123; McNemar p below 10⁻⁴⁵ in all eight comparisons).

Every model scores lower in each later year, at all rows and without the failure day. The test years have more drive
models that training never saw (14 positive rows in 2022–23, 554 in 2024–25). The ranking question is harder each year for the one-day model and the networks alike; the
order between them is what varies.

## Longer training

In 2025–26 every network chose its last epoch, so the study looked undertrained. Rerunning the 30-day networks for
16 epochs (`--epochs 16 --tag e16`), the GRU's validation PR-AUC peaks at epoch 10 and the transformer's at 12:

| 2025–26, 30 days | PR-AUC | without failure day | caught | GRU/transformer − logistic, all rows | without failure day |
|---|---|---|---|---|---|
| GRU, 8 epochs | 0.049 | 0.030 | 65% | +0.4 to +1.7 | −0.4 to +0.6 |
| GRU, 16 epochs | 0.053 | 0.033 | 65% | +0.8 to +2.2 | −0.1 to +1.0 |
| Transformer, 8 epochs | 0.049 | 0.031 | 64% | +0.4 to +1.8 | −0.5 to +0.6 |
| Transformer, 16 epochs | 0.049 | 0.031 | 66% | +0.3 to +1.7 | −0.3 to +0.7 |

The extra epochs nudge the GRU up without changing the finding. In the earlier years the GRU peaked early (epochs 3
and 4 in 2022–23 and 2023–24), so 8 epochs was not the limit there either.

## At matched flag rates

![Failing drives caught against the share of drive-days flagged](../reports/figures/58_sequence_matched.png)

The study's thresholds come from each model's training data, so on the test year the models flag slightly different
shares of drive-days. To take that out, `scripts/sequence_matched.py` sets every model's threshold on the test year
itself so that each flags the same weighted share of drive-days, and counts the failing drives each catches before
the failure day. It reads the saved test scores; nothing is retrained. Choosing the threshold on the test year is not
an operating rule, but every model gets the same advantage. Intervals resample failing drives with the thresholds
fixed (2,000 draws), so they leave out the uncertainty in the threshold itself.

At 0.65% of drive-days flagged, about where the study's rule lands:

| Test year | Caught: logistic / GRU / transformer | GRU − logistic (95%) | Transformer − logistic (95%) | Precision* |
|---|---|---|---|---|
| 2022–23 | 54.7% / 63.9% / 65.5% | +9.2 (7.9 to 10.5) | +10.7 (9.3 to 12.2) | 1.85% / 2.16% / 2.18% |
| 2023–24 | 51.1% / 64.4% / 64.7% | +13.3 (12.0 to 14.6) | +13.6 (12.2 to 14.9) | 1.84% / 2.30% / 2.29% |
| 2024–25 | 53.6% / 66.4% / 65.8% | +12.8 (11.5 to 14.1) | +12.2 (10.8 to 13.6) | 1.52% / 1.91% / 1.85% |
| 2025–26 | 51.9% / 64.6% / 62.8% | +12.7 (11.4 to 14.0) | +10.9 (9.3 to 12.4) | 1.23% / 1.53% / 1.44% |

\* Alarm precision without failure-day rows, logistic / GRU / transformer.

Across the whole range from 0.1% to 3% of drive-days, the networks catch 4–14 points more failing drives in every
year. The gap is widest between about 0.3% and 1% and narrows at both ends, likely because the tightest alarms
catch only drives with an obvious warning, which every model sees, and the loosest catch most failing drives
whatever the model. Training for 16 epochs changes the 2025–26 gaps at 0.65% by less than a point. So the drive-level gain was not an artefact of the networks
flagging more: at the same alarm budget they catch more failing drives, and their alarms are more often right.

## Caveats

- Four test years, against seven in the yearly study. Earlier test years would need windows from before 2019,
  which the day-bucket build doesn't cover; they were not run.
- The 90-day windows were compared only in 2025–26, where they added nothing.
- The networks are fitted without the last 5 weeks of training rows (held out to choose the epoch); the logistic
  model uses them all. That favours the logistic model.
- The thresholds come from training data, so the flag rates on the test year differ a little: 0.59–0.76% across
  models and years, with a network flagging up to 1.2 times as many drive-days as the logistic model (the 2022–23
  transformer). The matched comparison above takes this out and finds the same gain.
- Flag rates count drive-days, from a 1% sample of the healthy ones. The cost of an alarm is closer to the number of
  healthy drives pulled, which these samples can't count.
- The label is still a removal date. The failure-day result says the networks, like the logistic model, partly
  learn the reading that prompts a technician.

## Reproduce

```
conda activate bbrel                       # build the windows (DuckDB, about 3 minutes)
PYTHONPATH=src python -c "from pathlib import Path; from bbrel import sequences as sq; \
  sq.bucket_days(Path('data/processed/drive_days.parquet'), Path('data/sequences/days'), '2022-07-04', '2026-09-24'); \
  sq.build(Path('data/processed/features_all.parquet'), Path('data/sequences/days'), Path('data/sequences/y2025'), \
           [('2022-10-01', '2025-09-23'), ('2025-10-01', '2026-09-24')])"
conda activate bbrel-dl                    # train and compare (about 2 hours on 24 threads)
PYTHONPATH=src python scripts/sequence_study.py --data data/sequences/y2025 --year 2025
PYTHONPATH=src python scripts/sequence_study.py --data data/sequences/y2025 --year 2025 --rescore   # evaluation only
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/sequence_study.py --year 2025 --figure
```

The earlier years, for Y in 2022, 2023, 2024 (about 30 minutes each to train), and the longer-training check:

```
conda activate bbrel
PYTHONPATH=src python -c "from pathlib import Path; from bbrel import sequences as sq; \
  sq.bucket_days(Path('data/processed/drive_days.parquet'), Path('data/sequences/days_2019'), '2019-07-01', '2026-09-24')"
PYTHONPATH=src python -c "from pathlib import Path; from bbrel import sequences as sq; Y = 2024; \
  sq.build(Path('data/processed/features_all.parquet'), Path('data/sequences/days_2019'), Path(f'data/sequences/y{Y}'), \
           [(f'{Y-3}-10-01', f'{Y}-09-23'), (f'{Y}-10-01', f'{Y+1}-09-24')])"
conda activate bbrel-dl
PYTHONPATH=src python scripts/sequence_study.py --data data/sequences/y2024 --year 2024 --lengths 30 --no-figure
PYTHONPATH=src python scripts/sequence_study.py --data data/sequences/y2025 --year 2025 --lengths 30 --epochs 16 --tag e16
```

The matched comparison and figure 58, from the saved test scores (a few minutes):

```
conda activate bbrel
PYTHONPATH=src python scripts/sequence_matched.py
PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/sequence_matched.py --figure
```

`--no-figure` keeps figure 45 on 2025–26; a `--tag` run writes `sequence_<year>_<tag>` files and leaves the
published year in place.

The windows (17 GB) and trained weights stay in `data/sequences/`, which is not committed.

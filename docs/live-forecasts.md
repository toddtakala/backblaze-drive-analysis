# Live forecasts

Forecasts published before Backblaze publishes the data, then scored, with every
result kept on [predictions/SCOREBOARD.md](../predictions/SCOREBOARD.md), misses included.

## What is frozen

| File | What it predicts | Written |
|---|---|---|
| `predictions/frozen_2026-09-30_full_history.json` | Failures among the drives in service on 2026-09-30, cumulative to each quarter-end from Q4 2026 to Q3 2027, by drive model and for the fleet, with 90 % intervals (calibrated ones at 6 and 12 months). Also the early-warning watch list, SMART alarm catch rates, pending-sector prevalence and spares stock | 2026-12-21 |
| `predictions/frozen_2026-09-30_baselines.json` | The same counts by three naive methods: last quarter's rate, last year's rate, the datasheet AFR. Also the backtest record below | 2026-12-21 |
| `predictions/frozen_2026-09-30.json` | The one-year study's forecasts, frozen 2026-12-17 | 2026-12-17 |

Each has a `.sha256` beside it, and the scoring scripts refuse a file that doesn't match. Backblaze had not
published Q4 2026 when they were written: the archive's address returned 404 on 2026-12-21.

## What the backtest said before going live

`reports/tables/forecast_baselines_backtest.csv`: the baselines at every rolling-backtest origin (each April 1 and
October 1 from 2018), scored beside the life-model forecast on the same drives.

| Horizon | Forecast had the lower model-level error than last quarter's rate | than last year's rate | than the datasheet |
|---|---|---|---|
| 6 months | 5 of 17 origins | 4 of 17 | 17 of 17 |
| 12 months | 5 of 16 | 1 of 16 | 16 of 16 |

The datasheet is the weak baseline: drives fail at about 3 times their datasheet AFR. Recent rates are the
strong ones. On point accuracy, drive model by drive model, the life-model forecast usually loses to them: its
median weighted absolute percentage error is 0.36 at 6 months against their 0.30–0.31, and 0.38 at
12 months against 0.34–0.36. What it adds is honest intervals:
70–78 % of models land inside the forecast's own interval, against 38–62 % inside a naive Poisson interval on a
recent rate.

So the first live quarters test a stated expectation, not a hope. For Q4 2026 the forecast expects 1,385
failures and last quarter's rate 1,159. The rehearsal on Q3 2026 counted 1,147, below the forecast's interval
(1,154–1,623). The forecast may well run high, and the scoreboard will show it if it does.

## When a quarter is published

Backblaze publishes each quarter some weeks after it ends: Q4 2026 should arrive in early 2027. Check with:

```sh
curl -sI https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q4_2026.zip | head -1   # 404 until then
```

Then, in the conda env `bbrel`, with `PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 BBREL_BEFORE_CONTRACT=1`. These forecasts were frozen before
the data contract, so they are scored with the loader they were made with:

```sh
bash scripts/download_history.sh 2026                     # fetches the new archive, skips the ones it has
python -m bbrel.history                                   # loads only new or changed archives into data/history
python -m bbrel.history --combine data/processed_live/drive_days.parquet --models-from data_Q3_2026
python -m bbrel.prep --daily data/processed_live/drive_days.parquet --out data/processed_live --age-tolerance 0
python scripts/score_predictions.py --frozen predictions/frozen_2026-09-30_full_history.json \
    --data data/processed_live --through 2026-12-31
python scripts/score_predictions.py --frozen predictions/frozen_2026-09-30.json \
    --data data/processed_live --through 2026-12-31
python scripts/scoreboard.py
PYTHONPATH=src python scripts/ab_test.py score --through 2026-12-31 \
    --drive-days data/processed_live/drive_days.parquet --drives data/processed_live/drives.parquet     # the A/B test's look (docs/ab-test.md)
```

Read the `history` load's quality report before scoring: a new quarter can bring schema changes or bad days, as
2019-06-17 did. The scoring data goes to `data/processed_live`, never `data/processed`: the published
full-history study, and the baselines' freeze check, stay on data ending 2026-09-30. `--models-from
data_Q3_2026` keeps the same drive models; the forecast covers only drives in service on the freeze date, so a
model new in Q4 doesn't enter the score.

`--age-tolerance 0` keeps the age rule these forecasts were frozen under. The study has since changed it to count a new
drive whose first day has no reading, and the watch list is scored with ages, so the new rule would move its yardstick.

Commit the score files and the scoreboard as they come out, whatever they say.

## The next freeze, from data through 2026-12-31

Once Q4 2026 is loaded and scored as above, and before Q1 2027 is published (expected around May 2027), freeze a new
set. The forecast reads a full `run_all.py` on data through the freeze date, so that run goes to its own folders
(`bbrel.paths`: `BBREL_DATA` for the processed data, `BBREL_REPORTS` for tables, figures and `metrics.json`) and
the published study's reports stay as they are:

```sh
F=2026-12-31
# in the data engineering project, once its workflow has loaded Q4 2026: docker compose run --rm pipeline export
unset BBREL_BEFORE_CONTRACT; export BBREL_DATA=<its export folder>/$F      # checked against the data contract
BBREL_REPORTS=reports_$F python scripts/run_all.py      # about 25 minutes
BBREL_REPORTS=reports_$F python scripts/freeze_predictions.py --freeze $F
BBREL_REPORTS=reports_$F python scripts/freeze_baselines.py --freeze $F
```

`--freeze` sets the data's last day and the horizons, the four quarter-ends after it (Q1 to Q4 2027). The scripts
check that `metrics.json` and `drives.parquet` end on that day, and refuse to overwrite a frozen file. Commit the
two `predictions/frozen_2026-12-31_*.json` files and their `.sha256` the same day. The export
takes the models in service at the new freeze date, so a model new in Q4 enters this set; the 2026-09-30 set is
scored on its own models as before. `reports_$F/` is a working folder, not committed.

## Still to do

- An independent timestamp. Publishing this repository shows the hashes existed by then. An Internet Archive snapshot or
  OpenTimestamps would make the date checkable without trusting the repository.
- A scheduled check for new quarters, instead of the curl above by hand.

# Drive failure prediction service

The study's 7-day failure model, run as a service on your own machine. This folder holds its contract and its
decision record. Work stopped after M1: it runs locally and was never deployed. The plan's milestones:

| Milestone | Done when | State |
|---|---|---|
| M0. Contract and reproducible model | OpenAPI document written; model rebuilt from a clean checkout | Done, see below |
| M1. Scoring package and API | `/v1/score` passes contract tests locally, with abstention | Done, see below |
| M2. Deployed with CI/CD | Endpoint live; deploy and rollback both exercised | Not built |
| M3. Daily batch and monitoring | Fleet scored daily; dashboards and uptime check running | Not built |
| M4. Retraining gate and experiment | Gate in place; monthly, quarterly and never compared | Not built |
| M5. Write-up | Case study published | Not built |
| M6. Out-of-time test | Q4 2026 scored against the frozen predictions | When Backblaze publishes |

## M0. Contract and reproducible model

### The contract

[src/drivescore/openapi.yaml](../../src/drivescore/openapi.yaml), written before any service code. Seven routes: `POST /v1/score`,
`GET /v1/drives/{serial_number}`, `GET /v1/fleet/alarms`, `GET /v1/model`, `GET /v1/model/promotions`,
`GET /healthz`, `GET /metrics`. Choices worth knowing:

- Readings use Backblaze's own column names (`smart_5_raw` and so on), so a Drive Stats row can be sent as it is.
- A request sends the day to score and up to 7 days before it. The model's change features are the latest reading
  minus the earliest one in the 7 days before it, exactly as `predict.build_features_all` computes them. With one
  reading the change is zero, which is also what training saw on a drive's first day.
- Every score carries the SMART rule beside it and says whether the two agree, and every response names the
  model version.
- A drive whose model had no drives in the training window, or that is under 4 TB, is not scored. The response
  says which.
- Errors are RFC 9457 problem details.

### Which model: logistic regression, not gradient boosting

The plan was to serve gradient boosting, with logistic regression as its equal. On the full history they
are not equal. Under the contest's rules logistic regression has the higher PR-AUC in all 7 yearly test sets
(`reports/tables/prediction_by_year.csv`), so the service runs the logistic model.

**That result doesn't hold up** (found in January 2027). The training rows are all the failures and 1 % of the healthy
days, each of those counted 100 times. Those weights hold boosting back: its search for the number of trees settled on one
or two in three of the seven years. Trained without them and scored the same way, boosting leads in 5 of 7 years, and in
all 7 it catches more failing drives for the same number of flags: 61 % against 51 % in 2025–26
(`reports/tables/training_weights.csv`). The logistic model also says too much: in 2025–26 it expected 2.2 times the
failure days that came, and 5.3 times among its top 0.05 % of scores. So treat its probabilities as a ranking. Gradient
boosting trained without the weights is the first challenger at the M4 gate.

A logistic model is a list of numbers, so it is stored as JSON (`models/<version>/model.json`), not a pickle.
Scoring it needs numpy and nothing else, and two fits can be compared byte for byte.

### The model in service: `lr7d-2026-09-30`

Built by `scripts/train_service_model.py` with the full-history run's yearly recipe: every positive row and 1 % of
the rest, weighted back to fleet prevalence, over the 3 years before the day after the last data
(2023-10-01 to 2026-09-23: 3,367,590 rows, 83,458 positive, 13,250 failed drives).

The same recipe one year earlier, scored on 2025-10-01 to 2026-09-24:

| | Model alarm | SMART rule |
|---|---|---|
| PR-AUC | 0.039 (0.035 to 0.047, bootstrap by drive) | 0.0014 |
| Share of drive-days flagged | 0.65 % | 8.4 % |
| Failing drives flagged before their failure day | 52 % | 76 % |
| Precision at fleet prevalence | 1.5 % | 0.19 % |
| Alarms a day at today's fleet (366,077 drives) | about 2,400 | about 31,000 |

The alarm threshold is the top 0.5 % of healthy drive-days' scores over the last 4 weeks of the training window,
from training data only. On the holdout it flagged 0.65 %: the year after training scores a little higher.
That gap is the first thing M3's drift report should watch.

### Reproducibility checks

`train_service_model.py` stops, writing nothing, if any of these fail:

1. **Same number as the study.** The recipe's holdout PR-AUC equals the logistic PR-AUC that `run_all.py`
   published for 2025–26: 0.039208313226208755 both, difference 0.0.
2. **No training and serving skew in the scorer.** The JSON model scores the holdout as the study's
   scikit-learn pipeline does, to 2.2e-16.
3. **Byte for byte.** A second fit on the same data writes the same `model.json`, or the script exits 1. Run
   three times; identical each time.

The card pins the data: SHA-256 of the training rows, and the SHA-256 of each of the 46 Drive Stats archives
they came from, from `data/history/manifest.json`.

Getting check 2 exact took one fix. The scikit-learn pipeline receives a column-major array from pandas, and a
row-major copy of the same numbers moves the scaler's mean by 5e-11, which the solver turns into 9e-9 in the
coefficients. `service_model.linear_matrix` returns column-major for that reason.

Another fix the service needed and the study didn't: the study's `_linear_matrix` adds a missing-value flag only
for columns that have a gap in the frame it is given. A single request with no gaps would get fewer columns than
training had. The model file lists its columns, and the scorer always builds all of them. Both are tested in
`tests/test_service_model.py`, with the contract's link to the model's inputs.

**What "a clean checkout" covered.** The model was refit from `data/processed/features_all.parquet` and matched
the published study number exactly. The chain before that (download, load, combine, `run_all.py`) was not rerun
from an empty clone for M0; it is the full-history pipeline, whose own checks are in `scripts/check_against_study.py`.

**Go.** The model reproduces exactly, so M1 can start.

### Rebuild it

```sh
conda activate bbrel
export PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16
python scripts/train_service_model.py          # a few seconds once run_all.py has built features_all.parquet
```

## M1. Scoring package and API

### What it is

- `src/drivescore/scoring.py`: the scoring code the API and (from M3) the daily batch share. numpy only. It turns
  a drive's raw readings into the model's features, strips vendor prefixes from model names, derives the
  manufacturer as the pipeline's SQL does, scores, applies the SMART rule, and abstains out of scope. It loads a
  model only if `model.json` matches the SHA-256 in its card.
- `src/drivescore/api.py`: FastAPI. It serves the hand-written contract (`/openapi.json`, `/docs`), not a
  generated one. Errors are problem details; `X-Model-Version` is on every response.
  - Requests over 4 MB get 413; more than `DRIVESCORE_RATE` a minute from one client (default 120) get 429 with
    `Retry-After`. `/healthz` and `/metrics` are not limited.
  - `/metrics` counts requests by route and status, latency, drives scored or abstained, and model and rule
    agreement.
  - `/v1/drives/{serial}` and `/v1/fleet/alarms` answer 503 until M3's batch exists; the contract says so.
- `models/CURRENT` names the model in service. M4's gate will be the only thing that changes it.
- `service/environment.yml`: the service's own environment, `drivescore`. No pandas, no scikit-learn.

### Tests

`service/tests`, 228 tests:

- **Contract.** The app has exactly the contract's routes; every response checked has the status, media type and
  body schema the contract declares (jsonschema against `openapi.yaml`). Thirteen kinds of bad request each get
  422 with the field named, plus 413 and 429.
- **Abstention.** An unseen drive model and a drive under 4 TB each come back unscored with the reason; the SMART
  rule is still reported.
- **Training and serving skew.** `service/tests/fixtures/skew_cases.json` holds 200 real drive-days (70 positive,
  129 with missing SMART values, 126 reported with a vendor prefix): the raw readings for the day and the 7 days
  before it, and the features and probability the training side gave that row
  (`scripts/make_service_fixture.py`, from the full history). From the raw readings alone, the service rebuilds
  every feature exactly and every probability to within 1e-12, and the same alarms.
- **Integrity.** A model file edited after its card was written is refused at start-up.

### Latency

uvicorn, one worker, on localhost, after warm-up: one drive per request, 1,000 requests, p50 0.55 ms, p95 0.89 ms,
p99 1.16 ms. 1,000 drives in one request: 82 ms. The plan's target is p95 under 100 ms; M2's load test,
through the proxy and in a container, is the number that counts.

### Run it

```sh
conda env create -f service/environment.yml      # once
conda activate drivescore
PYTHONPATH=src python -m pytest -p no:cacheprovider --rootdir service service/tests
PYTHONPATH=src DRIVESCORE_MODELS=models uvicorn drivescore.api:app --port 8000    # docs at /docs
```

The skew fixture is rebuilt in the study's environment when the model in service changes:
`PYTHONPATH=src python scripts/make_service_fixture.py` (conda env `bbrel`).

## What a deployment would still need

- The container: `src/drivescore`, `models/` and `service/environment.yml`, nothing from the study. Rate limiting
  sits in the app; behind the proxy, uvicorn needs `--proxy-headers` and the proxy's address in
  `--forwarded-allow-ips`, or every client looks like the proxy.
- The models still reporting are all in the training window. A model new in Q4 2026 will be abstained on until a
  retrained model has seen it.
- `predict._matrix` passes manufacturer "Other" to `pd.Categorical`, which pandas warns will raise in a future
  version. The service's scorer doesn't use it; the study code will need a fix before a pandas upgrade.

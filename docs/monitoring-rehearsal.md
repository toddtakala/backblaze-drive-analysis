# Watching the 7-day failure model: a rehearsal on past quarters

What would have happened if the failure model had been checked, and replaced when needed, every quarter from Q4 2019 to Q3 2026? 28 quarters, the
logistic model, trained each time on the three years before. All rules were written down before any result was seen.

| Way of working | Mean PR-AUC, 27 quarters | Better than never retraining | Changes of model |
|---|---|---|---|
| Never retrain | 0.055 | | 0 |
| Retrain every quarter | 0.070 | 26 of 27 quarters | 27 |
| Release rule: replace only if at least 5 % better on a quarter neither has seen | 0.070 | 25 of 27 quarters | 8 |

**Retraining matters, and the release rule keeps all of the gain** with 8 changes instead of 27.

**The alerts, judged by how the model did next quarter against a freshly trained one:**

| Alert | Quarters it fired | Next quarter after it | Next quarter otherwise |
|---|---|---|---|
| A reading has shifted (population stability index above 0.25) | 26 of 28 | 0.99× | 1.04× |
| Flags too many or too few healthy drives | 7 of 28 | 0.94× | 1.01× |
| Accuracy down 25 % from release | 10 of 28 | 0.96× | 1.02× |

- **The shift alert is useless here:** it is nearly always on. Drives age, so power-on hours always shift.
- The other two fire less often, and the model did a little worse after them. The differences are small, and with 7 and 10 quarters they aren't proof.
- So the quarterly comparison with a fresh candidate should decide, not an alert.

The share of healthy drives flagged drifted between 0.3 % and 1.4 % for a threshold set at 0.5 %. The threshold has to be set again with each release.

Run: `PYTHONPATH=src python scripts/monitoring_rehearsal.py`. Results: `reports/monitoring.json`, `monitoring_quarters.csv`, `monitoring_readings.csv`.

## Doing it for real, each new quarter

[`compare_models.py`](../scripts/compare_models.py) scores the current model and a candidate on a quarter neither has seen, and applies the same
5 % rule. It refuses a quarter that either model was trained on. [`track_models.py`](../scripts/track_models.py) keeps the versions in MLflow: what
each was trained on, its scores, every decision, and which one is in service. A candidate can only take over through that comparison.

```bash
PYTHONPATH=src python scripts/train_service_model.py                                      # the candidate, once Q4 2026 is loaded
PYTHONPATH=src python scripts/compare_models.py models/lr7d-2026-09-30 models/lr7d-2026-12-31 --quarter 2026-10-01 --out decision.json    # refused
```

That second line stops, on purpose: a candidate trained through December has seen Q4. The candidate for a quarter is the model trained up to the day
before it, so the first real decision comes when Q1 2027 is out, between the September and December models.

Checked on two past quarters, with models trained again from their dates: Q1 2026 released the candidate (0.0358 against 0.0331) and Q3 2026 kept
the current model (0.0388 against 0.0402). Both match the rehearsal above. MLflow runs on one computer, with usage statistics turned off.

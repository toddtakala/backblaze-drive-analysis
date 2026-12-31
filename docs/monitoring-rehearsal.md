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

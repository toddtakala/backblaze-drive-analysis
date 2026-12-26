"""Out-of-sample scoring of frozen predictions.

`scripts/freeze_predictions.py` writes the predictions this analysis makes about data that did not exist when it was
run, each with the rule it will be scored by. `scripts/score_predictions.py` applies those rules once later data is
ingested. The helpers here are the scoring rules themselves, kept free of I/O so they can be tested.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from bbrel.cm_efficacy import wilson


def sha256_of(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def frozen_fleet_failures(drives: pd.DataFrame, t0: int, t1: int) -> pd.Series:
    """Failures in (t0, t1] per model among drives in service on day t0: the population an ex-ante forecast
    made on t0 covers. drives: first_day, last_day (day numbers), event, model."""
    in_service = (drives.first_day <= t0) & ((drives.last_day > t0) | ((drives.last_day == t0) & ~drives.event))
    f = drives[in_service & drives.event & (drives.last_day > t0) & (drives.last_day <= t1)]
    return f.groupby("model").size()


def score_forecast(fleet: dict, models: list[dict], actual: pd.Series) -> dict:
    """Actual against expected and the dispersion-calibrated 90 % prediction interval, for the fleet (the models
    forecast) and per model."""
    t = pd.DataFrame(models)
    t["actual"] = t.model.map(actual).fillna(0).astype(int)
    t["inside"] = t.actual.between(t.pi_disp_lo, t.pi_disp_hi)
    total = int(t.actual.sum())
    cal = {}
    if "calibrated" in fleet:   # the full-history set's backtest-calibrated interval
        c = fleet["calibrated"]
        cal = {"pi_calibrated": [c["pi_cal_lo"], c["pi_cal_hi"]],
               "inside_pi_calibrated": bool(c["pi_cal_lo"] <= total <= c["pi_cal_hi"])}
    return {**cal, "expected": fleet["expected"], "pi": [fleet["pi_disp_lo"], fleet["pi_disp_hi"]], "actual": total,
            "actual_over_expected": total / fleet["expected"],
            "inside_pi": bool(fleet["pi_disp_lo"] <= total <= fleet["pi_disp_hi"]),
            "models": int(len(t)), "model_coverage": float(t.inside.mean()),
            "failures_in_models_not_forecast": int(actual.sum() - total),
            "largest_misses": t.assign(miss=(t.actual - t.expected).abs()).nlargest(5, "miss")[
                ["model", "expected", "pi_disp_lo", "pi_disp_hi", "actual", "inside"]].to_dict("records")}


def score_stock(stock: dict, failures: pd.DataFrame, weeks: int) -> dict:
    """Share of pool-windows of `weeks` weeks whose failures exceeded the frozen stock. failures: weeks x pools."""
    pools = [p for p in failures.columns if p in stock]
    d = failures[pools].rolling(weeks).sum().dropna()
    if d.empty:
        return {"lead_weeks": weeks, "windows": 0}
    short = d.gt(pd.Series(stock)[pools], axis=1)
    return {"lead_weeks": weeks, "windows": int(len(d)), "pools": len(pools),
            "short_share": float(short.to_numpy().mean()), "windows_with_any_short": float(short.any(axis=1).mean()),
            "failures_in_pools_without_stock": float(failures.drop(columns=pools).to_numpy().sum())}


def score_share(frozen: float, k: int, n: int) -> dict:
    """A frozen share against k of n in the new data: the new estimate, its 95 % Wilson interval, and whether
    that interval contains the frozen value."""
    if n == 0:
        return {"frozen": frozen, "n": 0}
    lo, hi = wilson(k, n)
    return {"frozen": frozen, "n": int(n), "observed": k / n, "lo": float(lo), "hi": float(hi),
            "consistent": bool(lo <= frozen <= hi)}


def score_ratio(frozen: float, x, n) -> dict:
    """A frozen share against a clustered ratio sum(x) / sum(n) (one entry per drive), with a linearized interval."""
    x, n = np.asarray(x, float), np.asarray(n, float)
    if n.sum() == 0:
        return {"frozen": frozen, "n": 0}
    p = x.sum() / n.sum()
    k = len(x)
    se = np.sqrt(k / (k - 1) * ((x - p * n) ** 2).sum()) / n.sum()
    lo, hi = max(p - 1.96 * se, 0.0), p + 1.96 * se
    return {"frozen": frozen, "n": int(k), "observed": float(p), "lo": float(lo), "hi": float(hi),
            "consistent": bool(lo <= frozen <= hi)}

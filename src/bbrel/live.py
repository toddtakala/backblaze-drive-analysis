"""Live forecasts: the baselines a frozen failure forecast has to beat, and the scores that compare them.

A forecast frozen on day tc predicts failures in (tc, end] among the drives in service on tc (forecast.forecast
with conditional=False). Each baseline here predicts the same count for the same drives, with a constant rate:

  last_quarter  each model's failures per drive-year over the 91 days to tc
  last_year     the same over the 365 days to tc
  datasheet     the maker's stated AFR, or the one its MTBF implies (specs.datasheet_afr); only models with a datasheet

Expected count = drives in service on tc x years in the horizon x rate. Like the forecast, this freezes the fleet:
drives retired after tc can't fail in the data, so every method should come in a little high. A model with no
exposure in a baseline's window has no baseline rate and is left out of that baseline.

Scores compare methods on the models both cover: actual / expected for the fleet, and the weighted absolute
percentage error across models (WAPE = sum |actual - expected| / sum actual). Skill = 1 - WAPE / WAPE_baseline:
positive when the forecast beats the baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import specs
from .forecast import Y, as_of, day

WINDOWS = {"last_quarter": 91, "last_year": 365}
BASELINES = (*WINDOWS, "datasheet")
LEVEL = 0.90


def in_service(drives: pd.DataFrame, t0: int) -> pd.DataFrame:
    """Drives alive and reporting on day t0: forecast.forecast's ex-ante population."""
    hist = as_of(drives, t0)
    return hist[(hist.last_day == t0) & ~hist.event]


def window_rates(drives: pd.DataFrame, t0: int, days: int) -> pd.DataFrame:
    """Failures, drive-years and rate per drive-year, per model, over the `days` days ending on t0."""
    lo = t0 - days + 1
    d = drives[(drives.first_day <= t0) & (drives.last_day >= lo)]
    exposure = (np.minimum(d.last_day, t0) - np.maximum(d.first_day, lo) + 1) / Y
    fails = d.event & (d.last_day <= t0)
    g = pd.DataFrame({"model": d.model, "years": exposure, "failures": fails}).groupby("model").sum()
    g["rate"] = g.failures / g.years
    return g


def baselines(drives: pd.DataFrame, tc: str, end: str, models=None) -> pd.DataFrame:
    """Per model: drives in service on tc, and each baseline's expected failures in (tc, end] with a Poisson
    LEVEL interval. `models` limits the table to these models (the forecast's)."""
    t0, t1 = day(tc), day(end)
    fut = in_service(drives, t0)
    tab = fut.groupby("model").size().rename("drives").to_frame()
    if models is not None:
        tab = tab[tab.index.isin(list(models))]
    years = (t1 - t0) / Y
    a = (1 - LEVEL) / 2
    for name, days in WINDOWS.items():
        tab[f"{name}_rate"] = window_rates(drives, t0, days).rate.reindex(tab.index)
    tab["datasheet_rate"] = [-np.log1p(-specs.datasheet_afr(m) / 100) if specs.datasheet_afr(m) else np.nan
                             for m in tab.index]
    for name in BASELINES:
        mu = tab.drives * years * tab[f"{name}_rate"]
        tab[name] = mu
        tab[f"{name}_lo"] = np.where(mu.notna(), stats.poisson.ppf(a, mu.fillna(0)), np.nan)
        tab[f"{name}_hi"] = np.where(mu.notna(), stats.poisson.ppf(1 - a, mu.fillna(0)), np.nan)
    return tab.reset_index()


def wape(actual: pd.Series, expected: pd.Series) -> float:
    return float((actual - expected).abs().sum() / actual.sum()) if actual.sum() else np.nan


def compare(tab: pd.DataFrame, forecast_col: str = "expected") -> dict:
    """Forecast against each baseline, on the models both cover. `tab`: model, actual, the forecast's
    `forecast_col`, and baselines()'s columns."""
    out = {}
    for name in BASELINES:
        t = tab[tab[name].notna()]
        if t.empty:
            continue
        f_w, b_w = wape(t.actual, t[forecast_col]), wape(t.actual, t[name])
        out[name] = {"models": int(len(t)), "actual": int(t.actual.sum()),
                     "forecast_expected": float(t[forecast_col].sum()), "baseline_expected": float(t[name].sum()),
                     "forecast_ratio": float(t.actual.sum() / t[forecast_col].sum()),
                     "baseline_ratio": float(t.actual.sum() / t[name].sum()),
                     "forecast_wape": f_w, "baseline_wape": b_w,
                     "skill": float(1 - f_w / b_w) if b_w else np.nan,
                     "baseline_model_coverage": float(t.actual.between(t[f"{name}_lo"], t[f"{name}_hi"]).mean())}
    return out


def backtest(drives: pd.DataFrame, by_model: pd.DataFrame) -> pd.DataFrame:
    """Baselines at every rolling-backtest origin, scored beside the forecast. `by_model`: the rolling backtest's
    per-model table (forecast_rolling_by_model.csv: model, expected, actual, origin, horizon_months)."""
    rows = []
    for (origin, h), g in by_model.groupby(["origin", "horizon_months"]):
        tc = str((pd.Timestamp(origin) - pd.Timedelta(days=1)).date())
        end = str((pd.Timestamp(origin) + pd.DateOffset(months=int(h)) - pd.Timedelta(days=1)).date())
        b = baselines(drives, tc, end, models=g.model)
        t = g[["model", "expected", "actual"]].merge(b, on="model", how="left")
        for name, r in compare(t).items():
            rows.append({"origin": origin, "horizon_months": int(h), "baseline": name, **r})
    return pd.DataFrame(rows)

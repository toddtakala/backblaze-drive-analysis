"""Burn-in: would running new drives before they carry data pay for itself?

A burn-in of b days moves the failures a drive would have had in its first b days of service onto the bench. Per
drive it catches F(b), the probability of failing by age b, and costs b drive-days of capacity standing idle. With
the cost of a failure in service (over one on the bench) expressed in idle drive-days, R:

    net benefit(b) = R F(b) - b

so burn-in pays only if R exceeds b / F(b), the idle drive-days spent per failure caught. The best b for a given R
is where the daily hazard falls to 1 / R: burn in while the hazard is above that, and no longer.

The hazard comes from the field data, in age bands, with exposure counted only while a drive was observed (drives
enter the data at their age on that day). `cumulative_failure` integrates it as piecewise constant.

What the data cannot show: failures before a drive first reports (any test the operator already runs), so this is
the hazard that remains after whatever screening exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bbrel.afr import poisson_ci

Y = 365.25


def early_hazard(drives: pd.DataFrame, edges_d) -> pd.DataFrame:
    """Failures, drive-years and annualized rate (with exact Poisson interval) per age band, ages in days.
    drives: entry_age_d, exit_age_d, event (left-truncated at entry, a failure falls in the band of its exit age)."""
    e, x, ev = drives.entry_age_d.to_numpy(), drives.exit_age_d.to_numpy(), drives.event.to_numpy()
    rows = []
    for lo, hi in zip(edges_d[:-1], edges_d[1:]):
        dy = np.clip(np.minimum(x, hi) - np.maximum(e, lo), 0, None).sum() / Y
        f = int((ev & (x > lo) & (x <= hi)).sum())
        rows.append({"age_lo_d": lo, "age_hi_d": hi, "failures": f, "drive_years": dy})
    t = pd.DataFrame(rows)
    t["rate"] = t.failures / t.drive_years
    t["rate_lo"], t["rate_hi"] = poisson_ci(t.failures, t.drive_years)
    return t


def cumulative_hazard(table: pd.DataFrame, days, col: str = "rate") -> np.ndarray:
    """Integral of the piecewise-constant hazard (per year) from age 0 to each age in days."""
    days = np.atleast_1d(np.asarray(days, float))
    h = np.zeros_like(days)
    for r in table.itertuples():
        h += getattr(r, col) * np.clip(np.minimum(days, r.age_hi_d) - r.age_lo_d, 0, None) / Y
    return h


def cumulative_failure(table: pd.DataFrame, days, col: str = "rate") -> np.ndarray:
    """F(b): probability of failing by age b days."""
    return -np.expm1(-cumulative_hazard(table, days, col))


def idle_days_per_failure(table: pd.DataFrame, days, col: str = "rate") -> np.ndarray:
    """b / F(b): idle drive-days of burn-in per failure caught."""
    days = np.atleast_1d(np.asarray(days, float))
    return days / cumulative_failure(table, days, col)


def break_even(table: pd.DataFrame, max_days: int = 90, col: str = "rate") -> tuple[int, float]:
    """(burn-in length with the fewest idle drive-days per failure caught, that number of drive-days): burn-in
    of any length pays only if a failure in service costs more than this many idle drive-days."""
    d = np.arange(1, max_days + 1)
    v = idle_days_per_failure(table, d, col)
    i = int(np.argmin(v))
    return int(d[i]), float(v[i])


def best_burn_in(table: pd.DataFrame, cost_ratio_days: float, max_days: int = 90) -> tuple[int, float]:
    """(best whole number of days, net benefit per drive in idle drive-days) for a failure that costs
    cost_ratio_days idle drive-days; (0, 0.0) when no burn-in pays."""
    d = np.arange(1, max_days + 1)
    net = cost_ratio_days * cumulative_failure(table, d) - d
    i = int(np.argmax(net))
    return (int(d[i]), float(net[i])) if net[i] > 0 else (0, 0.0)

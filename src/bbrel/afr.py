"""Annualized failure rate (AFR), exact Poisson confidence bounds, MTBF demonstration,
and age-adjusted manufacturer/capacity comparisons.

AFR follows Backblaze's definition: failures / drive-years * 100, where drive-years =
drive-days / 365. Bounds use the exact (Garwood) chi-square interval for a Poisson
count -- the standard CRE treatment for time-terminated tests:

    lower = chi2(a/2, 2r) / 2,   upper = chi2(1 - a/2, 2r + 2) / 2

The one-sided MTBF lower bound (time-terminated) is T / [chi2(1-a, 2r+2)/2].
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

HOURS_PER_YEAR = 8766.0


def poisson_ci(failures, exposure, conf: float = 0.95):
    r = np.asarray(failures, dtype=float)
    a = 1 - conf
    lo = np.where(r > 0, stats.chi2.ppf(a / 2, 2 * r) / 2, 0.0) / exposure
    hi = stats.chi2.ppf(1 - a / 2, 2 * r + 2) / 2 / exposure
    return lo, hi


def afr_table(drives: pd.DataFrame, by: str | list[str], min_drive_days: int = 0) -> pd.DataFrame:
    g = drives.groupby(by, observed=True).agg(
        drives=("serial_number", "size"), drive_days=("drive_days", "sum"),
        failures=("event", "sum"), median_age_y=("exit_age_d", lambda s: s.median() / 365.25),
    ).reset_index()
    g = g[g.drive_days >= min_drive_days].copy()
    years = g.drive_days / 365.0
    g["afr_pct"] = 100 * g.failures / years
    lo, hi = poisson_ci(g.failures, years)
    g["afr_lo"], g["afr_hi"] = 100 * lo, 100 * hi
    # 90% one-sided demonstrated MTBF (hours) -- what a reliability demonstration test reports
    hours = g.drive_days * 24
    g["mtbf_h"] = np.where(g.failures > 0, hours / g.failures.clip(lower=1), np.inf)
    g["mtbf_lcb90_h"] = hours / (stats.chi2.ppf(0.90, 2 * g.failures + 2) / 2)
    g["afr_ucb90_pct"] = 100 * HOURS_PER_YEAR / g.mtbf_lcb90_h  # demonstrated AFR ceiling
    return g.sort_values("afr_pct").reset_index(drop=True)


def rate_ratio_test(f1, t1, f2, t2) -> float:
    """Exact conditional test that two Poisson rates are equal (binomial on f1 | f1+f2)."""
    n = f1 + f2
    p = t1 / (t1 + t2)
    return stats.binomtest(int(f1), int(n), p).pvalue


def exposure_by_age_band(drives: pd.DataFrame, edges_y: np.ndarray, by: list[str] | None = None) -> pd.DataFrame:
    """Split each drive's observed interval [entry, exit] across age bands so exposure is exact.
    Failures are assigned to the band containing exit age. Returns failures, drive-years per band."""
    by = by or []
    e = drives.entry_age_d.to_numpy() / 365.25
    x = drives.exit_age_d.to_numpy() / 365.25
    rows = []
    for k in range(len(edges_y) - 1):
        a, b = edges_y[k], edges_y[k + 1]
        exp_y = np.clip(np.minimum(x, b) - np.maximum(e, a), 0, None)
        fail = drives.event.to_numpy() & (x >= a) & (x < b)
        part = drives[by].copy() if by else pd.DataFrame(index=drives.index)
        part["band_lo"], part["band_hi"] = a, b
        part["drive_years"], part["failures"] = exp_y, fail.astype(int)
        rows.append(part.groupby(by + ["band_lo", "band_hi"], observed=True)[["drive_years", "failures"]].sum().reset_index())
    out = pd.concat(rows, ignore_index=True)
    out = out[out.drive_years > 0].copy()
    out["afr_pct"] = 100 * out.failures / out.drive_years
    lo, hi = poisson_ci(out.failures, out.drive_years)
    out["afr_lo"], out["afr_hi"] = 100 * lo, 100 * hi
    return out


def poisson_glm(drives: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Age-adjusted comparison: failures ~ manufacturer + capacity + age band + datacenter,
    offset log(drive-years). Returns incidence-rate ratios (IRR) with 95% CIs.
    Switches to quasi-Poisson (Pearson-scaled covariance) if dispersion > 1.2."""
    d = drives[drives.age_ok].copy()
    d["age_band"] = pd.cut((d.entry_age_d + d.exit_age_d) / 2 / 365.25,
                           [0, 1, 2, 3, 4, 5, 6, 20], right=False).astype(str)
    d["cap_band"] = pd.cut(d.capacity_tb, [0, 10, 14, 18, 30], right=False,
                           labels=["4-8TB", "10-12TB", "14-16TB", "18-26TB"]).astype(str)
    agg = (d.groupby(["manufacturer", "cap_band", "age_band", "datacenter"], observed=True)
             .agg(failures=("event", "sum"), drive_days=("drive_days", "sum")).reset_index())
    agg = agg[agg.drive_days > 0]
    agg["log_exposure"] = np.log(agg.drive_days / 365.0)
    formula = ("failures ~ C(manufacturer, Treatment('Toshiba')) + C(cap_band, Treatment('14-16TB'))"
               " + C(age_band, Treatment('[3, 4)')) + C(datacenter)")
    m = smf.glm(formula, agg, family=sm.families.Poisson(), offset=agg.log_exposure).fit()
    dispersion = m.pearson_chi2 / m.df_resid
    family = "Poisson"
    if dispersion > 1.2:
        # quasi-Poisson: same point estimates, covariance scaled by Pearson chi2/df
        m = smf.glm(formula, agg, family=sm.families.Poisson(), offset=agg.log_exposure).fit(scale="X2")
        family = "quasi-Poisson"
    ci = m.conf_int()
    irr = pd.DataFrame({"term": m.params.index, "irr": np.exp(m.params.values),
                        "irr_lo": np.exp(ci[0].values), "irr_hi": np.exp(ci[1].values),
                        "p_value": m.pvalues.values})
    irr = irr[irr.term != "Intercept"].reset_index(drop=True)
    return irr, {"family": family, "pearson_dispersion": float(dispersion), "n_cells": len(agg),
                 "aic": float(m.aic)}

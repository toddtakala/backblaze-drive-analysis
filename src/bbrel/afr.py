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


GLM_AGE_EDGES_Y = (0, 1, 2, 3, 4, 5, 6, 20)
GLM_AGE_LABELS = ("[0, 1)", "[1, 2)", "[2, 3)", "[3, 4)", "[4, 5)", "[5, 6)", "[6, 20)")


def lexis_split(drives: pd.DataFrame, cal_cuts, age_edges_y=GLM_AGE_EDGES_Y, by: list[str] | None = None) -> pd.DataFrame:
    """Split each drive's observed interval by calendar period and age band (a Lexis split).

    A drive is observed from first_date to the end of last_date; its age runs from entry_age_d to
    exit_age_d over the same days. cal_cuts are the period boundaries (dates, ascending); exposure outside
    [cal_cuts[0], cal_cuts[-1]) is dropped. A failure falls in the period of its last day and the band of its
    exit age. Returns drive_years and failures per by x period x age band; `period` is the start of the
    calendar period and `age_band` the band's label "[a, b)".
    """
    by = by or []
    t0 = drives.first_date.to_numpy().astype("datetime64[D]").astype(np.int64)
    t1 = drives.last_date.to_numpy().astype("datetime64[D]").astype(np.int64) + 1      # end of the last day
    e = drives.entry_age_d.to_numpy(float)
    x = drives.exit_age_d.to_numpy(float)
    ev = drives.event.to_numpy(bool)
    cuts = np.asarray(pd.to_datetime(pd.Series(cal_cuts)).to_numpy().astype("datetime64[D]").astype(np.int64))
    edges = np.asarray(age_edges_y, float) * 365.25
    keys = drives[by].reset_index(drop=True) if by else pd.DataFrame(index=range(len(drives)))
    parts = []
    for k in range(len(cuts) - 1):
        a = np.maximum(t0, cuts[k]); b = np.minimum(t1, cuts[k + 1])
        live = b > a
        if not live.any():
            continue
        fail_here = ev & (t1 - 1 >= cuts[k]) & (t1 - 1 < cuts[k + 1])
        age_a, age_b = e + (a - t0), e + (b - t0)
        for j in range(len(edges) - 1):
            lo, hi = edges[j], edges[j + 1]
            dy = np.clip(np.minimum(age_b, hi) - np.maximum(age_a, lo), 0, None) / 365.25
            f = fail_here & (x >= lo) & (x < hi)
            keep = live & ((dy > 0) | f)
            if not keep.any():
                continue
            p = keys[keep].copy()
            p["period"] = pd.Timestamp(int(cuts[k]), unit="D")
            p["age_band"] = f"[{age_edges_y[j]:g}, {age_edges_y[j + 1]:g})"
            p["drive_years"], p["failures"] = dy[keep], f[keep].astype(int)
            parts.append(p.groupby(by + ["period", "age_band"], observed=True, dropna=False)[["drive_years", "failures"]]
                         .sum().reset_index())
    out = pd.concat(parts, ignore_index=True)
    return out.groupby(by + ["period", "age_band"], observed=True, dropna=False)[["drive_years", "failures"]].sum().reset_index()


def poisson_glm_split(drives: pd.DataFrame, cal_cuts, year_term: bool = True, datacenter: bool = False) -> tuple[pd.DataFrame, dict]:
    """The age-adjusted GLM of poisson_glm on Lexis-split exposure, for a long history.

    failures ~ manufacturer + capacity + age band [+ calendar period] [+ datacenter], offset log(drive-years),
    where age band and period are the drive's age and the calendar period of each piece of exposure, not of
    the drive as a whole (over a 12-year history a drive spans many age bands and fleet eras). Only age_ok
    drives, as in poisson_glm. With datacenter=True, drives without one are dropped: pass cal_cuts that begin
    when the column does. Quasi-Poisson if the Pearson dispersion exceeds 1.2.
    """
    d = drives[drives.age_ok].copy()
    d["cap_band"] = pd.cut(d.capacity_tb, [0, 10, 14, 18, 30], right=False,
                           labels=["4-8TB", "10-12TB", "14-16TB", "18-26TB"]).astype(str)
    by = ["manufacturer", "cap_band"] + (["datacenter"] if datacenter else [])
    if datacenter:
        d = d[d.datacenter.notna()]
    agg = lexis_split(d, cal_cuts, by=by)
    agg = agg[agg.drive_years > 0].copy()
    agg["period"] = agg.period.dt.strftime("%Y-%m-%d")
    agg["log_exposure"] = np.log(agg.drive_years)
    ref_period = agg.groupby("period").drive_years.sum().idxmax()
    formula = ("failures ~ C(manufacturer, Treatment('Toshiba')) + C(cap_band, Treatment('14-16TB'))"
               " + C(age_band, Treatment('[3, 4)'))"
               + (f" + C(period, Treatment('{ref_period}'))" if year_term else "")
               + (" + C(datacenter)" if datacenter else ""))
    m = smf.glm(formula, agg, family=sm.families.Poisson(), offset=agg.log_exposure).fit()
    dispersion = m.pearson_chi2 / m.df_resid
    family = "Poisson"
    if dispersion > 1.2:
        m = smf.glm(formula, agg, family=sm.families.Poisson(), offset=agg.log_exposure).fit(scale="X2")
        family = "quasi-Poisson"
    ci = m.conf_int()
    irr = pd.DataFrame({"term": m.params.index, "irr": np.exp(m.params.values),
                        "irr_lo": np.exp(ci[0].values), "irr_hi": np.exp(ci[1].values),
                        "p_value": m.pvalues.values})
    irr = irr[irr.term != "Intercept"].reset_index(drop=True)
    return irr, {"family": family, "pearson_dispersion": float(dispersion), "n_cells": int(len(agg)),
                 "aic": float(m.aic), "drive_years": float(agg.drive_years.sum()), "failures": int(agg.failures.sum()),
                 "periods": sorted(agg.period.unique().tolist()), "reference_period": ref_period,
                 "terms": formula.split("~", 1)[1].strip()}

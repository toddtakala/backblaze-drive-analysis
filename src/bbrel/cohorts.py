"""Do drives from one batch fail together? Two batch proxies, two tests.

Batch proxies (Drive Stats has no lot or batch field):
* install cohort: model + datacenter + estimated install month, where install date = first day seen
  minus power-on age. Drives bought and racked together share it; it works the same for every vendor.
* serial prefix: the first k characters of the serial number, with k chosen per model as the longest
  prefix whose groups have a median of at least MIN_COHORT drives. Serial encodings are vendor-specific
  and undocumented, so this is a check, not the main test.

Test 1, heterogeneity (is the failure rate different between batches, after age?). Within each model,
each cohort's expected failures come from the model's own age-specific rates (indirect standardization
over half-year age bands, exact exposure). The Pearson statistic sum (O - E)^2 / E against chi-square
on k - 1 df tests for extra-Poisson variation between cohorts; tau^2, the method-of-moments variance of
a cohort's relative risk, measures how much (0 = no batch effect). tau^2 is what the redundancy model
uses for correlated failures.

Test 2, timing (do a batch's failures arrive close together?). Count pairs of failures in the same
cohort within WINDOW_DAYS of each other, and compare with a permutation null that shuffles failure
dates among failed drives of the same model, datacenter and 1-year age band. Shared age alone makes
same-cohort drives fail at similar times under wear-out; shuffling within age bands removes that, so
an excess is clustering beyond age.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .afr import exposure_by_age_band

MIN_COHORT = 100      # drives
WINDOW_DAYS = 14
EDGES = np.arange(0, 12.5, 0.5)


def _days(col) -> np.ndarray:
    return np.array([np.datetime64(v, "D") for v in col]).astype("int64")


def install_cohorts(drives: pd.DataFrame) -> pd.Series:
    # integer days, not pandas datetimes (which crash on this platform's build)
    first = _days(drives.first_date)
    inst = (first - drives.entry_age_d.round().to_numpy()).astype("int64").astype("datetime64[D]")
    month = inst.astype("datetime64[M]").astype(str)
    return drives.model + "|" + drives.datacenter.fillna("?") + "|" + pd.Series(month, index=drives.index)


def serial_cohorts(drives: pd.DataFrame, min_size: int = MIN_COHORT) -> pd.Series:
    out = pd.Series(index=drives.index, dtype=object)
    for m, g in drives.groupby("model"):
        best = None
        for k in range(2, 7):
            sizes = g.serial_number.str[:k].value_counts()
            if sizes.median() >= min_size and len(sizes) >= 5:
                best = k
        if best:
            out.loc[g.index] = m + "|" + g.serial_number.str[:best]
    return out


def heterogeneity(drives: pd.DataFrame, cohort: pd.Series, min_size: int = MIN_COHORT) -> pd.DataFrame:
    d = drives.assign(cohort=cohort).dropna(subset=["cohort"])
    size = d.cohort.map(d.cohort.value_counts())
    d = d[size >= min_size]
    rows = []
    for m, g in d.groupby("model"):
        if g.cohort.nunique() < 3 or g.event.sum() < 20:
            continue
        b = exposure_by_age_band(g, EDGES, by=["cohort"])
        band = b.groupby("band_lo")[["failures", "drive_years"]].sum()
        rate = band.failures / band.drive_years
        b["expected"] = b.drive_years * b.band_lo.map(rate)
        c = b.groupby("cohort")[["failures", "expected", "drive_years"]].sum()
        c = c[c.expected > 0]
        k = len(c)
        O, E = c.failures.to_numpy(float), c.expected.to_numpy(float)
        chi2 = float(((O - E) ** 2 / E).sum())
        # method of moments for a gamma frailty: Var(O) = E + tau^2 E^2
        tau2 = max(0.0, float((((O - E) ** 2 - O).sum()) / (E ** 2).sum()))
        rows.append({"model": m, "cohorts": k, "drives": int(len(g)), "failures": int(O.sum()),
                     "chi2": chi2, "df": k - 1, "dispersion": chi2 / (k - 1),
                     "p_value": float(stats.chi2.sf(chi2, k - 1)), "tau2": tau2,
                     "rr_max": float((O / E).max()), "rr_min": float((O / E).min())})
    return pd.DataFrame(rows)


def timing(drives: pd.DataFrame, cohort: pd.Series, n_perm: int = 2000, seed: int = 0) -> dict:
    """Same-cohort failure pairs within WINDOW_DAYS, observed vs. age-matched permutation null."""
    rng = np.random.default_rng(seed)
    f = drives.assign(cohort=cohort)[drives.event].dropna(subset=["cohort"]).copy()
    f["day"] = _days(f.last_date)
    f["stratum"] = f.model + "|" + f.datacenter.fillna("?") + "|" + (f.exit_age_d // 365.25).astype(int).astype(str)
    f = f.sort_values(["stratum", "cohort"]).reset_index(drop=True)
    codes = f.cohort.astype("category").cat.codes.to_numpy()
    strata = [np.flatnonzero(f.stratum.to_numpy() == s) for s in f.stratum.unique()]
    strata = [ix for ix in strata if len(ix) > 1]
    days = f.day.to_numpy()

    def count(dy):
        # composite key keeps each cohort contiguous; pairs = later failures in the same cohort within the window
        key = np.sort(codes.astype(np.int64) * 1_000_000 + (dy - dy.min()))
        return int((np.searchsorted(key, key + WINDOW_DAYS, side="right") - np.arange(1, len(key) + 1)).sum())

    obs = count(days)
    null = np.empty(n_perm)
    for i in range(n_perm):
        dy = days.copy()
        for ix in strata:
            dy[ix] = dy[rng.permutation(ix)]
        null[i] = count(dy)
    return {"window_days": WINDOW_DAYS, "failures": int(len(f)), "pairs_observed": obs,
            "pairs_null_mean": float(null.mean()), "pairs_null_p05": float(np.quantile(null, 0.05)),
            "pairs_null_p95": float(np.quantile(null, 0.95)),
            "excess_ratio": float(obs / null.mean()) if null.mean() > 0 else np.nan,
            "p_value": float((1 + (null >= obs).sum()) / (1 + n_perm))}

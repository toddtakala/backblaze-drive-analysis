"""Competing risks: a drive leaves service by failing or by being retired, whichever comes first.

Treating retirement as censoring and reading 1 - Kaplan-Meier answers "what share would fail by age t if none were
ever retired". The share that actually fails in service by age t is smaller, because a retired drive can no longer
fail in the data. That share is the cumulative incidence function (CIF), estimated here with the Aalen-Johansen
estimator for left-truncated data:

    CIF_k(t) = sum over event ages a <= t of S(a-) d_k(a) / n(a)

where n(a) counts the drives under observation just before age a (entered before a, not yet gone), d_k(a) the exits
from cause k at a, and S the overall probability of still being in service. The CIFs and S add to one. Everything
is conditional on being in service at the starting age.
"""
from __future__ import annotations

import numpy as np


def aalen_johansen(entry, exit, cause, grid, start: float = 0.0) -> dict:
    """entry, exit: ages; cause: 0 = still in service at exit (censored), 1..K = cause of exit. grid: ages at
    which to report. Returns {"in_service": S(grid), "cif": {k: CIF_k(grid)}, "km": {k: 1 - KM_k(grid)},
    "at_risk": n(grid)}, conditional on being in service at `start`. km treats every other cause as censoring."""
    entry, exit, cause = (np.asarray(v) for v in (entry, exit, cause))
    keep = exit > start
    entry, exit, cause = np.maximum(entry[keep], start).astype(float), exit[keep].astype(float), cause[keep]
    grid = np.asarray(grid, float)
    causes = sorted(int(k) for k in np.unique(cause) if k != 0)
    times = np.unique(exit[cause != 0])
    se, sx = np.sort(entry), np.sort(exit)
    n = np.searchsorted(se, times, side="left") - np.searchsorted(sx, times, side="left")
    d = {k: np.searchsorted(np.sort(exit[cause == k]), times, side="right")
         - np.searchsorted(np.sort(exit[cause == k]), times, side="left") for k in causes}
    d_all = sum(d.values()) if causes else np.zeros(len(times))
    with np.errstate(divide="ignore", invalid="ignore"):
        frac_all = np.where(n > 0, d_all / n, 0.0)
        S = np.cumprod(1 - frac_all)
        S_prev = np.r_[1.0, S[:-1]]
        idx = np.searchsorted(times, grid, side="right") - 1

        def at(v, empty):
            return np.where(idx >= 0, v[np.maximum(idx, 0)], empty) if len(times) else np.full(len(grid), empty)

        out = {"in_service": at(S, 1.0), "cif": {}, "km": {},
               "at_risk": np.searchsorted(se, grid, side="right") - np.searchsorted(sx, grid, side="left")}
        for k in causes:
            fk = np.where(n > 0, d[k] / n, 0.0)
            out["cif"][k] = at(np.cumsum(S_prev * fk), 0.0)
            out["km"][k] = at(1 - np.cumprod(1 - fk), 0.0)
    return out

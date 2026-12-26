"""Data-loss probability of an erasure-coded group, from the measured drive failure rates.

A group of n = k + m drives survives any m concurrent failures; it loses data when an (m+1)-th drive
fails before the earlier ones are rebuilt. Modeled as a continuous-time Markov chain on the number of
failed drives (0 .. m+1, the last absorbing): failure rate (n - i) * lambda out of state i, rebuild
rate i * mu (each failed drive rebuilds in parallel; mean rebuild time W = 1 / mu). Rebuilds take days
and the horizon is a year, so the chain sits in its quasi-stationary state and loss arrives at the
rate r = pi_m (n - m) lambda, with pi from the birth-death product form; P(loss in T) = 1 - exp(-r T).
The product form keeps full relative precision at 1e-15 and below, where the matrix exponential of
the generator does not; p_loss_expm() is kept to cross-check the two where both are accurate.

Correlated failures, from the data:
* batch frailty: every drive in the group comes from one batch whose failure rate is lambda * Z, with
  Z ~ Gamma(mean 1, variance tau^2) and tau^2 measured between install cohorts (cohorts.py). The loss
  probability is averaged over Z by Gauss-Laguerre quadrature. A group whose drives come from
  different batches has independent Z per drive, which to leading order is the independent case.
* a cluster: lambda multiplied by `cluster_rr` for `cluster_weeks` of the year (the April 2026 cluster
  ran at 2.09x for about 4 weeks), solved piecewise.

Unrecoverable read errors (URE): during a rebuild with all m parity drives already consumed, every
surviving drive is read in full, and one unreadable sector then means a lost stripe (not a lost group).
ure_probability() gives that chance at the datasheet error-rate limit.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg, special

LAYOUTS = {"17+3": (17, 3), "16+4": (16, 4), "8+2": (8, 2)}


def _generator(n: int, m: int, lam: float, mu: float) -> np.ndarray:
    s = m + 2  # states 0..m+1
    Q = np.zeros((s, s))
    for i in range(m + 1):
        Q[i, i + 1] = (n - i) * lam
        if i > 0:
            Q[i, i - 1] = i * mu
        Q[i, i] = -Q[i].sum()
    return Q


def loss_rate(n: int, m: int, lam: float, rebuild_days: float, dependence: float = 1.0) -> float:
    """Data-loss events per group-year in the quasi-stationary chain.

    dependence multiplies every surviving drive's failure rate while the group has a failed drive (states 1..m):
    the measured short-term excess of a second failure in the same group (scripts/location_study.py). 1 is
    independence."""
    mu = 365.25 / rebuild_days
    w = np.ones(m + 1)
    for i in range(m):
        w[i + 1] = w[i] * (n - i) * lam * (dependence if i else 1.0) / ((i + 1) * mu)
    pi = w / w.sum()
    return float(pi[m] * (n - m) * lam * (dependence if m else 1.0))


def reach_rate(n: int, m: int, j: int, lam: float, rebuild_days: float) -> float:
    """Rate (per group-year) at which the group reaches j concurrent failures (j <= m)."""
    mu = 365.25 / rebuild_days
    w = np.ones(m + 1)
    for i in range(m):
        w[i + 1] = w[i] * (n - i) * lam / ((i + 1) * mu)
    pi = w / w.sum()
    return float(pi[j - 1] * (n - j + 1) * lam)


def p_loss(n: int, m: int, lam: float, rebuild_days: float, years: float = 1.0,
           cluster_rr: float = 1.0, cluster_weeks: float = 0.0) -> float:
    """Probability that a group loses data within `years`. lam is per drive-year."""
    t_c = cluster_weeks * 7 / 365.25
    r = loss_rate(n, m, lam * cluster_rr, rebuild_days) * t_c + loss_rate(n, m, lam, rebuild_days) * (years - t_c)
    return float(-np.expm1(-r))


def p_loss_expm(n: int, m: int, lam: float, rebuild_days: float, years: float = 1.0) -> float:
    """Same quantity from the transient solution (matrix exponential); for cross-checks only."""
    mu = 365.25 / rebuild_days
    p0 = np.zeros(m + 2)
    p0[0] = 1.0
    return float((p0 @ linalg.expm(_generator(n, m, lam, mu) * years))[-1])


def p_loss_frailty(n: int, m: int, lam: float, rebuild_days: float, tau2: float, nodes: int = 40, **kw) -> float:
    """Average of p_loss over a shared batch frailty Z ~ Gamma(shape 1/tau2, scale tau2)."""
    if tau2 <= 0:
        return p_loss(n, m, lam, rebuild_days, **kw)
    a = 1 / tau2
    x, w = special.roots_genlaguerre(nodes, a - 1)    # integrates x^(a-1) e^-x
    z = x / a                                         # Z = X * tau2, X ~ Gamma(a, 1)
    vals = np.array([p_loss(n, m, lam * zi, rebuild_days, **kw) for zi in z])
    return float((w * vals).sum() / special.gamma(a))


def ure_probability(read_tb: float, ure_per_bit: float = 1e-15) -> float:
    """Chance of at least one unrecoverable read error while reading read_tb terabytes."""
    return float(-np.expm1(-read_tb * 1e12 * 8 * ure_per_bit))


def sweep(lams: dict, tau2: float, rebuild_days=(1, 2, 3, 5, 7, 10, 14), cluster_rr: float = 2.09,
          cluster_weeks: float = 4.0):
    """Annual loss probability for every layout x failure rate x rebuild time x correlation scenario."""
    import pandas as pd
    rows = []
    for lay, (k, m) in LAYOUTS.items():
        n = k + m
        for lname, lam in lams.items():
            for W in rebuild_days:
                ind = p_loss(n, m, lam, W)
                rows.append({"layout": lay, "rate": lname, "afr": lam, "rebuild_days": W,
                             "independent": ind,
                             "same_batch": p_loss_frailty(n, m, lam, W, tau2),
                             "cluster": p_loss(n, m, lam, W, cluster_rr=cluster_rr, cluster_weeks=cluster_weeks),
                             "same_batch_cluster": p_loss_frailty(n, m, lam, W, tau2, cluster_rr=cluster_rr,
                                                                  cluster_weeks=cluster_weeks)})
    out = pd.DataFrame(rows)
    for c in ("same_batch", "cluster", "same_batch_cluster"):
        out[f"{c}_x"] = out[c] / out.independent
    return out

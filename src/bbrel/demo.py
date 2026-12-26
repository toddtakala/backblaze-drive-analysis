"""Reliability demonstration: how much running time it takes to accept or reject a drive model on its failure rate.

Two plans for the same question, "is the annual failure rate at most lam0 (accept) or at least lam1 (reject)?",
with producer's risk alpha (rejecting a model that runs at lam0) and consumer's risk beta (accepting one at lam1):

* a fixed-length test: run T drive-years and accept if there are at most c failures (`fixed_plan`);
* Wald's sequential probability ratio test: after every day, compare the log likelihood ratio
  n ln(lam1/lam0) - (lam1 - lam0) T with two limits, and stop as soon as it crosses one (`sprt_run`). In the
  (T, n) plane the limits are two parallel lines (`sprt_lines`).

`oc_curve` gives Wald's approximations to the operating characteristic (probability of acceptance at any true
rate) and the expected test length.

Both assume failures arrive as a Poisson process at a constant rate. Drive failures are clustered (variance phi
times the mean), which makes the nominal risks optimistic. Dividing the log likelihood ratio by phi (a
quasi-likelihood test) widens the continue region by that factor; `sprt_run` takes phi, and the pipeline checks the
realized risks by replaying the test from many start dates.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats


def fixed_plan(lam0: float, lam1: float, alpha: float, beta: float) -> tuple[int, float]:
    """Smallest acceptance number c, and the test length T (drive-years), with P(accept | lam0) >= 1 - alpha and
    P(accept | lam1) <= beta. T is set by the consumer's risk: P(N <= c | lam1 T) = beta."""
    for c in range(0, 2000):
        t = stats.chi2.ppf(1 - beta, 2 * c + 2) / (2 * lam1)
        if stats.poisson.cdf(c, lam0 * t) >= 1 - alpha:
            return c, float(t)
    raise ValueError("no plan found")


def zero_failure_time(lam: float, confidence: float) -> float:
    """Drive-years without a failure that demonstrate a rate of at most lam at the given confidence."""
    return -math.log(1 - confidence) / lam


def sprt_limits(alpha: float, beta: float) -> tuple[float, float]:
    """Wald's limits on the log likelihood ratio: reject at or above ln A, accept at or below ln B."""
    return math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))


def sprt_lines(lam0: float, lam1: float, alpha: float, beta: float, phi: float = 1.0) -> dict:
    """The decision lines n = intercept + slope * T: reject on or above the upper, accept on or below the lower."""
    a, b = sprt_limits(alpha, beta)
    d = math.log(lam1 / lam0)
    return {"slope": (lam1 - lam0) / d, "reject_intercept": phi * a / d, "accept_intercept": phi * b / d}


def sprt_run(n_cum, t_cum, lam0: float, lam1: float, alpha: float, beta: float, phi: float = 1.0) -> dict:
    """Run the test along cumulative failures n_cum and drive-years t_cum. Returns the decision ("accept",
    "reject" or "continue" if neither limit is reached) and the index, drive-years and failures at the stop."""
    n, t = np.asarray(n_cum, float), np.asarray(t_cum, float)
    a, b = sprt_limits(alpha, beta)
    llr = (n * math.log(lam1 / lam0) - (lam1 - lam0) * t) / phi
    hit = np.flatnonzero((llr >= a) | (llr <= b))
    if len(hit) == 0:
        return {"decision": "continue", "index": len(n) - 1, "drive_years": float(t[-1]), "failures": float(n[-1])}
    i = int(hit[0])
    return {"decision": "reject" if llr[i] >= a else "accept", "index": i, "drive_years": float(t[i]),
            "failures": float(n[i])}


def oc_curve(lam, lam0: float, lam1: float, alpha: float, beta: float, phi: float = 1.0):
    """Wald's approximations at true rate(s) lam: P(accept) and the expected drive-years to a decision.
    phi widens both limits (the quasi-likelihood test), for Poisson data."""
    lam = np.atleast_1d(np.asarray(lam, float))
    a, b = (phi * x for x in sprt_limits(alpha, beta))
    d, diff = math.log(lam1 / lam0), lam1 - lam0
    lam_star = diff / d                       # the rate at which the log likelihood ratio has no drift
    p, et = np.empty_like(lam), np.empty_like(lam)
    for i, x in enumerate(lam):
        drift = x * d - diff
        if abs(x - lam_star) < 1e-9 * lam_star:
            p[i] = a / (a - b)
            et[i] = -a * b / (x * d * d)
            continue
        # h solves E[exp(h z)] = 1 for the increment z of the log likelihood ratio: x (r^h - 1) = h diff
        f = lambda h: x * (math.exp(h * d) - 1) - h * diff          # noqa: E731
        h = optimize.brentq(f, 1e-9, 60) if x < lam_star else optimize.brentq(f, -60, -1e-9)
        p[i] = (math.exp(h * a) - 1) / (math.exp(h * a) - math.exp(h * b))
        et[i] = (p[i] * b + (1 - p[i]) * a) / drift
    return p, et


def simulate(lam: float, lam0: float, lam1: float, alpha: float, beta: float, phi: float = 1.0,
             clustered: float = 1.0, step: float = 2.0, max_drive_years: float = 8000.0, reps: int = 2000,
             seed: int = 0) -> dict:
    """The test's behaviour at true rate lam by simulation: P(accept), P(reject), P(no decision by
    max_drive_years) and the mean drive-years to the stop. Failures arrive in steps of `step` drive-years, Poisson
    or, with clustered > 1, negative binomial with that variance-to-mean ratio. phi is the test's own divisor.
    Unlike Wald's formulas this includes the overshoot past a limit."""
    rng = np.random.default_rng(seed)
    n_steps = int(max_drive_years / step)
    mu = lam * step
    if clustered > 1:
        x = rng.negative_binomial(mu / (clustered - 1), 1 / clustered, (reps, n_steps))
    else:
        x = rng.poisson(mu, (reps, n_steps))
    a, b = sprt_limits(alpha, beta)
    t = step * np.arange(1, n_steps + 1)
    llr = (np.cumsum(x, axis=1) * math.log(lam1 / lam0) - (lam1 - lam0) * t) / phi
    hit = (llr >= a) | (llr <= b)
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), n_steps - 1)
    at = llr[np.arange(reps), first]
    decided = hit.any(axis=1)
    return {"accept": float((decided & (at <= b)).mean()), "reject": float((decided & (at >= a)).mean()),
            "continue": float((~decided).mean()), "drive_years": float(t[first].mean())}

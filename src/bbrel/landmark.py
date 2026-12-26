"""Landmark survival models: risk over the next weeks given a drive's SMART state today.

bbrel.survival fits a Cox model on drive age with time-varying SMART covariates, then predicts by holding the
landmark's state fixed over the horizon. That overstates the riskiest drives: a drive with growing media errors
on the landmark day is often pulled or stops growing, so its hazard does not stay 45 times the baseline for 90
days. A landmark model (van Houwelingen, 2007) asks the question the prediction asks. Every drive alive on a
landmark date L is one row, with its SMART state on L and its follow-up in days since L, stopped at a window w:

    time = min(days to failure or exit, w),  event = failed within w days

Rows from many landmarks are stacked, so a drive appears once per landmark it was alive on. Two models are fitted
on these rows:

    landmark Cox   h(t | x(L)) = h0(t) exp(gamma · z), t = days since L, one fit per window w = skip + horizon,
                   with Breslow's baseline on the day grid; z = SMART state, log age, and the drive model's
                   age-only Weibull hazard over the window (which carries the model and age)
    survival forest  the same z, no proportional hazards; its cumulative hazard is read at the days needed

Neither extrapolates in time: t only runs from 0 to w, which the training landmarks cover.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .survival import COVARIATES, weibull_cumhaz

WINDOW = 97                    # longest horizon (90 days) plus the skipped first week
FEATURES = COVARIATES + ["log_age_years", "log_base_hazard"]


def offsets(lm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(fail_off, exit_off): the day offset from the landmark at which each row failed (NaN if it didn't) and
    left the data. As in bbrel.survival.outcome, a drive seen through the end of day L + k leaves at k + 1."""
    fail = (lm.fail_date - lm.landmark).dt.days.to_numpy(float) + 1
    exit_ = (lm.exit_date - lm.landmark).dt.days.to_numpy(float) + 1
    return fail, exit_


def window(lm: pd.DataFrame, w: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """(time, event) in days since the landmark, censored at w."""
    fail, exit_ = offsets(lm)
    event = ~np.isnan(fail) & (fail <= w)
    time = np.minimum(np.where(event, fail, exit_), w)
    return time, event


def features(lm: pd.DataFrame, weibull: dict, w: int = WINDOW) -> pd.DataFrame:
    """FEATURES for landmark rows. log_base_hazard is log(H(a + w) - H(a)) of the drive model's age-only Weibull:
    its expected failures over the window from model and age alone. Rows of drive models without a Weibull get NaN."""
    a = lm.age.to_numpy(float)
    s = lm.model.to_numpy()
    known = np.isin(s, list(weibull))
    dh = np.full(len(lm), np.nan)
    if known.any():
        dh[known] = weibull_cumhaz(weibull, s[known], a[known] + w) - weibull_cumhaz(weibull, s[known], a[known])
    out = lm[COVARIATES].astype(float).copy()
    out["log_age_years"] = np.log(np.maximum(a, 1.0) / 365.25)
    out["log_base_hazard"] = np.log(dh)
    return out.reset_index(drop=True)


def sample(event: np.ndarray, frac: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(index, weight): every row with an event, and a random `frac` of the others weighted 1 / frac."""
    rng = np.random.default_rng(seed)
    keep = event | (rng.random(len(event)) < frac)
    idx = np.flatnonzero(keep)
    return idx, np.where(event[idx], 1.0, 1.0 / frac)


def breslow_grid(time: np.ndarray, event: np.ndarray, lp: np.ndarray, weight: np.ndarray | None = None,
                 w: int = WINDOW) -> np.ndarray:
    """Breslow cumulative baseline hazard at days 0..w (H0[0] = 0), for integer-day times since the landmark:
    H0(t) = sum over days s <= t of (weighted failures on s) / (weighted sum of exp(lp) over rows at risk on s).
    A row with time T is at risk on days 1..T."""
    weight = np.ones(len(time)) if weight is None else weight
    t = np.clip(np.ceil(time).astype(int), 0, w)
    r = weight * np.exp(lp)
    leave = np.bincount(t, weights=r, minlength=w + 1)            # risk mass that leaves after day t
    at_risk = r.sum() - np.concatenate([[0.0], np.cumsum(leave)[:-1]])
    d = np.bincount(t[event], weights=weight[event], minlength=w + 1)
    inc = np.divide(d, at_risk, out=np.zeros(w + 1), where=at_risk > 0)
    inc[0] = 0.0
    return np.cumsum(inc)


def _day_sums(t: np.ndarray, X: np.ndarray, r: np.ndarray, w: int):
    """Risk-set sums on days 1..w for rows at risk on days 1..t: S0 = sum r, S1 = sum r x, S2 = sum r x x'."""
    def rev_cum(v):                     # sum over rows with t >= day, for day = 0..w
        return np.cumsum(np.bincount(t, weights=v, minlength=w + 1)[::-1])[::-1]
    p = X.shape[1]
    S0 = rev_cum(r)
    S1 = np.stack([rev_cum(r * X[:, j]) for j in range(p)], axis=1)
    S2 = np.zeros((w + 1, p, p))
    for i in range(p):
        for j in range(i, p):
            S2[:, i, j] = S2[:, j, i] = rev_cum(r * X[:, i] * X[:, j])
    return S0, S1, S2


def _group_sum(codes: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    return np.stack([np.bincount(codes, weights=v[:, j], minlength=n) for j in range(v.shape[1])], axis=1)


def fit_cox(time: np.ndarray, event: np.ndarray, X: np.ndarray, weight: np.ndarray | None = None,
            cluster: np.ndarray | None = None, w: int = WINDOW, penalizer: float = 1e-4, tol: float = 1e-9,
            max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """(gamma, covariance) of a Cox model on integer-day times 1..w, Breslow ties, ridge penalty
    penalizer/2 * |gamma|^2 per unit weight (so it doesn't grow with the number of rows).

    Every risk set is a day, so the partial likelihood needs only per-day sums. The covariance is the sandwich
    clustered by `cluster` (one drive at many landmarks is one cluster), or the inverse information without it."""
    n, p = X.shape
    weight = np.ones(n) if weight is None else weight
    t = np.clip(np.ceil(time).astype(int), 0, w)
    d = np.bincount(t[event], weights=weight[event], minlength=w + 1)
    d[0] = 0.0
    xd = _group_sum(t[event], weight[event, None] * X[event], w + 1)
    xd[0] = 0.0
    lam = penalizer * weight.sum()
    g = np.zeros(p)

    def parts(g):
        r = weight * np.exp(X @ g)
        S0, S1, S2 = _day_sums(t, X, r, w)
        ok = (d > 0) & (S0 > 0)
        ll = float(np.sum(xd @ g) - np.sum(d[ok] * np.log(S0[ok]))) - lam / 2 * g @ g
        xbar = np.divide(S1, S0[:, None], out=np.zeros_like(S1), where=S0[:, None] > 0)
        U = xd.sum(0) - (d[:, None] * xbar).sum(0) - lam * g
        V = np.divide(S2, S0[:, None, None], out=np.zeros_like(S2), where=S0[:, None, None] > 0) \
            - xbar[:, :, None] * xbar[:, None, :]
        I = np.einsum("t,tij->ij", d, V) + lam * np.eye(p)
        return ll, U, I, r, S0, xbar

    ll, U, I, *_ = parts(g)
    for _ in range(max_iter):
        step = np.linalg.solve(I, U)
        k = 1.0
        while True:
            ll_new, U_new, I_new, *_ = parts(g + k * step)
            if ll_new >= ll - 1e-12 or k < 1e-4:
                break
            k /= 2
        g = g + k * step
        done = abs(ll_new - ll) < tol * (1 + abs(ll))
        ll, U, I = ll_new, U_new, I_new
        if done:
            break
    _, _, I, r, S0, xbar = parts(g)
    Iinv = np.linalg.inv(I)
    if cluster is None:
        return g, Iinv
    # score residual of each row: its event term minus its share of every risk set it sat in
    dlam = np.divide(d, S0, out=np.zeros(w + 1), where=S0 > 0)
    L = np.cumsum(dlam)
    M = np.cumsum(dlam[:, None] * xbar, axis=0)
    res = np.where(event[:, None], X - xbar[t], 0.0) * weight[:, None] - r[:, None] * (X * L[t, None] - M[t])
    codes, _ = pd.factorize(cluster)
    Uc = _group_sum(codes, res, codes.max() + 1)
    return g, Iinv @ (Uc.T @ Uc) @ Iinv


def interval(cumhaz_at, skip: int, H: int, stop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(risk, expected) from cumhaz_at(day array or scalar) -> per-row cumulative hazard since the landmark:
    risk = P(fail in (skip, skip + H] | alive at skip), expected = hazard over the part of it each row was seen."""
    h0 = cumhaz_at(skip)
    return 1.0 - np.exp(-(cumhaz_at(skip + H) - h0)), cumhaz_at(stop) - h0

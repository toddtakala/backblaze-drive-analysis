"""Remaining life per drive, with prediction intervals.

The survival model (bbrel.survival) fits one Weibull per drive model on its training years. Most drive models are
seen young there, and a Weibull fitted on a falling early hazard extrapolates the fall: in the three-year test its
drives under two years old fail at 0.3 of the predicted rate and its drives aged four to six at twice the rate.
The fix here is one age curve shared by every drive model, learned from the models that have already been seen old,
with a shrunk scale per drive model on top:

    baseline   h(a | model) = m_model * r(a),  r piecewise constant on AGE_EDGES_Y (last bin open),
               fitted by Poisson backfitting on drive-days by age; m_model = (D + k) / (E + k) pulls a drive model
               with few failures toward the fleet (k = SHRINK expected failures)

SMART state on a landmark date then multiplies that baseline, with effects that fade with time since the landmark
(a drive whose sectors are growing today is likely gone or stable a year on):

    landmark   h(t | x, model, a) = h(a + t | model) * exp(alpha_k + beta_k . x),  t in time band k of BANDS_D
               (the last band is open), one Poisson fit per band with the baseline's expected failures as offset

So the cumulative hazard over any horizon, years included, is a sum over bands, and a drive's remaining-life
quantile t_q solves H(t_q) = -log(1 - q). Quantiles are prediction intervals for one drive's failure time, not
confidence intervals for a parameter. They are tested with the probability integral transform: if the model is
right, u = F(T | x) is uniform, and under censoring its distribution is estimated by Kaplan-Meier on (u, event)
(D-calibration, Haider et al., 2020). P(u <= q) is then the share of drives that fail before their q-quantile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

AGE_EDGES_Y = (0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10)
BANDS_D = (0, 30, 90, 180, 365, 730, 1095)
SHRINK = 20.0
YEAR = 365.25


@dataclass
class AgeCurve:
    """r(a) per day on age bins starting at edges (days); the last bin is open. mult: {drive model: m}."""
    edges: np.ndarray
    rates: np.ndarray
    mult: dict = field(default_factory=dict)

    def __post_init__(self):
        widths = np.diff(self.edges)
        self._cum = np.concatenate([[0.0], np.cumsum(self.rates[:-1] * widths)])

    def cum(self, age: np.ndarray) -> np.ndarray:
        """Integral of r from 0 to age."""
        a = np.maximum(np.asarray(age, float), 0.0)
        i = np.clip(np.searchsorted(self.edges, a, side="right") - 1, 0, len(self.edges) - 1)
        return self._cum[i] + self.rates[i] * (a - self.edges[i])

    def m(self, model: np.ndarray) -> np.ndarray:
        return np.array([self.mult.get(s, 1.0) for s in model]) if len(self.mult) else np.ones(len(model))

    def cumhaz(self, model: np.ndarray, a0: np.ndarray, a1: np.ndarray) -> np.ndarray:
        """Baseline expected failures between ages a0 and a1 for drives of these models."""
        return self.m(np.asarray(model)) * (self.cum(a1) - self.cum(a0))


def age_exposure(a0: np.ndarray, a1: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """(n, bins) days each interval [a0, a1) spends in each age bin; the last bin is open."""
    hi = np.append(edges[1:], np.inf)
    return np.clip(np.minimum(a1[:, None], hi) - np.maximum(a0[:, None], edges), 0, None)


def fit_age_curve(model: np.ndarray, a0: np.ndarray, a1: np.ndarray, failed: np.ndarray,
                  edges_y=AGE_EDGES_Y, shrink: float = SHRINK, iters: int = 200,
                  min_failures: int = 30) -> tuple[AgeCurve, pd.DataFrame]:
    """Shared age curve and shrunk per-model scales from drive intervals [a0, a1) in days, failed at a1 or not.
    An age bin with fewer than min_failures failures takes the rate of the nearest younger bin that has them.
    Returns the curve and a table of failures and exposure by age bin."""
    edges = np.asarray(edges_y, float) * YEAR
    X = age_exposure(a0, a1, edges)
    fbin = np.clip(np.searchsorted(edges, a1, side="right") - 1, 0, len(edges) - 1)
    codes, models = pd.factorize(pd.Series(model))
    M, B = len(models), len(edges)
    E = np.zeros((M, B))
    np.add.at(E, codes, X)
    D = np.zeros((M, B))
    np.add.at(D, (codes[failed], fbin[failed]), 1.0)
    m = np.ones(M)
    for _ in range(iters):
        r = D.sum(0) / np.maximum((m[:, None] * E).sum(0), 1e-12)
        m_new = (D.sum(1) + shrink) / ((E * r).sum(1) + shrink)
        if np.max(np.abs(m_new - m)) < 1e-10:
            m = m_new
            break
        m = m_new
    r = D.sum(0) / np.maximum((m[:, None] * E).sum(0), 1e-12)
    # an age bin the data barely reaches carries the last rate it can estimate (none past the oldest drive seen)
    ok = D.sum(0) >= min_failures
    if not ok.any():
        raise ValueError("no age bin has enough failures")
    last = np.maximum.accumulate(np.where(ok, np.arange(B), -1))
    first_ok = int(np.argmax(ok))
    r = r[np.where(last >= 0, last, first_ok)]
    table = pd.DataFrame({"age_from_y": np.asarray(edges_y, float), "failures": D.sum(0),
                          "drive_years": E.sum(0) / YEAR, "rate_per_year": r * YEAR, "estimated": ok})
    return AgeCurve(edges, r, dict(zip(models, m))), table


def band_offsets(curve: AgeCurve, model, age, time, bands=BANDS_D) -> np.ndarray:
    """(n, K) baseline expected failures in each time band over the follow-up [0, time)."""
    lo = np.asarray(bands, float)
    hi = np.append(lo[1:], np.inf)
    t1 = np.minimum(time[:, None], hi)
    t0 = np.minimum(time[:, None], lo)
    mult = curve.m(np.asarray(model))[:, None]
    return mult * (curve.cum(age[:, None] + t1) - curve.cum(age[:, None] + t0))


def band_events(time: np.ndarray, event: np.ndarray, bands=BANDS_D) -> np.ndarray:
    """(n, K) 1 where the failure falls in band k (failure at time t lies in (lo, hi])."""
    k = np.clip(np.searchsorted(np.asarray(bands, float), time, side="left") - 1, 0, len(bands) - 1)
    out = np.zeros((len(time), len(bands)))
    out[np.flatnonzero(event), k[event]] = 1.0
    return out


def fit_bands(offsets: np.ndarray, events: np.ndarray, X: np.ndarray, weight: np.ndarray | None = None,
              ridge: float = 1e-4) -> tuple[np.ndarray, list[dict]]:
    """Per time band, a Poisson regression of the band's failures on X with log(offset) as offset.
    Returns coef (K, 1 + p): intercept alpha_k then beta_k, and a fit summary per band."""
    import statsmodels.api as sm
    w = np.ones(len(X)) if weight is None else weight
    coefs, info = [], []
    for k in range(offsets.shape[1]):
        keep = offsets[:, k] > 0
        Xk = sm.add_constant(X[keep], has_constant="add")
        glm = sm.GLM(events[keep, k], Xk, family=sm.families.Poisson(), offset=np.log(offsets[keep, k]),
                     freq_weights=w[keep])
        f = glm.fit_regularized(alpha=ridge, L1_wt=0.0) if ridge else glm.fit()
        coefs.append(np.asarray(f.params))
        info.append({"band": k, "rows": int(keep.sum()), "failures": float((events[keep, k] * w[keep]).sum()),
                     "expected_baseline": float((offsets[keep, k] * w[keep]).sum())})
    return np.vstack(coefs), info


@dataclass
class RemainingLife:
    """The landmark model: baseline AgeCurve times per-band SMART effects."""
    curve: AgeCurve
    coef: np.ndarray
    bands: tuple = BANDS_D

    def cumhaz(self, model, age, X, t) -> np.ndarray:
        """H(t) since the landmark for each row; t is a scalar or one value per row."""
        lp = self.coef[:, 0] + X @ self.coef[:, 1:].T
        t = np.broadcast_to(np.asarray(t, float), (len(age),))
        return (np.exp(lp) * band_offsets(self.curve, model, age, t, self.bands)).sum(1)


def quantile(H, n: int, q: float, t_max: float = 20 * YEAR, iters: int = 48) -> np.ndarray:
    """Per row, the t with H(t) = -log(1 - q), by bisection; inf where H(t_max) is short of it.
    H: callable taking a vector of t (one per row) and returning the cumulative hazards."""
    target = -np.log1p(-q)
    lo, hi = np.zeros(n), np.full(n, t_max)
    beyond = H(hi) < target
    for _ in range(iters):
        mid = (lo + hi) / 2
        up = H(mid) >= target
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    return np.where(beyond, np.inf, hi)


def km_pit(u: np.ndarray, event: np.ndarray, grid: np.ndarray, weight: np.ndarray | None = None,
           min_at_risk: float = 0.0) -> np.ndarray:
    """Kaplan-Meier estimate of P(U <= g) for each g in grid from (u, event); NaN where fewer than min_at_risk
    rows (weighted) remain at g. Events at a value count before censorings at the same value."""
    w = np.ones(len(u)) if weight is None else np.asarray(weight, float)
    o = np.lexsort((~event, u))
    us, es, ws = u[o], event[o], w[o]
    at_risk = np.cumsum(ws[::-1])[::-1]
    first = np.r_[True, us[1:] != us[:-1]]
    start = np.flatnonzero(first)
    d = np.add.reduceat(ws * es, start)
    n = at_risk[start]
    with np.errstate(divide="ignore", invalid="ignore"):
        logS = np.cumsum(np.log1p(-np.where(n > 0, d / n, 0.0)))
    uu = us[start]
    i = np.searchsorted(uu, grid, side="right") - 1
    F = np.where(i >= 0, 1 - np.exp(logS[np.maximum(i, 0)]), 0.0)
    left = np.r_[at_risk, 0.0][np.searchsorted(us, grid, side="right")]
    return np.where(left >= min_at_risk, F, np.nan)


def _sql_cum(curve: AgeCurve, age: str) -> str:
    """SQL for curve.cum(age): the piecewise-linear integral of the age curve."""
    a = f"greatest({age}, 0)"
    e, r, c = curve.edges, curve.rates, curve._cum
    parts = [f"WHEN {a} < {float(e[i + 1])!r} THEN {float(c[i])!r} + {float(r[i])!r} * ({a} - {float(e[i])!r})"
             for i in range(len(e) - 1)]
    last = len(e) - 1
    return f"(CASE {' '.join(parts)} ELSE {float(c[last])!r} + {float(r[last])!r} * ({a} - {float(e[last])!r}) END)"


def sql_risk(model: RemainingLife, age: str, x: list[str], mult: str, horizon_d: float) -> str:
    """SQL for the model's risk of failing within horizon_d days: 1 - exp(-H(horizon_d)), given SQL expressions
    for the age in days, the covariates (in the order of the model's coefficients) and the drive model's scale."""
    lo = np.asarray(model.bands, float)
    hi = np.append(lo[1:], np.inf)
    terms = []
    for k in range(len(lo)):
        if lo[k] >= horizon_d:
            break
        lp = " + ".join([f"{float(model.coef[k, 0])!r}"] +
                        [f"{float(b)!r} * ({v})" for b, v in zip(model.coef[k, 1:], x)])
        t1 = float(min(hi[k], horizon_d))
        terms.append(f"exp({lp}) * ({_sql_cum(model.curve, f'({age}) + {t1!r}')} - "
                     f"{_sql_cum(model.curve, f'({age}) + {float(lo[k])!r}')})")
    return f"(1 - exp(-({mult}) * ({' + '.join(terms)})))"


def censor_landmarks(lm: pd.DataFrame, end: str) -> pd.DataFrame:
    """Landmark rows as survival.landmarks would build them with follow-up to `end`: rows on landmarks up to `end`,
    exits moved back to `end`, and failures after `end` dropped. Lets one set of landmarks followed to the latest
    date serve every training cutoff."""
    e = pd.Timestamp(end)
    out = lm[lm.landmark <= e].copy()
    out["exit_date"] = out.exit_date.where(out.exit_date <= e, e)
    out["fail_date"] = out.fail_date.where(out.fail_date <= e)
    return out.reset_index(drop=True)

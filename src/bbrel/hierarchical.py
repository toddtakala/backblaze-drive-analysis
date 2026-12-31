"""A life model for every drive model at once: hierarchical Bayesian Weibull (Meeker, Escobar & Pascual, 2nd ed., ch. 10).

forecast.fit_life_models gives each drive model its own Weibull if it has 20 failures and clearly isn't constant, and a
constant rate if not. Here every model has a Weibull, and the models inform each other: each one's shape and level are
drawn from a distribution over models that is itself estimated. A model with many failures keeps its own answer, and one
with few is pulled toward what drives usually do.

For drive model m, at age t in years, with a_m = log shape and c_m = log of the cumulative hazard at 3 years:

    H_m(t) = exp(c_m) (t / 3)^exp(a_m),   a_m ~ N(mu_a, sd_a),   c_m ~ N(mu_c, sd_c)
    mu_a ~ N(0, 1),  mu_c ~ N(log 0.04, 2),  sd_a ~ half-N(0.5),  sd_c ~ half-N(1)

The level is set at 3 years, an age most models have reached, so that shape and level are nearly unrelated. The data
have the same form as before: each drive enters at the age it was first seen and leaves at failure or at the last day
(left-truncated, right-censored). For the likelihood they reduce to drive-years in 0.02-year age bins and the log ages
at failure, which makes one evaluation for all models take under a millisecond.

Sampling is Gibbs: a two-dimensional Metropolis step for each drive model (they are independent given the four numbers
that describe the fleet), then those four directly. Four chains; `diagnose` gives split R-hat and effective sample size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .forecast import Y, LifeModel

REF = 3.0
BIN = 0.02
PRIOR = {"mu_a": (0.0, 1.0), "mu_c": (float(np.log(0.04)), 2.0), "sd_a": 0.5, "sd_c": 1.0}


@dataclass
class Posterior:
    models: list[str]
    a: np.ndarray            # chains x draws x models
    c: np.ndarray
    fleet: np.ndarray        # chains x draws x (mu_a, mu_c, sd_a, sd_c)
    accept: float

    def flat(self, model: str) -> np.ndarray:
        """Draws of (shape, characteristic life in years) for one model."""
        k = self.models.index(model)
        shape = np.exp(self.a[:, :, k]).ravel()
        return np.column_stack([shape, REF * np.exp(-self.c[:, :, k].ravel() / shape)])


def summarize(entry, exit_, event, model) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per model: drive-years in each age bin, failures, and the sum of log(age at failure / REF)."""
    codes, names = pd.factorize(np.asarray(model), sort=True)
    e, x, d = np.asarray(entry, float), np.asarray(exit_, float), np.asarray(event, bool)
    edges = np.arange(0, np.ceil(x.max() / BIN) + 1) * BIN
    W = np.empty((len(names), len(edges) - 1))
    before = lambda v: (lambda s, cs: cs[np.searchsorted(s, edges)] + edges * (len(s) - np.searchsorted(s, edges)))(  # noqa: E731
        np.sort(v), np.r_[0, np.cumsum(np.sort(v))])               # sum of min(v, edge)
    for m in range(len(names)):
        k = codes == m
        W[m] = np.diff(before(x[k]) - before(e[k]))
    D = np.bincount(codes[d], minlength=len(names)).astype(float)
    S = np.bincount(codes[d], np.log(np.maximum(x[d], 1e-4) / REF), minlength=len(names))
    return list(names), edges, W, D, S


def log_likelihood(a, c, edges, W, D, S):
    """a, c: chains x models."""
    b = np.exp(a)
    with np.errstate(divide="ignore"):
        lt = np.log(edges / REF)
    P = np.exp(b[..., None] * lt)                                   # (t / REF)^shape at the bin edges; 0 at age 0
    H = (np.diff(P, axis=-1) * W).sum(-1) / BIN
    return D * (a + c - np.log(REF)) + (b - 1) * S - np.exp(c) * H


def fit(entry, exit_, event, model, draws: int = 1500, warmup: int = 1500, chains: int = 4, seed: int = 0) -> Posterior:
    names, edges, W, D, S = summarize(entry, exit_, event, model)
    rng = np.random.default_rng(seed)
    M = len(names)
    years = W.sum(1)
    a = rng.normal(0.1, 0.3, (chains, M))
    c = np.log((D + 0.5) / years * REF) + rng.normal(0, 0.3, (chains, M))
    mu, sd = np.stack([a.mean(1), c.mean(1)], 1), np.tile([0.4, 0.7], (chains, 1))
    m0, s0 = np.array([PRIOR["mu_a"][0], PRIOR["mu_c"][0]]), np.array([PRIOR["mu_a"][1], PRIOR["mu_c"][1]])
    half = np.array([PRIOR["sd_a"], PRIOR["sd_c"]])
    grid = np.exp(np.linspace(np.log(0.01), np.log(4), 600))
    step = np.zeros((M, 2, 2))
    scale = 1 / np.sqrt(D + 2)
    step[:, 0, 0], step[:, 1, 1] = scale, 1.5 * scale
    size = np.ones(M)
    ll = log_likelihood(a, c, edges, W, D, S)
    kept_a, kept_c, kept_f = (np.empty((chains, draws, n)) for n in (M, M, 4))
    history, moved, total = [], np.zeros(M), 0
    for i in range(warmup + draws):
        for _ in range(2):
            z = np.einsum("mij,cmj->cmi", step, rng.normal(size=(chains, M, 2))) * size[:, None]
            a1, c1 = a + z[..., 0], c + z[..., 1]
            ll1 = log_likelihood(a1, c1, edges, W, D, S)
            prior = lambda u, v: -0.5 * (((u - mu[:, :1]) / sd[:, :1]) ** 2 + ((v - mu[:, 1:]) / sd[:, 1:]) ** 2)  # noqa: E731
            ok = np.log(rng.uniform(size=(chains, M))) < ll1 + prior(a1, c1) - ll - prior(a, c)
            a, c, ll = np.where(ok, a1, a), np.where(ok, c1, c), np.where(ok, ll1, ll)
            moved += ok.mean(0)
            total += 1
        th = np.stack([a, c], -1)                                    # chains x models x 2
        prec = M / sd ** 2 + 1 / s0 ** 2
        mu = (th.sum(1) / sd ** 2 + m0 / s0 ** 2) / prec + rng.normal(size=(chains, 2)) / np.sqrt(prec)
        ss = ((th - mu[:, None]) ** 2).sum(1)
        logp = -(M - 1) * np.log(grid) - ss[..., None] / (2 * grid ** 2) - grid ** 2 / (2 * half[:, None] ** 2)   # on a log grid
        p = np.exp(logp - logp.max(-1, keepdims=True)).cumsum(-1)
        sd = grid[np.minimum((p < rng.uniform(size=(chains, 2, 1)) * p[..., -1:]).sum(-1), len(grid) - 1)]
        if i < warmup:
            history.append(th)
            if (i + 1) % 100 == 0:                                   # learn each model's step from the draws so far, then freeze
                rate = moved / total
                size *= np.exp(np.clip(rate - 0.3, -0.3, 0.3))
                if i + 1 >= 200:
                    h = np.stack(history[len(history) // 2:]).reshape(-1, M, 2)
                    for m in range(M):
                        step[m] = np.linalg.cholesky(np.cov(h[:, m].T) * 2.38 ** 2 / 2 + 1e-10 * np.eye(2))
                    if i + 1 == 200:
                        size[:] = 1
                moved, total = np.zeros(M), 0
        else:
            k = i - warmup
            kept_a[:, k], kept_c[:, k], kept_f[:, k] = a, c, np.concatenate([mu, sd], 1)
    return Posterior(names, kept_a, kept_c, kept_f, float((moved / total).mean()))


def diagnose(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split R-hat and effective sample size. x: chains x draws x quantities."""
    n = x.shape[1] // 2
    s = np.concatenate([x[:, :n], x[:, n:2 * n]])                   # each chain in two halves
    m = len(s)
    W = s.var(1, ddof=1).mean(0)
    V = (n - 1) / n * W + s.mean(1).var(0, ddof=1)
    z = s - s.mean(1, keepdims=True)
    f = np.fft.rfft(z, 2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].mean(0) / n
    rho = 1 - (W - acov) / V
    pairs = rho[0:n - 1:2] + rho[1:n:2]                             # Geyer: sums of neighbours, until one turns negative
    alive = np.cumprod(pairs > 0, axis=0)
    tau = -1 + 2 * (np.minimum.accumulate(np.where(alive, pairs, 0), axis=0)).sum(0)
    return np.sqrt(V / W), m * n / np.maximum(tau, 1 / np.log10(m * n))


@dataclass
class SharedLifeModel(LifeModel):
    """A LifeModel whose parameter draws come from the posterior, so forecast.forecast can use it unchanged."""
    posterior: np.ndarray | None = None

    def draws(self, n: int, rng) -> np.ndarray:
        return self.posterior[rng.integers(0, len(self.posterior), n)]


def life_models(hist: pd.DataFrame, seed: int = 0, **kw) -> tuple[dict[str, LifeModel], Posterior]:
    """The counterpart of forecast.fit_life_models. Drives without a trusted age keep their model's constant rate there."""
    ok = hist[hist.age_ok]
    post = fit(ok.entry_age_d / Y, ok.exit_age_d / Y, ok.event, ok.model, seed=seed, **kw)
    out = {}
    for model, g in hist.groupby("model"):
        f, dy = int(g.event.sum()), float((g.exit_age_d - g.entry_age_d).sum() / Y)
        if model in post.models:
            p = post.flat(model)
            out[model] = SharedLifeModel(model, "weibull", f, dy, beta=float(np.median(p[:, 0])), eta=float(np.median(p[:, 1])),
                                         rate=(f + 0.5) / dy, posterior=p)
        else:                                                        # no drive with a trusted age
            out[model] = LifeModel(model, "exponential", f, dy, rate=(f + 0.5) / dy)
    return out, post

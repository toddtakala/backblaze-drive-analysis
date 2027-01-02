"""Working a list of risky drives: a daily alert budget, and which alarmed drives to swap first.

`daily_list`      the n highest-scored drives of each day, as an operator would see them every morning.
`new_drive_list`  the same with one alert per drive: a drive that has been listed is not listed again.
`BayesLogit`      a logistic regression in which every drive model has its own level, drawn from a common distribution
                  whose spread is learned. A model with few drives stays near the fleet, one with many speaks for itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit


def _top(score: np.ndarray, n: int) -> np.ndarray:
    """Positions of the n highest scores, highest first; ties go to the earlier position."""
    if len(score) > n:
        cut = np.partition(score, len(score) - n)[len(score) - n]
        keep = np.flatnonzero(score >= cut)
    else:
        keep = np.arange(len(score))
    return keep[np.argsort(-score[keep], kind="stable")][:n]


def daily_list(start: np.ndarray, score: np.ndarray, n: int) -> np.ndarray:
    """Row numbers of each day's n highest scores. Rows are sorted by day; day k is rows start[k] to start[k + 1]."""
    return np.concatenate([a + _top(score[a:b], n) for a, b in zip(start[:-1], start[1:])])


def new_drive_list(start: np.ndarray, drive: np.ndarray, score: np.ndarray, n: int) -> np.ndarray:
    """Row numbers of each day's n highest-scored drives among those not listed on an earlier day."""
    listed, out = np.zeros(int(drive.max()) + 1, bool), []
    for a, b in zip(start[:-1], start[1:]):
        free = a + np.flatnonzero(~listed[drive[a:b]])
        pick = free[_top(score[free], n)]
        listed[drive[pick]] = True
        out.append(pick)
    return np.concatenate(out)


@dataclass
class BayesLogit:
    """y ~ Bernoulli(logit⁻¹(a + Xb + u[group])), u ~ N(0, tau²), tau ~ half-normal(1), b ~ N(0, 2.5²), a ~ N(0, 5²).
    For each tau on a grid the posterior is approximated by a normal at its peak (Laplace), and the grid points are
    weighted by their evidence. X is standardized here."""
    taus: np.ndarray = field(default_factory=lambda: np.array([0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7]))

    def fit(self, X: np.ndarray, group: np.ndarray, y: np.ndarray) -> "BayesLogit":
        self.mean_, self.sd_ = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
        self.levels_, code = np.unique(group, return_inverse=True)
        k, g = X.shape[1] + 1, len(self.levels_)
        A = np.hstack([np.ones((len(X), 1)), (X - self.mean_) / self.sd_, np.eye(g)[code]])
        y = y.astype(float)
        self.post_, logev = [], []
        th = np.zeros(k + g)
        for tau in self.taus:
            prec = np.r_[1 / 25, np.full(k - 1, 1 / 6.25), np.full(g, 1 / tau**2)]
            obj = lambda t: y @ (A @ t) - np.logaddexp(0, A @ t).sum() - 0.5 * prec @ t**2  # noqa: E731, B023
            for _ in range(100):
                p = expit(A @ th)
                grad = A.T @ (y - p) - prec * th
                H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(prec)
                step, f0, s = np.linalg.solve(H, grad), obj(th), 1.0
                while obj(th + s * step) < f0 - 1e-9 and s > 1e-6:
                    s /= 2
                th = th + s * step
                if np.abs(s * step).max() < 1e-8:
                    break
            p = expit(A @ th)
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(prec)
            logev.append(obj(th) + 0.5 * np.log(prec).sum() - 0.5 * np.linalg.slogdet(H)[1] - 0.5 * tau**2)
            self.post_.append((th.copy(), np.linalg.cholesky(np.linalg.inv(H))))
        w = np.exp(np.array(logev) - max(logev)) * np.gradient(self.taus)
        self.weight_, self.k_ = w / w.sum(), k
        self.tau_ = float(self.weight_ @ self.taus)
        return self

    def draws(self, X: np.ndarray, group: np.ndarray, n: int = 1000, seed: int = 0) -> np.ndarray:
        """Posterior draws of each row's probability, rows by draws. A group not seen in training gets a level of its own
        from the common distribution."""
        rng = np.random.default_rng(seed)
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mean_) / self.sd_])
        pos = {v: i for i, v in enumerate(self.levels_)}
        new = [v for v in np.unique(group) if v not in pos]
        pos |= {v: len(self.levels_) + i for i, v in enumerate(new)}
        code = np.array([pos[v] for v in group])
        out = np.empty((len(X), n), np.float32)
        for j, t in enumerate(rng.choice(len(self.taus), n, p=self.weight_)):
            m, L = self.post_[t]
            th = m + L @ rng.standard_normal(len(m))
            u = np.r_[th[self.k_:], rng.normal(0, self.taus[t], len(new))]
            out[:, j] = expit(Z @ th[: self.k_] + u[code])
        return out


def swap_saving(p: np.ndarray, failed: np.ndarray, ratio: float, new_afr: float) -> tuple[int, float]:
    """Swap the drives whose chance of failing in a year, less a new drive's, is worth more than a planned swap. Returns how
    many are swapped and what that saves against swapping none, in planned swaps."""
    s = (p - new_afr) * ratio > 1
    return int(s.sum()), float((ratio * (failed[s] - new_afr) - 1).sum())

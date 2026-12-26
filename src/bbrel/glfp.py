"""Generalized limited failure population (GLFP) model: infant mortality + wear-out, no cause of failure.

Meeker, Escobar & Pascual, Statistical Methods for Reliability Data (2nd ed.), sec. 23.1, which fits this
model to a Backblaze drive model. A proportion p of units is defective and can fail early (Weibull F1);
every unit can wear out (Weibull F2); a unit fails at the first of the two:

    G(t) = 1 - [1 - p F1(t)] [1 - F2(t)]
    g(t) = p f1(t) [1 - F2(t)] + f2(t) [1 - p F1(t)]

Likelihood for left-truncated, right-censored data (eq. 23.1):

    L = prod [g(t_i) / (1 - G(tL_i))]^d_i [(1 - G(t_i)) / (1 - G(tL_i))]^(1 - d_i)

As in the book, the Weibull scales are replaced by quantiles inside the data: the median of F1 and the
0.20 quantile of F2. The book estimates by Bayes with weakly informative priors; here it is maximum
likelihood with box bounds on the transformed parameters and multiple starts, and Wald intervals on the
transformed scale. Ages are in years.

The infant-mortality mode is identifiable only if the model's drives are observed young. A model whose
drives all entered the data at 3+ years has already lost its defective units, so its p cannot be
estimated; those models are not fitted.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

from .weibull import _hessian, fit_weibull_ltrc

Q1, Q2 = 0.50, 0.20  # quantiles used to parameterize the infant (median) and wear-out (B20) Weibulls
# bounds on theta = (log t50_1, log beta1, log t20_2, log beta2, logit p); ages in years
BOUNDS = [(np.log(3 / 365.25), np.log(2.0)),    # infant median: 3 days to 2 years
          (np.log(0.2), np.log(5.0)),           # beta1
          (np.log(0.25), np.log(50.0)),         # wear-out B20: 3 months to 50 years
          (np.log(0.5), np.log(15.0)),          # beta2
          (special.logit(1e-5), special.logit(0.5))]


def _eta(tq, beta, q):
    return tq / (-np.log1p(-q)) ** (1 / beta)


def _parts(theta, t):
    l1, lb1, l2, lb2, lp = theta
    b1, b2, p = np.exp(lb1), np.exp(lb2), special.expit(lp)
    e1, e2 = _eta(np.exp(l1), b1, Q1), _eta(np.exp(l2), b2, Q2)
    z1, z2 = (t / e1) ** b1, (t / e2) ** b2
    F1 = -np.expm1(-z1)
    logS = np.log1p(-p * F1) - z2                     # log[1 - G(t)]
    f1 = b1 / np.maximum(t, 1e-12) * z1 * np.exp(-z1)
    h2 = b2 / np.maximum(t, 1e-12) * z2               # wear-out hazard
    # g = S * [p f1 / (1 - p F1) + h2]
    log_g = logS + np.log(p * f1 / (1 - p * F1) + h2 + 1e-300)
    return logS, log_g


def negll(theta, e, x, d):
    logS_x, log_g_x = _parts(theta, x)
    logS_e, _ = _parts(theta, np.maximum(e, 1e-9))
    return -(np.where(d, log_g_x, logS_x) - np.where(e > 0, logS_e, 0.0)).sum()


@dataclass
class GLFPFit:
    theta: np.ndarray
    cov: np.ndarray
    loglik: float
    n: int
    failures: int
    weibull_loglik: float
    weibull_beta: float
    at_bound: list

    def _ci(self, k, fn=np.exp):
        se = np.sqrt(self.cov[k, k]) if np.isfinite(self.cov[k, k]) and self.cov[k, k] > 0 else np.nan
        z = stats.norm.ppf(0.975)
        return fn(self.theta[k]), fn(self.theta[k] - z * se), fn(self.theta[k] + z * se)

    def summary(self) -> dict:
        p, p_lo, p_hi = self._ci(4, special.expit)
        t1, t1_lo, t1_hi = self._ci(0)
        b1, b1_lo, b1_hi = self._ci(1)
        t2, t2_lo, t2_hi = self._ci(2)
        b2, b2_lo, b2_hi = self._ci(3)
        aic_glfp, aic_wb = 2 * 5 - 2 * self.loglik, 2 * 2 - 2 * self.weibull_loglik
        identified = (not self.at_bound) and np.isfinite(p_lo) and (p_hi / max(p_lo, 1e-12) < 20)
        return dict(n=self.n, failures=self.failures,
                    p_defective=p, p_lo=p_lo, p_hi=p_hi,
                    infant_median_d=365.25 * t1, infant_median_lo_d=365.25 * t1_lo, infant_median_hi_d=365.25 * t1_hi,
                    beta1=b1, beta1_lo=b1_lo, beta1_hi=b1_hi,
                    wearout_b20_y=t2, wearout_b20_lo_y=t2_lo, wearout_b20_hi_y=t2_hi,
                    beta2=b2, beta2_lo=b2_lo, beta2_hi=b2_hi,
                    loglik=self.loglik, weibull_loglik=self.weibull_loglik, weibull_beta=self.weibull_beta,
                    lr_stat=2 * (self.loglik - self.weibull_loglik),
                    delta_aic=aic_wb - aic_glfp,   # > 0 favors GLFP
                    at_bound=",".join(self.at_bound), identified=bool(identified))

    def cdf(self, t):
        logS, _ = _parts(self.theta, np.asarray(t, dtype=float))
        return -np.expm1(logS)

    def cdf_conditional(self, t, t0):
        """F(t | survived to t0), for plotting against a product-limit estimate that starts at t0."""
        logS, _ = _parts(self.theta, np.asarray(t, dtype=float))
        logS0, _ = _parts(self.theta, np.array([t0], dtype=float))
        return -np.expm1(logS - logS0[0])


NAMES = ["infant_median", "beta1", "wearout_b20", "beta2", "p"]


def fit_glfp(entry, exit_, event, starts: int = 12, seed: int = 0) -> GLFPFit:
    e, x, d = (np.asarray(entry, float), np.asarray(exit_, float), np.asarray(event, bool))
    wb = fit_weibull_ltrc(e, x, d)
    rng = np.random.default_rng(seed)
    lo, hi = np.array(BOUNDS).T
    best = None
    # deterministic start: few defectives failing in months, wear-out at the single-Weibull B20
    b20 = float(np.clip(wb.eta * (-np.log(0.8)) ** (1 / max(wb.beta, 0.5)), 0.5, 40))
    x0s = [np.array([np.log(0.15), 0.0, np.log(b20), np.log(max(wb.beta, 1.5)), special.logit(0.01)])]
    x0s += [lo + rng.random(5) * (hi - lo) for _ in range(starts)]
    for x0 in x0s:
        r = optimize.minimize(negll, np.clip(x0, lo, hi), args=(e, x, d), method="L-BFGS-B",
                              bounds=BOUNDS, options={"maxiter": 2000})
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    th = best.x
    at_bound = [NAMES[k] for k in range(5) if min(th[k] - lo[k], hi[k] - th[k]) < 1e-3]
    H = _hessian(lambda t: negll(t, e, x, d), th)
    try:
        cov = np.linalg.inv(H)
        if not np.all(np.isfinite(np.diag(cov))) or np.any(np.diag(cov) <= 0):
            cov = np.full((5, 5), np.nan)
    except np.linalg.LinAlgError:
        cov = np.full((5, 5), np.nan)
    return GLFPFit(theta=th, cov=cov, loglik=-best.fun, n=len(x), failures=int(d.sum()),
                   weibull_loglik=wb.loglik,
                   weibull_beta=wb.beta, at_bound=at_bound)

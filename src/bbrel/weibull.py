"""Two-parameter Weibull MLE for left-truncated, right-censored (LTRC) life data.

Why LTRC: Backblaze publishes a snapshot. A drive first seen in the study window at age e
was only observable *because it survived to e* (left truncation), and most drives are
still running at the end of the window (right censoring). Ignoring truncation biases the fit
toward long lives; ignoring censoring biases it toward short lives.

Log-likelihood for drive i with entry e_i, exit x_i, failure indicator d_i:

    l_i = d_i * log f(x_i) + (1 - d_i) * log S(x_i) - log S(e_i)
        = d_i [log b - log n + (b - 1) log(x_i / n)] - (x_i / n)^b + (e_i / n)^b

Confidence bounds: beta gets a profile-likelihood interval, which inverts the same
likelihood-ratio test used to classify the bathtub regime, so the interval excludes 1 exactly
when the test rejects beta == 1. With a narrow age window the likelihood in beta is flat and
skewed, and a Wald (Fisher-matrix) interval can exclude 1 while the LR test does not.
eta and B-lives use Fisher-matrix bounds (observed information on the log scale, delta
method), the approach of commercial tools (Weibull++, reliability's Fit_Weibull_2P).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import optimize, special, stats

Z95 = stats.norm.ppf(0.975)
BETA_MIN, BETA_MAX = 0.1, 15.0


@dataclass
class WeibullFit:
    beta: float
    eta: float              # years
    beta_lo: float
    beta_hi: float
    eta_lo: float
    eta_hi: float
    loglik: float
    n: int
    failures: int
    cov_log: np.ndarray     # covariance of (log beta, log eta)
    lr_p_exponential: float  # LR test H0: beta == 1 (constant hazard)
    identified: bool = True  # False -> shape not estimable from this age window

    def b_life(self, p: float = 0.10, conf: float = 0.95) -> tuple[float, float, float]:
        """Age by which a fraction p of drives fail: n * (-ln(1-p))^(1/b), with delta-method CI."""
        k = np.log(-np.log1p(-p))
        log_b = np.log(self.eta) + k / self.beta
        grad = np.array([-k / self.beta, 1.0])  # d/d(log beta), d/d(log eta)
        se = float(np.sqrt(grad @ self.cov_log @ grad))
        z = stats.norm.ppf(0.5 + conf / 2)
        return float(np.exp(log_b)), float(np.exp(log_b - z * se)), float(np.exp(log_b + z * se))

    def reliability(self, t):
        return np.exp(-(np.asarray(t) / self.eta) ** self.beta)

    def hazard(self, t):
        t = np.asarray(t, dtype=float)
        return self.beta / self.eta * (t / self.eta) ** (self.beta - 1)

    def mttf(self) -> float:
        return float(self.eta * special.gamma(1 + 1 / self.beta))

    def conditional_reliability(self, age: float, mission: float) -> float:
        """P(survive another `mission` years | alive at `age`)."""
        return float(self.reliability(age + mission) / self.reliability(age))

    def summary(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "cov_log"}
        b10, b10_lo, b10_hi = self.b_life(0.10)
        b1, b1_lo, b1_hi = self.b_life(0.01)
        d.update(b10=b10, b10_lo=b10_lo, b10_hi=b10_hi, b1=b1, b1_lo=b1_lo, b1_hi=b1_hi,
                 mttf=self.mttf(), regime=regime(self))
        return d


def regime(fit: WeibullFit, alpha: float = 0.05) -> str:
    """Bathtub-region label. Uses the likelihood-ratio test of beta == 1, which is more accurate
    than the Wald (Fisher-matrix) interval at these failure counts; direction from beta."""
    if not fit.identified:
        return "shape not identifiable (narrow age window)"
    if fit.lr_p_exponential >= alpha:
        return "random / constant hazard"
    return "wear-out (increasing hazard)" if fit.beta > 1 else "infant mortality (decreasing hazard)"


def _negll(theta, e, x, d):
    log_b, log_n = theta
    b, n = np.exp(log_b), np.exp(log_n)
    zx = x / n
    ze = e / n
    ll = d * (log_b - log_n + (b - 1) * np.log(zx)) - zx**b + ze**b
    return -ll.sum()


def _negll_exponential(log_n, e, x, d):
    n = np.exp(log_n)
    return -(d * -log_n - x / n + e / n).sum()


def _hessian(f, theta, h=1e-4):
    k = len(theta)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(theta + ei + ej) - f(theta + ei - ej) - f(theta - ei + ej) + f(theta - ei - ej)) / (4 * h * h)
    return H


def fit_weibull_ltrc(entry, exit_, event) -> WeibullFit:
    """Fit a 2P Weibull to LTRC data. Ages in years. entry may be 0 (no truncation)."""
    e = np.asarray(entry, dtype=float)
    x = np.asarray(exit_, dtype=float)
    d = np.asarray(event, dtype=float)
    if (x <= e).any():
        raise ValueError("exit must exceed entry for every unit")
    if d.sum() < 2:
        raise ValueError("need at least 2 failures")

    f = lambda th: _negll(th, e, x, d)  # noqa: E731
    # Bounded multistart. With a narrow age window the likelihood has a near-flat ridge that
    # runs to beta -> 0, eta -> 0; the bound stops the drift and we flag the fit instead.
    bounds = [(np.log(BETA_MIN), np.log(BETA_MAX)), (-3.0, 12.0)]
    best = None
    for b0 in (0.5, 1.0, 2.0, 5.0):
        n0 = np.log((x - e).sum() / d.sum()) / b0 if b0 >= 1 else np.log((x - e).sum() / d.sum())
        r = optimize.minimize(f, [np.log(b0), np.clip(n0, -2.9, 11.9)], method="L-BFGS-B",
                              bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r
    res = best
    theta = res.x
    at_bound = any(abs(theta[i] - bounds[i][j]) < 1e-3 for i in range(2) for j in range(2))
    try:
        cov = np.linalg.inv(_hessian(f, theta))
        pd_ok = bool(np.all(np.linalg.eigvalsh(cov) > 0))
    except np.linalg.LinAlgError:
        cov, pd_ok = np.full((2, 2), np.nan), False
    identified = pd_ok and not at_bound
    se = np.sqrt(np.diag(cov)) if identified else np.array([np.nan, np.nan])
    if not identified:
        cov = np.full((2, 2), np.nan)

    if identified:
        beta_lo, beta_hi = _profile_ci_beta(f, theta, res.fun, bounds)
    else:
        beta_lo = beta_hi = np.nan

    exp_res = optimize.minimize_scalar(lambda ln: _negll_exponential(ln, e, x, d),
                                       bounds=(-5, 15), method="bounded")
    lr = 2 * (exp_res.fun - res.fun)
    p_lr = float(stats.chi2.sf(max(lr, 0.0), df=1))

    b, n = np.exp(theta)
    return WeibullFit(
        beta=float(b), eta=float(n),
        beta_lo=float(beta_lo), beta_hi=float(beta_hi),
        eta_lo=float(np.exp(theta[1] - Z95 * se[1])), eta_hi=float(np.exp(theta[1] + Z95 * se[1])),
        loglik=float(-res.fun), n=len(x), failures=int(d.sum()), cov_log=cov, lr_p_exponential=p_lr,
        identified=identified,
    )


def _profile_ci_beta(f, theta, fmin, bounds, conf: float = 0.95):
    """Profile-likelihood interval for beta: {beta : min_eta negll(beta, eta) <= fmin + chi2_1/2}.
    An end that does not cross before the search bound is reported at the bound (open interval)."""
    cut = fmin + stats.chi2.ppf(conf, 1) / 2

    def prof(log_b):
        r = optimize.minimize_scalar(lambda ln: f(np.array([log_b, ln])), bounds=bounds[1],
                                     method="bounded", options={"xatol": 1e-8})
        return r.fun - cut

    ends = []
    for edge in (bounds[0][0], bounds[0][1]):
        if prof(edge) <= 0:
            ends.append(np.exp(edge))
        else:
            ends.append(np.exp(optimize.brentq(prof, min(theta[0], edge), max(theta[0], edge), xtol=1e-8)))
    return ends[0], ends[1]


def retruncate(entry, exit_, event, min_at_risk: int = 100, min_share: float = 0.01):
    """Condition the sample on survival to a0, the youngest age with an adequate risk set.

    Under left truncation a lone young unit (e.g. a replacement drive among 6-year-old peers)
    sits in a risk set of ~1; if it fails, the MLE reads that as an enormous early hazard and
    collapses beta toward 0. Re-truncating at a0 -- drop units that exit before a0, raise the
    other entries to max(entry, a0) -- is exact conditional likelihood, not an approximation.
    Returns (entry, exit, event, a0, n_dropped).
    """
    e = np.asarray(entry, dtype=float)
    x = np.asarray(exit_, dtype=float)
    d = np.asarray(event, dtype=bool)
    need = max(min_at_risk, int(min_share * len(e)))
    grid = np.sort(np.unique(np.r_[e, x]))
    es, xs = np.sort(e), np.sort(x)
    at_risk = np.searchsorted(es, grid, side="right") - np.searchsorted(xs, grid, side="right")
    a0 = float(grid[np.argmax(at_risk >= need)])
    keep = x > a0
    return np.maximum(e[keep], a0), x[keep], d[keep], a0, int((~keep).sum())


def ltrc_product_limit(entry, exit_, event, min_at_risk: int = 200):
    """Kaplan-Meier (product-limit) estimator for left-truncated, right-censored data.

    Risk set at age t = units with entry < t <= exit. Under heavy truncation the risk set at
    young ages is tiny and one early failure drives S(t) to ~0 (lifelines raises on this), so the
    estimate starts at t0 = the youngest failure age whose risk set is >= `min_at_risk`, and
    returns S(t) / S(t0), i.e. survival conditional on reaching t0.

    Returns (failure ages, conditional survival, at-risk counts, t0).
    """
    e = np.asarray(entry, dtype=float)
    x = np.asarray(exit_, dtype=float)
    d = np.asarray(event, dtype=bool)
    t, deaths = np.unique(x[d], return_counts=True)
    es, xs = np.sort(e), np.sort(x)
    at_risk = np.searchsorted(es, t, side="left") - np.searchsorted(xs, t, side="left")
    ok = at_risk >= min_at_risk
    if not ok.any():
        raise ValueError("risk set never reaches min_at_risk")
    first = ok.argmax()
    t, deaths, at_risk = t[first:], deaths[first:], at_risk[first:]
    # once the risk set thins out again in the tail, stop
    keep = at_risk >= min_at_risk
    t, deaths, at_risk = t[keep], deaths[keep], at_risk[keep]
    s = np.cumprod(1 - deaths / at_risk)
    t0 = float(t[0]) if len(t) else np.nan
    # S just before t0 is 1 (conditional); t0's own deaths are included in s[0]
    return t, s, at_risk, t0


def probability_plot_points(entry, exit_, event, min_at_risk: int = 200):
    """Points for a Weibull probability plot: failure ages and conditional unreliability F(t | t0)."""
    t, s, _, t0 = ltrc_product_limit(entry, exit_, event, min_at_risk)
    F = 1 - s
    keep = F > 0
    # condition on surviving to just before t0, so the fitted curve is R(t)/R(t0-)
    return t[keep], F[keep], t0

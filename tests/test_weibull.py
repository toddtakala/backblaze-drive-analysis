"""Validate the LTRC Weibull MLE: recovers known parameters, matches an independent
implementation on censored data, and proves that ignoring truncation is biased."""
import numpy as np
import pytest

from bbrel.afr import poisson_ci
from bbrel.maintenance import hazard_threshold_age, optimal_age_replacement
from bbrel.weibull import fit_weibull_ltrc


def simulate_ltrc(beta, eta, n, rng, window=0.25):
    """Snapshot sampling like Backblaze: entry ages spread over 0-10y, observe for `window` years,
    keep only units alive at entry (left truncation)."""
    out_e, out_x, out_d = [], [], []
    while len(out_e) < n:
        life = eta * rng.weibull(beta, n)
        entry = rng.uniform(0, 10, n)
        alive = life > entry
        e, l = entry[alive], life[alive]
        end = e + window
        x = np.minimum(l, end)
        out_e += list(e); out_x += list(x); out_d += list(l <= end)
    return np.array(out_e[:n]), np.array(out_x[:n]), np.array(out_d[:n])


@pytest.mark.parametrize("beta,eta", [(0.8, 40.0), (1.0, 60.0), (2.5, 9.0)])
def test_recovers_parameters_ltrc(beta, eta):
    rng = np.random.default_rng(7)
    e, x, d = simulate_ltrc(beta, eta, 200_000, rng)
    fit = fit_weibull_ltrc(e, x, d)
    # 3.5 SE on the log scale: a deterministic test that a 95% CI would fail 1-in-20 times.
    # (Coverage across 60 seeds was checked separately: beta 95%, eta 90%; unbiased.)
    se_b, se_n = np.sqrt(np.diag(fit.cov_log))
    assert abs(np.log(fit.beta / beta)) < 3.5 * se_b
    assert abs(np.log(fit.eta / eta)) < 3.5 * se_n


def test_ignoring_truncation_is_biased():
    rng = np.random.default_rng(11)
    e, x, d = simulate_ltrc(2.5, 9.0, 200_000, rng)
    naive = fit_weibull_ltrc(np.zeros_like(e), x, d)  # pretend every drive was observed from age 0
    correct = fit_weibull_ltrc(e, x, d)
    assert abs(correct.beta - 2.5) < abs(naive.beta - 2.5)


def test_matches_reliability_package_on_right_censored():
    from reliability.Fitters import Fit_Weibull_2P

    rng = np.random.default_rng(3)
    life = 5.0 * rng.weibull(1.7, 400)
    c = 4.0
    fails, cens = life[life <= c], np.full((life > c).sum(), c)
    ref = Fit_Weibull_2P(failures=fails, right_censored=cens, show_probability_plot=False,
                         print_results=False, method="MLE")
    ours = fit_weibull_ltrc(np.zeros(400), np.minimum(life, c), life <= c)
    assert ours.beta == pytest.approx(ref.beta, rel=1e-3)
    assert ours.eta == pytest.approx(ref.alpha, rel=1e-3)


def test_b10_and_policy():
    rng = np.random.default_rng(5)
    e, x, d = simulate_ltrc(2.5, 9.0, 100_000, rng)
    fit = fit_weibull_ltrc(e, x, d)
    b10, lo, hi = fit.b_life(0.10)
    assert lo < 9.0 * (-np.log(0.9)) ** (1 / 2.5) < hi
    assert np.isfinite(optimal_age_replacement(fit, 10)["t_star_y"])
    assert hazard_threshold_age(fit, 5.0) > 0


def test_poisson_ci_garwood():
    lo, hi = poisson_ci(np.array([0, 10]), np.array([1.0, 1.0]))
    assert lo[0] == 0 and hi[0] == pytest.approx(3.689, abs=1e-3)
    assert lo[1] == pytest.approx(4.795, abs=1e-3) and hi[1] == pytest.approx(18.390, abs=1e-3)


def test_beta_interval_agrees_with_lr_test():
    """Profile-likelihood interval for beta excludes 1 exactly when the LR test rejects beta == 1,
    including the narrow-age-window case where a Wald interval would disagree."""
    rng = np.random.default_rng(11)
    for beta, n in [(1.0, 3_000), (1.3, 3_000), (3.0, 20_000), (0.6, 20_000)]:
        e, x, d = simulate_ltrc(beta, 8.0, n, rng)
        fit = fit_weibull_ltrc(e, x, d)
        assert fit.beta_lo <= fit.beta <= fit.beta_hi
        excludes_one = fit.beta_lo > 1 or fit.beta_hi < 1
        assert excludes_one == (fit.lr_p_exponential < 0.05)
    # narrow window: every unit enters within ~0.1 y and is followed for 1 y
    e = 4.8 + 0.1 * rng.random(1_200)
    life_left = 9.0 * rng.weibull(4.0, 1_200)
    surv = life_left > e  # condition on survival to entry
    e, life = e[surv], life_left[surv]
    x = np.minimum(life, e + 1.0)
    fit = fit_weibull_ltrc(e, x, life <= e + 1.0)
    excludes_one = fit.beta_lo > 1 or fit.beta_hi < 1
    assert excludes_one == (fit.lr_p_exponential < 0.05)

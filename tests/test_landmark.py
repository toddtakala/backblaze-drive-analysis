import numpy as np
import pandas as pd
import pytest

from bbrel import landmark as lmk
from bbrel import survival as sv


def _lm(fail_off, exit_off, age=365.0, model="M"):
    """Landmark rows on 2025-01-01 failing (or leaving) `fail_off` / `exit_off` days later, as bbrel.survival
    writes them: a drive seen through the end of day L + k leaves at offset k + 1."""
    L = pd.Timestamp("2025-01-01")
    n = len(exit_off)
    df = pd.DataFrame({"serial_number": [f"s{i}" for i in range(n)], "model": model, "landmark": L,
                       "age": age, "exit_date": L + pd.to_timedelta(np.asarray(exit_off) - 1, "D")})
    df["fail_date"] = [L + pd.Timedelta(days=f - 1) if f == f else pd.NaT for f in fail_off]
    for c in sv.COVARIATES:
        df[c] = 0.0
    return df


def test_window_matches_outcome_and_censors_at_the_window():
    lm = _lm([5, np.nan, 120, np.nan], [5, 40, 120, 200])
    t, e = lmk.window(lm, 97)
    assert t.tolist() == [5, 40, 97, 97]
    assert e.tolist() == [True, False, False, False]
    in_set, failed = sv.outcome(lm, 90, 0)
    assert failed.tolist() == [True, False, False, False]


def test_features_carry_the_weibull_hazard_over_the_window():
    weib = {"M": (2.0, 1000.0)}
    X = lmk.features(_lm([np.nan], [200], age=500.0), weib, w=97)
    want = ((597 / 1000) ** 2 - (500 / 1000) ** 2)
    assert X.log_base_hazard.iloc[0] == pytest.approx(np.log(want))
    assert X.log_age_years.iloc[0] == pytest.approx(np.log(500 / 365.25))
    assert lmk.features(_lm([np.nan], [200], model="other"), weib).log_base_hazard.isna().all()


def test_sample_keeps_every_event_and_reweights_the_rest():
    e = np.zeros(100_000, bool)
    e[:500] = True
    idx, wt = lmk.sample(e, 0.1, seed=0)
    assert e[idx].sum() == 500
    assert wt[e[idx]].tolist() == [1.0] * 500
    assert wt.sum() == pytest.approx(100_000, rel=0.02)


def test_breslow_grid_recovers_a_constant_hazard_and_a_hazard_ratio():
    rng = np.random.default_rng(0)
    n = 200_000
    x = rng.integers(0, 2, n).astype(float)
    T = np.ceil(rng.exponential(1 / (0.002 * np.exp(np.log(3) * x))))
    cens = rng.integers(1, 98, n)
    time = np.minimum(np.minimum(T, cens), 97)
    event = (T <= cens) & (T <= 97)
    H0 = lmk.breslow_grid(time, event, np.log(3) * x, w=97)
    assert H0[0] == 0
    assert H0[97] == pytest.approx(0.002 * 97, rel=0.05)
    # weighting half of the non-events by 2 after dropping the other half leaves the estimate unbiased
    idx, wt = lmk.sample(event, 0.5, seed=1)
    Hw = lmk.breslow_grid(time[idx], event[idx], np.log(3) * x[idx], wt, w=97)
    assert Hw[97] == pytest.approx(H0[97], rel=0.05)


def test_interval_conditions_on_surviving_the_skipped_days():
    H = lambda off: 0.01 * np.asarray(off, float) * np.ones(3)
    p, e = lmk.interval(H, 7, 30, np.array([7, 20, 37]))
    assert p == pytest.approx(1 - np.exp(-0.3))
    assert e.tolist() == pytest.approx([0.0, 0.13, 0.30])


def _sim(n, seed, w=97):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.integers(0, 2, n), rng.normal(size=n)]).astype(float)
    T = np.ceil(rng.exponential(1 / (0.002 * np.exp(X @ np.array([np.log(3), -0.5])))))
    cens = rng.integers(1, w + 1, n)
    return np.minimum(np.minimum(T, cens), w), (T <= cens) & (T <= w), X


def test_fit_cox_recovers_the_hazard_ratios_and_their_spread():
    t, e, X = _sim(100_000, 0)
    g, cov = lmk.fit_cox(t, e, X)
    se = np.sqrt(np.diag(cov))
    assert np.abs(g - [np.log(3), -0.5]).max() < 3 * se.max()
    # one row per cluster: the sandwich is close to the model-based variance
    _, cov_c = lmk.fit_cox(t, e, X, cluster=np.arange(len(t)))
    assert np.sqrt(np.diag(cov_c)) == pytest.approx(se, rel=0.1)
    # the same rows twice in one cluster each: the estimate is unchanged and the clustered spread is the same
    g2, cov2 = lmk.fit_cox(np.r_[t, t], np.r_[e, e], np.r_[X, X],
                           cluster=np.r_[np.arange(len(t)), np.arange(len(t))])
    assert g2 == pytest.approx(g, abs=1e-6)
    assert np.sqrt(np.diag(cov2)) == pytest.approx(np.sqrt(np.diag(cov_c)), rel=0.05)


def test_fit_cox_matches_lifelines_when_ties_are_rare():
    from lifelines import CoxPHFitter
    t, e, X = _sim(3000, 1, w=20_000)
    g, cov = lmk.fit_cox(t, e, X, w=20_000, penalizer=0.0)
    df = pd.DataFrame(X, columns=["a", "b"]).assign(T=t, E=e.astype(int))
    ref = CoxPHFitter().fit(df, "T", "E")
    assert g == pytest.approx(ref.params_.to_numpy(), abs=5e-3)        # Breslow here, Efron in lifelines
    assert np.sqrt(np.diag(cov)) == pytest.approx(ref.standard_errors_.to_numpy(), rel=0.01)

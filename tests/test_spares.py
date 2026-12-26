import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bbrel import spares


def _mat(a):
    return pd.DataFrame(a, index=pd.RangeIndex(len(a), name="week"))


def test_dispersion_is_one_for_poisson_and_matches_negative_binomial():
    rng = np.random.default_rng(0)
    e = _mat(np.full((400, 30), 1000.0))
    pois = _mat(rng.poisson(8.0, (400, 30)))
    assert spares.dispersion_at(pois, e, 1) == pytest.approx(1.0, abs=0.06)
    assert spares.dispersion_at(pois, e, 4) == pytest.approx(1.0, abs=0.12)
    nb = _mat(stats.nbinom(8.0 / 2.0, 1 / 3.0).rvs((400, 30), random_state=rng))      # variance 3x the mean
    assert spares.dispersion_at(nb, e, 1) == pytest.approx(3.0, rel=0.06)
    # independent weeks: the ratio does not grow with the window
    assert spares.dispersion_at(nb, e, 4) == pytest.approx(3.0, rel=0.12)


def test_dispersion_grows_with_window_when_weeks_are_correlated_and_ignores_fleet_growth():
    rng = np.random.default_rng(1)
    level = np.repeat(rng.gamma(4.0, 0.25, (100, 30)), 4, axis=0)          # a shared level for 4 weeks at a time
    f = _mat(rng.poisson(10.0 * level))
    e = _mat(np.full(f.shape, 1000.0))
    assert spares.dispersion_at(f, e, 4) > 1.8 * spares.dispersion_at(f, e, 1)
    # a pool that doubles in size is not overdispersed once exposure is accounted for
    n = np.linspace(1000, 2000, 400)[:, None] * np.ones((1, 30))
    g = _mat(rng.poisson(0.008 * n))
    assert spares.dispersion_at(g, _mat(n), 4) == pytest.approx(1.0, abs=0.12)
    assert spares.dispersion_at(g, _mat(np.full(n.shape, 1500.0)), 8) > 1.3


def test_stock_level_quantile_and_moments():
    d = spares.demand_dist(50.0, 4.0)
    assert d.mean() == pytest.approx(50.0) and d.var() == pytest.approx(200.0)
    assert spares.demand_dist(50.0, 1.0).var() == pytest.approx(50.0)
    for phi in (1.0, 4.0):
        s = int(spares.stock_level(50.0, phi, 0.95)[0])
        dist = spares.demand_dist(50.0, phi)
        assert dist.cdf(s) >= 0.95 > dist.cdf(s - 1)
    assert spares.stock_level(50.0, 4.0, 0.95)[0] > spares.stock_level(50.0, 1.0, 0.95)[0]
    assert list(spares.stock_level([0.0, 3.0], 1.0, 0.95)) == [0, 6]


def test_expected_short_matches_simulation():
    rng = np.random.default_rng(2)
    x = stats.nbinom(20.0 / 2.0, 1 / 3.0).rvs(400000, random_state=rng)
    assert spares.expected_short(20.0, 3.0, 30) == pytest.approx(np.maximum(x - 30, 0).mean(), rel=0.03)
    assert spares.expected_short(20.0, 3.0, 0) == pytest.approx(20.0)


def test_backtest_hits_target_for_matching_demand_and_excludes_weeks():
    rng = np.random.default_rng(3)
    test = _mat(stats.nbinom(6.0 / 2.0, 1 / 3.0).rvs((3000, 20), random_state=rng))
    mu = pd.Series(6.0, index=test.columns)
    r = spares.backtest(mu, test, 4, 0.95, 3.0)
    assert r["stockout_share"] == pytest.approx(0.05, abs=0.012) and r["stockout_share"] <= 0.05
    assert spares.backtest(mu, test, 4, 0.95, 1.0)["stockout_share"] > 0.12       # Poisson stock is short
    # a shock in weeks 10-11 makes every window that contains them short; excluding them removes those windows
    shock = test.iloc[:40].copy()
    shock.iloc[10:12] += 500
    full = spares.backtest(mu, shock, 4, 0.95, 3.0)
    ex = spares.backtest(mu, shock, 4, 0.95, 3.0, exclude_weeks=[10, 11])
    assert full["windows"] == 37 and ex["windows"] == 32
    assert full["windows_with_any_short"] > 0.13 and ex["stockout_share"] < 0.1


def test_pool_matrix_pools_models():
    w = pd.DataFrame({"model": ["a", "b", "a", "b"], "week": [0, 0, 1, 1], "failures": [1, 2, 3, 4],
                      "drives": [10, 20, 10, 20]})
    assert spares.pool_matrix(w).shape == (2, 2)
    f = spares.pool_matrix(w, {"a": "x", "b": "x"})
    assert list(f["x"]) == [3, 7]
    assert list(spares.pool_matrix(w, {"a": "x", "b": "x"}, "drives")["x"]) == [30, 30]

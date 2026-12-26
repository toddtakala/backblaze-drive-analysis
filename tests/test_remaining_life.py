import numpy as np
import pytest

from bbrel import remaining_life as rl

Y = rl.YEAR


def _curve(rates_per_year=(0.02, 0.01, 0.03), edges_y=(0, 1, 3), mult=None):
    return rl.AgeCurve(np.asarray(edges_y, float) * Y, np.asarray(rates_per_year) / Y, mult or {})


def test_age_curve_integrates_piecewise_and_extends_the_last_bin():
    c = _curve()
    a = np.array([0, 0.5, 1, 2, 3, 5]) * Y
    expect = [0, 0.01, 0.02, 0.03, 0.04, 0.10]
    assert c.cum(a) == pytest.approx(expect)
    c2 = _curve(mult={"A": 2.0})
    assert c2.cumhaz(np.array(["A", "B"]), np.zeros(2), np.full(2, Y)) == pytest.approx([0.04, 0.02])


def test_fit_age_curve_recovers_rates_and_model_scales():
    rng = np.random.default_rng(0)
    true = _curve(rates_per_year=(0.3, 0.1, 0.4), mult={"A": 1.0, "B": 2.0})
    n = 60_000
    model = np.where(rng.random(n) < 0.5, "A", "B")
    a0 = rng.uniform(0, 4, n) * Y
    a1 = a0 + rng.uniform(0.5, 2, n) * Y
    # failure age by inverting the cumulative hazard from a0
    e = rng.exponential(size=n)
    target = true.cum(a0) + e / true.m(model)
    grid = np.linspace(0, 8 * Y, 20_001)
    t_fail = np.interp(target, true.cum(grid), grid)
    failed = t_fail < a1
    a1 = np.where(failed, t_fail, a1)
    c, table = rl.fit_age_curve(model, a0, a1, failed, edges_y=(0, 1, 3), shrink=0.0)
    ratio = c.mult["B"] / c.mult["A"]
    assert ratio == pytest.approx(2.0, rel=0.06)
    scaled = c.rates * c.mult["A"] * Y
    assert scaled == pytest.approx([0.3, 0.1, 0.4], rel=0.08)
    assert table.failures.sum() == failed.sum()


def test_shrinkage_pulls_a_model_with_no_failures_toward_the_fleet():
    model = np.array(["A"] * 1000 + ["B"] * 10)
    a0, a1 = np.zeros(1010), np.full(1010, Y)
    failed = np.r_[np.arange(1000) < 100, np.zeros(10, bool)]
    c, _ = rl.fit_age_curve(model, a0, a1, failed, edges_y=(0,), shrink=20.0)
    assert 0.5 < c.mult["B"] / c.mult["A"] < 1.0


def test_band_offsets_split_the_follow_up():
    c = _curve(rates_per_year=(0.36525, 0.36525, 0.36525))
    off = rl.band_offsets(c, np.array(["A"]), np.array([100.0]), np.array([200.0]), bands=(0, 30, 90, 365))
    assert off[0] == pytest.approx(np.array([30, 60, 110, 0]) * 0.001)
    ev = rl.band_events(np.array([30.0, 31.0, 200.0, 50.0]), np.array([True, True, True, False]), bands=(0, 30, 90))
    assert ev.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]


def test_fit_bands_recovers_fading_effects():
    rng = np.random.default_rng(1)
    n = 200_000
    x = (rng.random(n) < 0.1).astype(float)[:, None]
    bands = (0, 100, 300)
    coef = np.array([[0.0, 2.0], [0.2, 1.0], [-0.1, 0.0]])
    c = _curve(rates_per_year=(0.5, 0.5, 0.5))
    model = np.array(["A"] * n)
    m = rl.RemainingLife(c, coef, bands)
    age = np.zeros(n)
    # simulate by inversion on a fine grid of t
    grid = np.linspace(0, 1000, 2001)
    Hx1 = np.array([m.cumhaz(model[:1], age[:1], np.ones((1, 1)), t)[0] for t in grid])
    Hx0 = np.array([m.cumhaz(model[:1], age[:1], np.zeros((1, 1)), t)[0] for t in grid])
    e = rng.exponential(size=n)
    t_fail = np.where(x[:, 0] == 1, np.interp(e, Hx1, grid, right=np.inf), np.interp(e, Hx0, grid, right=np.inf))
    cens = rng.uniform(50, 900, n)
    time = np.minimum(t_fail, cens)
    event = t_fail <= cens
    off = rl.band_offsets(c, model, age, time, bands)
    ev = rl.band_events(time, event, bands)
    est, _ = rl.fit_bands(off, ev, x, ridge=0.0)
    assert est[:, 1] == pytest.approx(coef[:, 1], abs=0.12)
    assert est[:, 0] == pytest.approx(coef[:, 0], abs=0.12)


def test_quantile_inverts_the_cumulative_hazard():
    rate = np.array([0.001, 0.01])
    t = rl.quantile(lambda tt: rate * tt, 2, 0.5)
    assert t == pytest.approx(np.log(2) / rate, rel=1e-6)
    assert np.isinf(rl.quantile(lambda tt: rate * tt, 2, 0.999, t_max=100)).all()


def test_km_pit_is_uniform_for_the_true_model_under_censoring():
    rng = np.random.default_rng(2)
    n = 100_000
    lam = rng.choice([0.001, 0.01, 0.05], n)
    t = rng.exponential(1 / lam)
    c = rng.uniform(0, 200, n)
    event = t <= c
    u = 1 - np.exp(-lam * np.minimum(t, c))
    grid = np.array([0.05, 0.1, 0.3, 0.5])
    F = rl.km_pit(u, event, grid)
    assert F == pytest.approx(grid, abs=0.015)
    # a model that halves every hazard puts too many failures below each quantile
    u_bad = 1 - np.exp(-0.5 * lam * np.minimum(t, c))
    assert (rl.km_pit(u_bad, event, grid) > grid + 0.02).all()
    assert np.isnan(rl.km_pit(u, event, np.array([0.999999]), min_at_risk=10)).all()


def test_age_bins_without_enough_failures_carry_the_last_estimated_rate():
    rng = np.random.default_rng(3)
    n = 20_000
    a0 = rng.uniform(0, 1.5, n) * Y
    a1 = a0 + 0.5 * Y
    failed = rng.random(n) < 0.05
    c, table = rl.fit_age_curve(np.array(["A"] * n), a0, a1, failed, edges_y=(0, 1, 3, 5), shrink=0.0)
    assert table.estimated.tolist() == [True, True, False, False]
    assert c.rates[2] == c.rates[3] == c.rates[1] > 0


def test_sql_risk_matches_the_python_model():
    import duckdb
    import pandas as pd
    rng = np.random.default_rng(4)
    c = _curve(rates_per_year=(0.02, 0.01, 0.03), mult={"A": 1.5})
    coef = np.array([[0.1, 2.0, 0.3], [0.0, 1.0, 0.2], [-0.2, 0.5, 0.1], [0.05, 0.0, 0.0]])
    m = rl.RemainingLife(c, coef, (0, 30, 90, 365))
    n = 200
    df = pd.DataFrame({"model": np.where(rng.random(n) < 0.5, "A", "B"), "age": rng.uniform(0, 6, n) * Y,
                       "x0": rng.random(n), "x1": rng.exponential(size=n)})
    df["m"] = df.model.map(c.mult).fillna(1.0)
    for L in (90, 365, 500):
        sql = rl.sql_risk(m, "age", ["x0", "x1"], "m", L)
        got = duckdb.query_df(df, "df", f"SELECT {sql} AS r FROM df").df().r.to_numpy()
        want = -np.expm1(-m.cumhaz(df.model.to_numpy(), df.age.to_numpy(), df[["x0", "x1"]].to_numpy(), L))
        assert got == pytest.approx(want, rel=1e-9)


def test_censor_landmarks_matches_building_them_with_an_earlier_end():
    import pandas as pd
    L = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01", "2024-07-01"])
    lm = pd.DataFrame({"landmark": L, "exit_date": pd.to_datetime(["2024-02-01", "2024-09-01", "2025-03-01",
                                                                 "2025-01-01"]),
                       "fail_date": pd.to_datetime(["2024-02-01", "2024-09-01", pd.NaT, pd.NaT])})
    out = rl.censor_landmarks(lm, "2024-06-30")
    assert len(out) == 3
    assert out.exit_date.tolist() == list(pd.to_datetime(["2024-02-01", "2024-06-30", "2024-06-30"]))
    assert out.fail_date.isna().tolist() == [False, True, True]

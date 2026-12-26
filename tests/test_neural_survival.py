import numpy as np
import pytest

from bbrel import neural_survival as ns
from bbrel import remaining_life as rl

Y = rl.YEAR


def _curve():
    return rl.AgeCurve(np.array([0, 1, 3]) * Y, np.array([0.02, 0.01, 0.03]) / Y, {"A": 1.5})


def _linear_as_network(coef: np.ndarray, p: int) -> ns.NeuralHazard:
    """A one-hidden-layer network equal to alpha_k + beta_k . x: hidden units relu(x_i) and relu(-x_i)."""
    K = coef.shape[0]
    W1 = np.vstack([np.eye(p + 1), -np.eye(p + 1)])[:, :]          # inputs are x then log age
    b1 = np.zeros(2 * (p + 1))
    beta = np.column_stack([coef[:, 1:], np.zeros(K)])             # no age effect
    W2 = np.hstack([beta, -beta])
    return ns.NeuralHazard([[(W1, b1), (W2, coef[:, 0])]], np.zeros(p + 1), np.ones(p + 1), _curve())


def test_network_reproduces_the_linear_band_model():
    rng = np.random.default_rng(1)
    K, p, n = len(rl.BANDS_D), 3, 50
    coef = rng.normal(0, 0.5, (K, p + 1))
    net = _linear_as_network(coef, p)
    ref = rl.RemainingLife(_curve(), coef)
    model = np.where(rng.random(n) < 0.5, "A", "B")
    age, X = rng.uniform(30, 6 * Y, n), rng.normal(0, 1, (n, p))
    for t in (10.0, 200.0, 2 * Y, 5 * Y):
        assert net.cumhaz(model, age, X, t) == pytest.approx(ref.cumhaz(model, age, X, t), rel=1e-12)


def test_band_exposure_splits_follow_up_by_band():
    e = ns.band_exposure(np.array([0.0, 45.0, 2000.0]), bands=(0, 30, 90))
    assert e * Y == pytest.approx(np.array([[0, 0, 0], [30, 15, 0], [30, 60, 1910]]))


def test_sql_risk_matches_numpy():
    duckdb = pytest.importorskip("duckdb")
    import pandas as pd
    rng = np.random.default_rng(2)
    p, H = 2, 5
    members = [[(rng.normal(0, 1, (H, p + 1)), rng.normal(0, 1, H)),
                (rng.normal(0, 0.3, (len(rl.BANDS_D), H)), rng.normal(-1, 0.3, len(rl.BANDS_D)))] for _ in range(2)]
    net = ns.NeuralHazard(members, np.array([0.1, -0.2, 0.5]), np.array([1.1, 0.9, 1.3]), _curve())
    n = 40
    df = pd.DataFrame({"age": rng.uniform(0, 7 * Y, n), "x0": rng.normal(size=n), "x1": rng.normal(size=n),
                       "m": rng.choice([1.0, 1.5], n)})
    con = duckdb.connect()
    con.register("t", df)
    for hd in (30.0, 365.0, 1000.0):
        got = con.execute(f"SELECT {net.sql_risk('age', ['x0', 'x1'], 'm', hd)} FROM t").fetchnumpy()
        got = next(iter(got.values()))
        model = np.where(df.m == 1.5, "A", "B")
        want = -np.expm1(-net.cumhaz(model, df.age.to_numpy(), df[["x0", "x1"]].to_numpy(), hd))
        assert got == pytest.approx(want, rel=1e-9)


def test_fit_recovers_a_nonlinear_effect():
    pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    n = 40_000
    curve = rl.AgeCurve(np.array([0.0]), np.array([0.2 / Y]), {})
    x = rng.uniform(-2, 2, (n, 1))
    age = rng.uniform(0.5, 4, n) * Y
    true = np.exp(0.5 * x[:, 0] ** 2)                               # a U no linear term can fit
    t_fail = rng.exponential(1 / (0.2 * true)) * Y
    cens = rng.uniform(0.5, 2, n) * Y
    time, event = np.minimum(t_fail, cens), t_fail <= cens
    bands = (0, 180)
    off = rl.band_offsets(curve, np.array(["A"] * n), age, time, bands)
    ev = rl.band_events(time, event, bands)
    net, logs = ns.fit(off, ev, x, age, np.arange(n), curve=curve, hidden=(16,), seeds=(0,), epochs=30,
                       batch=2048, lr=5e-3, log=lambda s: None)
    net.bands = bands
    grid = np.array([[-1.5], [-0.75], [0.0], [0.75], [1.5]])
    m = net.rate_mult(np.array(["A"] * 5), np.full(5, 2 * Y), grid)
    assert (m / m[2]) == pytest.approx(np.repeat(np.exp(0.5 * grid ** 2), 2, axis=1), rel=0.2)
    assert logs[0]["best_epoch"] >= 1


def test_fit_without_age_curve_learns_drive_model_rates():
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    n = 30_000
    model = np.where(rng.random(n) < 0.5, "A", "B")
    rate = np.where(model == "A", 0.1, 0.3)
    t_fail = rng.exponential(1 / rate) * Y
    time = np.minimum(t_fail, Y)
    event = t_fail <= Y
    bands = (0, 180)
    off = ns.band_exposure(time, bands)
    net, _ = ns.fit(off, rl.band_events(time, event, bands), np.zeros((n, 1)), np.full(n, 2 * Y), np.arange(n),
                    model=model, hidden=(8,), seeds=(0,), epochs=20, lr=5e-3, log=lambda s: None)
    net.bands = bands
    assert net.models == ["A", "B"]
    r = net.rate_mult(np.array(["A", "B"]), np.full(2, 2 * Y), np.zeros((2, 1)))
    assert r[:, 0] == pytest.approx([0.1, 0.3], rel=0.15)
    assert net.cumhaz(np.array(["B"]), np.array([2 * Y]), np.zeros((1, 1)), Y)[0] == pytest.approx(0.3, rel=0.15)

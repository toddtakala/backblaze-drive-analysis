import numpy as np
import pytest

from bbrel import comprisk


def _sim(n, l1, l2, seed, truncate=False):
    rng = np.random.default_rng(seed)
    t1, t2 = rng.exponential(1 / l1, n), rng.exponential(1 / l2, n)
    c = rng.uniform(0.5, 12, n)
    entry = rng.uniform(0, 4, n) if truncate else np.zeros(n)
    exit_ = np.minimum(np.minimum(t1, t2), c)
    cause = np.where(exit_ == c, 0, np.where(t1 < t2, 1, 2))
    seen = exit_ > entry
    return entry[seen], exit_[seen], cause[seen]


def test_cif_matches_theory_and_km_overstates():
    l1, l2 = 0.05, 0.15
    e, x, c = _sim(200000, l1, l2, 0)
    g = np.array([1.0, 3.0, 6.0])
    r = comprisk.aalen_johansen(e, x, c, g)
    tot = l1 + l2
    assert r["cif"][1] == pytest.approx(l1 / tot * (1 - np.exp(-tot * g)), rel=0.03)
    assert r["cif"][2] == pytest.approx(l2 / tot * (1 - np.exp(-tot * g)), rel=0.03)
    assert r["in_service"] + r["cif"][1] + r["cif"][2] == pytest.approx(np.ones(3))
    assert r["km"][1] == pytest.approx(1 - np.exp(-l1 * g), rel=0.04)
    assert (r["km"][1] > r["cif"][1]).all()


def test_left_truncation_and_conditioning_on_a_start_age():
    l1, l2 = 0.05, 0.15
    e, x, c = _sim(400000, l1, l2, 1, truncate=True)
    g = np.array([3.0, 6.0])
    tot = l1 + l2
    r = comprisk.aalen_johansen(e, x, c, g)
    assert r["cif"][1] == pytest.approx(l1 / tot * (1 - np.exp(-tot * g)), rel=0.04)
    # conditional on being in service at age 2: memoryless, so the same curve shifted
    r2 = comprisk.aalen_johansen(e, x, c, g, start=2.0)
    assert r2["cif"][1] == pytest.approx(l1 / tot * (1 - np.exp(-tot * (g - 2))), rel=0.04)
    # ignoring the delayed entry (entry = 0 for all) biases the estimate down: early exits were never seen
    bad = comprisk.aalen_johansen(np.zeros_like(e), x, c, g)
    assert bad["cif"][1][1] < 0.93 * r["cif"][1][1]


def test_one_cause_equals_kaplan_meier_and_small_example():
    e = np.zeros(5)
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    c = np.array([1, 2, 0, 1, 0])
    r = comprisk.aalen_johansen(e, x, c, [0.5, 1, 2, 3, 4])
    # by hand: t=1 n=5 d1=1 -> S=.8; t=2 n=4 d2=1 -> cif2 = .8*.25 = .2, S=.6; t=3 n=2 d1=1 -> cif1 = .2+.6*.5 = .5
    assert r["cif"][1] == pytest.approx([0, 0.2, 0.2, 0.5, 0.5])
    assert r["cif"][2] == pytest.approx([0, 0, 0.2, 0.2, 0.2])
    assert r["in_service"] == pytest.approx([1, 0.8, 0.6, 0.3, 0.3])
    assert list(r["at_risk"]) == [5, 5, 4, 2, 1]
    only = comprisk.aalen_johansen(e, x, np.where(c == 1, 1, 0), [4])
    assert only["cif"][1] == pytest.approx(only["km"][1])

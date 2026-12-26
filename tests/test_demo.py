import math

import numpy as np
import pytest
from scipy import stats

from bbrel import demo

L0, L1, A, B = 0.01, 0.02, 0.10, 0.10


def test_fixed_plan_meets_both_risks_and_is_minimal():
    c, t = demo.fixed_plan(L0, L1, A, B)
    assert stats.poisson.cdf(c, L1 * t) == pytest.approx(B, abs=1e-9)
    assert stats.poisson.cdf(c, L0 * t) >= 1 - A
    t_prev = stats.chi2.ppf(1 - B, 2 * (c - 1) + 2) / (2 * L1)
    assert stats.poisson.cdf(c - 1, L0 * t_prev) < 1 - A
    assert demo.zero_failure_time(0.01, 0.9) == pytest.approx(math.log(10) / 0.01)


def test_sprt_lines_and_run_agree():
    ln = demo.sprt_lines(L0, L1, A, B)
    t = np.linspace(0, 2000, 2001)
    on_reject = ln["reject_intercept"] + ln["slope"] * t
    r = demo.sprt_run(np.ceil(on_reject), t, L0, L1, A, B)
    assert r["decision"] == "reject" and r["index"] == 0
    r = demo.sprt_run(np.zeros_like(t), t, L0, L1, A, B)
    assert r["decision"] == "accept"
    assert r["drive_years"] == pytest.approx(-ln["accept_intercept"] / ln["slope"], abs=1.0)
    # in the continue region to the end
    mid = (ln["reject_intercept"] + ln["accept_intercept"]) / 2 + ln["slope"] * t
    assert demo.sprt_run(mid, t, L0, L1, A, B)["decision"] == "continue"
    # phi widens the lines: the same zero-failure path accepts phi times later
    r2 = demo.sprt_run(np.zeros_like(t), t, L0, L1, A, B, phi=2.0)
    assert r2["drive_years"] == pytest.approx(2 * r["drive_years"], abs=2.0)


def _simulate(lam, phi=1.0, seed=0, clustered=1.0):
    r = demo.simulate(lam, L0, L1, A, B, phi=phi, clustered=clustered, step=5.0, max_drive_years=6000, reps=4000,
                      seed=seed)
    return r["accept"], r["continue"], r["drive_years"]


def test_oc_curve_matches_simulation():
    p, et = demo.oc_curve([L0, 0.014, L1], L0, L1, A, B)
    assert p[0] >= 1 - A - 0.01 and p[2] <= B + 0.01           # Wald's limits are conservative
    for lam, pi, ti in zip([L0, 0.014, L1], p, et):
        acc, cont, mean_t = _simulate(lam)
        assert cont < 0.01
        assert acc == pytest.approx(pi, abs=0.04)
        # Wald's expected length ignores the overshoot past a limit, so it is somewhat short
        assert ti * 0.98 <= mean_t <= ti * 1.22
    # the sequential test is shorter on average than the fixed one at both design rates
    _, t_fixed = demo.fixed_plan(L0, L1, A, B)
    assert _simulate(L0)[2] < 0.7 * t_fixed and _simulate(L1)[2] < 0.7 * t_fixed


def test_simulate_agrees_with_running_the_test_path_by_path():
    rng = np.random.default_rng(5)
    x = rng.poisson(0.015 * 5.0, (300, 1200))
    t = 5.0 * np.arange(1, 1201)
    dec = [demo.sprt_run(np.cumsum(r), t, L0, L1, A, B)["decision"] for r in x]
    r = demo.simulate(0.015, L0, L1, A, B, step=5.0, max_drive_years=6000, reps=300, seed=5)
    assert r["accept"] == pytest.approx(np.mean(np.array(dec) == "accept"))
    assert r["accept"] + r["reject"] + r["continue"] == pytest.approx(1.0)


def test_clustered_failures_break_the_nominal_risks_and_phi_restores_them():
    acc_bad, _, _ = _simulate(L1, clustered=3.0, seed=1)
    acc_good, _, _ = _simulate(L0, clustered=3.0, seed=2)
    assert acc_bad > B * 1.5 and (1 - acc_good) > A * 1.5       # both risks well above nominal
    acc_bad_q, _, _ = _simulate(L1, phi=3.0, clustered=3.0, seed=1)
    acc_good_q, _, _ = _simulate(L0, phi=3.0, clustered=3.0, seed=2)
    assert acc_bad_q <= B + 0.02 and (1 - acc_good_q) <= A + 0.02

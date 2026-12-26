import numpy as np
import pandas as pd

from bbrel import policy_sim as ps


def _mon(catch=0.0, lead=30.0, fa=1e-9):
    return ps.MonitoringParams(catch=catch, lead_days=np.array([lead]), false_alarm_rate=fa,
                               prevalent_alarms=0, failures=0, caught=0)


def test_residual_life_matches_weibull_conditional():
    beta, eta, a = 2.5, 6.0, 4.0
    H = ps.cumhaz_weibull(beta, eta)
    t = ps.residual_life(H, np.full(200_000, a), np.random.default_rng(0).random(200_000))
    for x in (1.0, 3.0):
        expect = np.exp(-(((a + x) / eta) ** beta - (a / eta) ** beta))
        assert abs((t > x).mean() - expect) < 0.005


def test_run_to_failure_matches_constant_rate():
    n, rate = 100_000, 0.02
    slots = pd.DataFrame({"model": ["X"] * n, "age_y": np.full(n, 3.0)})
    curves = {"X": ps.cumhaz_rate(rate)}
    new = ps.cumhaz_piecewise(np.array([rate]))
    ev = ps.simulate(slots, curves, new, {}, _mon(), "run to failure", 5.0, seed=1)
    tab = ps.summarize(ev, n, "run to failure", 5.0)
    assert abs(tab.unplanned_failures.sum() / (n * rate * 5) - 1) < 0.03   # renewal of a Poisson process
    assert tab.planned_swaps.sum() == 0


def test_perfect_monitoring_prevents_all_failures():
    n = 20_000
    slots = pd.DataFrame({"model": ["X"] * n, "age_y": np.full(n, 2.0)})
    curves = {"X": ps.cumhaz_rate(0.05)}
    ev = ps.simulate(slots, curves, ps.cumhaz_piecewise(np.array([0.05])), {}, _mon(catch=1.0, lead=60.0),
                     "monitoring", 5.0, seed=2)
    tab = ps.summarize(ev, n, "monitoring", 5.0)
    assert tab.unplanned_failures.sum() == 0
    assert tab.alarm_swaps_true.sum() > 0.9 * n * 0.05 * 5


def test_age_replacement_cuts_failures_for_wearout_model():
    n = 50_000
    slots = pd.DataFrame({"model": ["W"] * n, "age_y": np.full(n, 5.0)})
    curves = {"W": ps.cumhaz_weibull(4.0, 8.0)}
    new = ps.cumhaz_piecewise(np.array([0.01]))
    rtf = ps.summarize(ps.simulate(slots, curves, new, {}, _mon(), "run to failure", 5.0, seed=3), n, "r", 5.0)
    age = ps.summarize(ps.simulate(slots, curves, new, {"W": 6.0}, _mon(), "age", 5.0, seed=3), n, "a", 5.0)
    assert age.unplanned_failures.sum() < 0.5 * rtf.unplanned_failures.sum()
    assert age.age_swaps.sum() > 0.8 * n


def test_overdue_drives_replaced_in_first_year():
    n = 10_000
    slots = pd.DataFrame({"model": ["W"] * n, "age_y": np.full(n, 9.0)})
    ev = ps.simulate(slots, {"W": ps.cumhaz_weibull(3.0, 30.0)}, ps.cumhaz_piecewise(np.array([1e-6])),
                     {"W": 6.0}, _mon(), "age", 5.0, seed=4)
    age_ev = ev[ev.kind == "age"]
    assert len(age_ev) + (ev.kind == "failure").sum() >= n          # each slot: campaign swap or earlier failure
    assert len(age_ev) > 0.99 * n and age_ev.time_y.max() < 1.0


def test_monitoring_lengthens_replacement_age():
    from bbrel import forecast as fc
    lm = {"W": fc.LifeModel(model="W", kind="weibull", failures=100, drive_years=1e4, beta=4.0, eta=8.0)}
    plain, mon = ps.t_star_table(lm, 10), ps.t_star_table(lm, 10, catch=0.76)
    assert mon["W"] > plain["W"]


def test_simulate_accepts_an_alarm_that_never_fires():
    never = ps.MonitoringParams(catch=0.0, lead_days=np.array([]), false_alarm_rate=0.0, prevalent_alarms=0,
                                failures=10, caught=0)
    n, rate = 20_000, 0.02
    slots = pd.DataFrame({"model": ["X"] * n, "age_y": np.full(n, 3.0)})
    new = ps.cumhaz_piecewise(np.array([rate]))
    ev = ps.simulate(slots, {"X": ps.cumhaz_rate(rate)}, new, {}, never, "monitoring", 5.0, seed=1)
    tab = ps.summarize(ev, n, "monitoring", 5.0)
    rtf = ps.summarize(ps.simulate(slots, {"X": ps.cumhaz_rate(rate)}, new, {}, never, "run to failure", 5.0, seed=1),
                       n, "run to failure", 5.0)
    assert tab.planned_swaps.sum() == 0
    assert abs(tab.unplanned_failures.sum() / rtf.unplanned_failures.sum() - 1) < 0.05


def test_replacement_curves_default_and_by_kind():
    n = 4000
    slots = pd.DataFrame({"model": ["C"] * n, "age_y": [1.0] * n})
    curves = {"C": ps.cumhaz_rate(0.3)}
    new = ps.cumhaz_piecewise(np.array([0.3]))
    base = ps.simulate(slots, curves, new, {}, _mon(), "run to failure", 5.0, seed=2)
    same = ps.simulate(slots, curves, new, {}, _mon(), "run to failure", 5.0, seed=2,
                       replacement_curves={"failure": new})
    pd.testing.assert_frame_equal(base, same)
    # a replacement after a failure at three times the rate: renewals at 0.3 then 0.9 per year
    hot = ps.simulate(slots, curves, new, {}, _mon(), "run to failure", 5.0, seed=2,
                      replacement_curves={"failure": ps.cumhaz_piecewise(np.array([0.9]))})
    assert len(hot) > 1.5 * len(base)
    # only failures follow the hot curve: under monitoring, a slot refilled after an alarm fails at the base rate
    mon = _mon(catch=1.0, lead=30.0)
    alarm_only = ps.simulate(slots, curves, new, {}, mon, "monitoring", 5.0, seed=2,
                             replacement_curves={"failure": ps.cumhaz_piecewise(np.array([0.9]))})
    ref = ps.simulate(slots, curves, new, {}, mon, "monitoring", 5.0, seed=2)
    assert abs(len(alarm_only) - len(ref)) <= 0.02 * len(ref)

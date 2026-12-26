import numpy as np
import pandas as pd
import pytest

from bbrel import lse, redundancy


def test_episodes_outcomes_and_incidence():
    rows = pd.DataFrame([
        # A: clean, 3 pending days, clean again -> incident, cleared, dur 3
        *[("A", d, p) for d, p in zip(range(10), [0, 0, 4, 8, 8, 0, 0, 0, 0, 0])],
        # B: pending when first seen, then cleared; later a second run open at the end of the data
        *[("B", d, p) for d, p in zip(range(10), [1, 1, 0, 0, 0, 0, 0, 2, 2, 2])],
        # C: becomes pending and fails on day 6
        *[("C", d, p) for d, p in zip(range(7), [0, 0, 0, 0, 16, 16, 24])],
        # D: becomes pending and is removed without failing on day 5; one unobserved day inside the run
        *[("D", d, p) for d, p in [(0, 0), (1, 0), (2, 8), (4, 8), (5, 8)]],
    ], columns=["serial_number", "day", "p"]).sample(frac=1, random_state=0)
    failed = pd.Series({"A": False, "B": False, "C": True, "D": False})
    e = lse.episodes(rows, failed, last_day=9).set_index(["serial_number", "start"])
    assert len(e) == 5
    assert e.loc[("A", 2)].to_dict() == {"end": 4, "max_count": 8, "incident": True, "outcome": "cleared", "dur": 3}
    assert not e.loc[("B", 0)].incident and e.loc[("B", 0)].outcome == "cleared"
    assert e.loc[("B", 7)].incident and e.loc[("B", 7)].outcome == "open"
    assert e.loc[("C", 4)].outcome == "failed" and e.loc[("C", 4)].max_count == 24
    assert e.loc[("D", 2)].outcome == "removed" and e.loc[("D", 2)].dur == 4


def test_status_by_day_sums_to_one_and_excludes_late_onsets():
    inc = pd.DataFrame({"start": [0, 0, 0, 0, 95], "dur": [1, 10, 200, 30, 3],
                        "outcome": ["cleared", "failed", "open", "removed", "cleared"]})
    s = lse.status_by_day(inc, last_day=100, horizon=90)
    assert (s.episodes == 4).all()
    assert np.allclose(s[["pending", "cleared", "failed", "removed"]].sum(axis=1), 1)
    assert s.loc[0, "pending"] == 1 and s.loc[1, "cleared"] == 0.25
    assert s.loc[90].to_dict() == {"day": 90, "episodes": 4, "pending": 0.25, "cleared": 0.25, "failed": 0.25,
                                   "removed": 0.25}


def test_ratio_ci_matches_binomial_when_one_day_per_drive_and_widens_when_clustered():
    rng = np.random.default_rng(1)
    x = (rng.random(4000) < 0.1).astype(float)
    p, lo, hi = lse.ratio_ci(x, np.ones_like(x))
    se = np.sqrt(p * (1 - p) / len(x))
    assert hi - lo == pytest.approx(2 * 1.96 * se, rel=0.01)
    # the same drives observed for 100 identical days each: 100x the days, no more information
    p2, lo2, hi2 = lse.ratio_ci(100 * x, 100 * np.ones_like(x))
    assert (p2, lo2, hi2) == pytest.approx((p, lo, hi))


def test_restricted_mean_with_and_without_censoring():
    dur = np.array([2, 2, 5, 10])
    assert lse.restricted_mean_days(dur, np.ones(4, bool), 100) == pytest.approx(dur.mean())
    assert lse.restricted_mean_days(dur, np.ones(4, bool), 4) == pytest.approx(np.minimum(dur, 4).mean())
    # exponential durations censored at random: the restricted mean recovers the truth
    rng = np.random.default_rng(2)
    t = np.ceil(rng.exponential(40, 20000))
    c = np.ceil(rng.uniform(1, 200, 20000))
    rm = lse.restricted_mean_days(np.minimum(t, c), t <= c, 60)
    assert rm == pytest.approx(np.minimum(t, 60).mean(), rel=0.02)


def test_steady_prevalence_matches_simulation():
    rng = np.random.default_rng(3)
    rate, mean_d = 0.5, 30.0                       # onsets per clear year, mean days pending
    clear = rng.exponential(lse.Y / rate, 20000)
    pend = rng.gamma(2.0, mean_d / 2.0, 20000)
    assert lse.steady_prevalence(rate, mean_d) == pytest.approx(pend.sum() / (pend.sum() + clear.sum()), rel=0.03)


def test_deadline_caps_prevalence_and_search_is_consistent():
    dur = np.array([1] * 50 + [20] * 30 + [200] * 20)
    ended = np.ones(len(dur), bool)
    rate = 0.04
    full = lse.prevalence_with_deadline(rate, dur, ended, 365)
    assert full == pytest.approx(lse.steady_prevalence(rate, dur.mean()))
    assert lse.prevalence_with_deadline(rate, dur, ended, 7) == pytest.approx(
        lse.steady_prevalence(rate, np.minimum(dur, 7).mean()))
    target = 0.001
    d = lse.deadline_for(target, rate, dur, ended)
    assert lse.prevalence_with_deadline(rate, dur, ended, d) <= target
    assert lse.prevalence_with_deadline(rate, dur, ended, d + 1) > target
    assert lse.deadline_for(1e-9, rate, dur, ended) is None


def test_rebuild_probability_and_inverses():
    assert lse.p_rebuild_meets(0.02, 17) == pytest.approx(1 - 0.98 ** 17)
    assert lse.p_rebuild_meets([0.5, 0.0, 0.2], 3) == pytest.approx(0.6)
    assert lse.p_rebuild_meets(lse.prevalence_needed(0.95, 17), 17) == pytest.approx(0.05)
    # equivalent rate: reading k drives at it reproduces the measured chance
    ure = lse.equivalent_ure(0.02, 16)
    assert redundancy.ure_probability(17 * 16, ure) == pytest.approx(lse.p_rebuild_meets(0.02, 17))
    assert lse.datasheet_p_drive(16, ure) == pytest.approx(0.02)


def test_read_of_group_mates():
    # no pending mate: never met; reading every mate: met whenever one is pending
    assert lse.p_read_meets_mates([19], [0], 17).tolist() == [0.0]
    assert lse.p_read_meets_mates([17, 17], [1, 3], 17).tolist() == pytest.approx([1.0, 1.0])
    # one pending mate among 19, 17 read: met unless it is one of the 2 left out
    assert lse.p_read_meets_mates([19], [1], 17)[0] == pytest.approx(17 / 19)
    # a deadline keeps each pending mate with probability r
    assert lse.p_read_meets_mates([17], [2], 17, 0.5)[0] == pytest.approx(1 - 0.25)
    assert lse.p_read_meets_mates([19, 19], [1, 1], 8, 1.0) == pytest.approx([8 / 19, 8 / 19])

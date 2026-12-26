import itertools

import numpy as np
import pandas as pd
import pytest

from bbrel import importance as imp
from bbrel import redundancy


def _brute_Q(q, m):
    """System unavailability by enumerating every up/down state."""
    tot = 0.0
    for s in itertools.product([0, 1], repeat=len(q)):
        if sum(s) >= m + 1:
            tot += np.prod([qi if si else 1 - qi for qi, si in zip(q, s)])
    return tot


def test_count_dist_matches_binomial_and_brute_force():
    q = np.array([0.1, 0.2, 0.05, 0.3])
    assert imp.count_dist(q).sum() == pytest.approx(1.0)
    assert imp.unavailability(q, 1) == pytest.approx(_brute_Q(q, 1))
    from scipy import stats
    assert imp.count_dist([0.1] * 6) == pytest.approx(stats.binom.pmf(range(7), 6, 0.1))


def test_birnbaum_is_the_derivative_and_jri_the_mixed_derivative():
    q = np.array([0.02, 0.05, 0.01, 0.08, 0.03])
    lam = q / (1 - q) * imp.Y / 7.0                 # rates that give these q at W = 7 days
    m, h = 1, 1e-6
    t = imp.component_measures(lam, m, 7.0)
    for i in range(len(q)):
        up, dn = q.copy(), q.copy()
        up[i] += h
        dn[i] -= h
        assert t.birnbaum[i] == pytest.approx((_brute_Q(up, m) - _brute_Q(dn, m)) / (2 * h), rel=1e-5)

    def Qij(a, b):
        x = q.copy()
        x[0], x[1] = a, b
        return _brute_Q(x, m)
    d2 = (Qij(q[0] + h, q[1] + h) - Qij(q[0] + h, q[1] - h) - Qij(q[0] - h, q[1] + h) + Qij(q[0] - h, q[1] - h)) / (4 * h * h)
    assert imp.joint_importance(lam, m, 7.0, 0, 1)["jri"] == pytest.approx(d2, rel=1e-4)


def test_measures_identities():
    lam = np.r_[[0.3], np.full(9, 0.02)]
    t = imp.component_measures(lam, 2, 7.0)
    # the weak drive: lower Birnbaum (its peers are good), higher criticality, FV and RAW
    assert t.birnbaum[0] < t.birnbaum[1]
    assert t.criticality[0] > t.criticality[1] and t.fussell_vesely[0] > t.fussell_vesely[1]
    # RAW (failing it outright) follows Birnbaum; RRW (making it perfect) follows criticality
    assert t.raw[0] < t.raw[1] and t.rrw[0] > t.rrw[1]
    assert (t.rrw >= 1).all() and (t.raw >= 1).all()
    assert t.trigger_share.sum() == pytest.approx(1.0)


def test_loss_frequency_matches_birth_death_product_form():
    for n, m, lam, W in ((20, 3, 0.0136, 7), (10, 2, 0.05, 14), (20, 4, 0.02, 3)):
        assert imp.loss_frequency([lam] * n, m, W) == pytest.approx(redundancy.loss_rate(n, m, lam, W), rel=2e-3)


def test_degraded_group_with_all_parity_used():
    # with m drives down, the next failure among n - m others loses data: 1 - exp(-(n - m) lambda W)
    p = imp.p_loss_degraded(20, 3, 0.0136, 7.0, down=3)
    assert p == pytest.approx(-np.expm1(-17 * 0.0136 * 7 / imp.Y), rel=1e-9)
    assert imp.p_loss_degraded(20, 3, 0.0136, 7.0, down=4) == 1.0
    p1, p2 = (imp.p_loss_degraded(20, 3, 0.0136, 7.0, d) for d in (1, 2))
    assert p1 < p2 < p


def test_elasticities_of_the_loss_rate():
    # rare-event loss rate ~ lambda^(m+1) W^m
    f_lam = lambda x: redundancy.loss_rate(20, 3, x, 7.0)       # noqa: E731
    f_W = lambda x: redundancy.loss_rate(20, 3, 0.0136, x)      # noqa: E731
    assert imp.elasticity(f_lam, 0.0136) == pytest.approx(4.0, abs=0.01)
    assert imp.elasticity(f_W, 7.0) == pytest.approx(3.0, abs=0.01)
    t = imp.lever_table(lambda afr, W: redundancy.loss_rate(20, 3, afr, W), {"afr": 0.0136, "W": 7.0},
                        {"afr": (0.005, 0.05), "W": (1, 14)})
    assert t.dim.sum() == pytest.approx(1.0)
    assert t.set_index("parameter").dim["afr"] == pytest.approx(4 / 7, abs=0.01)


def test_mixed_assignment_equals_the_mean_rate_and_beats_one_model_per_group():
    models = pd.DataFrame({"model": ["a", "b", "c"], "drives": [4000, 4000, 2000], "afr": [0.005, 0.01, 0.05]})
    a = imp.assignment(models, "17+3", 7.0, tau2=0.16).set_index("filling")
    rng = np.random.default_rng(1)
    lam = np.repeat(models.afr, models.drives).to_numpy()
    mc = np.mean([imp.loss_frequency(rng.choice(lam, 20), 3, 7.0) for _ in range(20000)])
    mixed = a.loss_events_per_year["models mixed across groups"] / a.groups.iloc[0]
    assert mixed == pytest.approx(mc, rel=0.08)
    v = a.vs_mixed
    assert v["models mixed across groups"] == 1 < v["one model per group, batches mixed"] < v["one model and one batch per group"]

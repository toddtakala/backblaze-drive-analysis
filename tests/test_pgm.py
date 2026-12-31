"""The graphical models' arithmetic, on small made-up cases."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbrel import health, pgm

X = {"drives": 20, "parity": 3, "rate": 0.014, "rebuild_days": 4.0, "kappa": 1.1, "tau2": 1.0, "q_pending": 0.35, "cluster_rr": 2.0, "cluster_share": 0.05}


def test_frailty_levels_have_the_mean_and_variance_asked_for():
    z, p = pgm.frailty_levels(0.6)
    assert p.sum() == pytest.approx(1) and (z * p).sum() == pytest.approx(1) and ((z - 1) ** 2 * p).sum() == pytest.approx(0.6)


def test_count_without_dependence_is_binomial():
    p = pgm.count_given(0.03, 1.0, 20)
    want = stats.binom.pmf(range(4), 20, 0.03)
    assert p[:4] == pytest.approx(want) and p[4] == pytest.approx(1 - want.sum()) and p.sum() == pytest.approx(1)
    assert pgm.count_given(0.03, 1.5, 20)[2:].sum() > p[2:].sum()                    # dependence makes several down likelier
    assert pgm.count_given(0.03, 1.0, 19, already=1)[0] == 0


def test_with_no_shared_causes_the_network_is_the_independent_tree():
    alone = pgm.exact({**X, "kappa": 1.0, "tau2": 1e-6, "cluster_share": 0.0})
    q = 0.014 * 4 / 365.25 / (1 + 0.014 * 4 / 365.25)
    whole = stats.binom.sf(3, 20, q)
    assert alone["p_whole_group"] == pytest.approx(whole, rel=1e-4)
    assert alone["p_lost"] == pytest.approx(whole + stats.binom.pmf(3, 20, q) * 0.35, rel=1e-4)
    assert alone["shared_causes_multiply_by"] == pytest.approx(1, rel=1e-3)
    assert alone["p_cluster_given_lost"] == 0


def test_evidence_moves_beliefs_the_right_way():
    e = pgm.exact(X)
    assert e["p_lost"] == pytest.approx(e["p_whole_group"] + e["p_stripe"])
    assert e["p_cluster_given_lost"] > e["p_cluster_given_one_down"] > e["p_cluster"]
    assert e["frailty_mean_given_lost"] > e["frailty_mean_given_one_down"] > e["frailty_mean"] == pytest.approx(1)
    assert e["p_lost_given_one_down"] > 100 * e["p_lost"] and e["p_lost_given_no_pending"] == e["p_whole_group"]
    assert e["shared_causes_multiply_by"] > 1


def test_the_library_network_agrees_with_enumeration():
    pytest.importorskip("pgmpy")
    model, z = pgm.network(X, levels=6)
    got, want = pgm.ask(model, z), pgm.exact(X, levels=6)
    for key in ("p_lost", "p_whole_group", "p_cluster_given_lost", "frailty_mean_given_lost", "p_lost_given_one_down", "p_lost_given_no_pending"):
        assert got[key] == pytest.approx(want[key], rel=1e-9)


def test_symbols_and_their_names():
    s = health.symbol([0, 3, 9, 0], [0, 0, 1, 1], [False, True, False, False])
    assert s.tolist() == [0, 5, 10, 2]
    assert health.describe_symbol(0) == "no signal" and health.describe_symbol(5) == "pending 1 to 7, reallocated sectors grew"


def test_filter_matches_a_hand_computation_and_carries_belief_over_missing_days():
    start, trans = np.array([0.9, 0.1, 0.0]), health.left_to_right(3, stay=0.9)
    emit = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
    f = health.filtered(np.array([[1, health.MISSING, 1]], dtype=np.uint8), start, trans, emit)[0]
    b0 = start * emit[:, 1]
    b0 /= b0.sum()
    b1 = b0 @ trans                                    # no reading: only time passes
    b2 = (b1 @ trans) * emit[:, 1]
    b2 /= b2.sum()
    assert f[0] == pytest.approx(b0, abs=1e-6) and f[1] == pytest.approx(b1, abs=1e-6) and f[2] == pytest.approx(b2, abs=1e-6)
    assert f[2, 2] > f[1, 2] > f[0, 2]


def test_first_day_and_sojourn():
    prob = np.array([[0.1, 0.2, 0.7, 0.9], [0.0, 0.1, 0.2, 0.3]])
    assert health.first_day_above(prob, 0.5).tolist() == [3, math.inf]
    assert health.sojourn_days(health.left_to_right(3, stay=0.98)).tolist() == pytest.approx([50, 50, math.inf])


def test_concordance_counts_usable_pairs_and_half_for_ties():
    from bbrel import ranking

    time, event = [1, 2, 3, 4], [True, True, False, False]
    assert ranking.concordance(time, event, [4, 3, 2, 1]) == 1                       # riskiest failed first
    assert ranking.concordance(time, event, [1, 2, 3, 4]) == 0
    assert ranking.concordance(time, event, [1, 1, 1, 1]) == 0.5
    # a drive that left on day 1 without failing says nothing about the drives after it: 3 usable pairs, not 6
    assert ranking.concordance([1, 2, 3, 4], [False, True, True, False], [9, 3, 2, 1]) == 1
    known, failed = ranking.known_by([10, 50, 200, 364], [True, False, True, False], 90)
    assert known.tolist() == [True, False, True, True] and failed.tolist() == [True, False, False]

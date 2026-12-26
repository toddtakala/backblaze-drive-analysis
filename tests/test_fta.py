from itertools import product

import numpy as np
import pytest

from bbrel import fta, importance, redundancy


def _brute(node, state):
    if isinstance(node, str):
        return state[node]
    if node[0] == "or":
        return any(_brute(c, state) for c in node[1])
    if node[0] == "and":
        return all(_brute(c, state) for c in node[1])
    return sum(_brute(c, state) for c in node[2]) >= node[1]


def test_cut_sets_are_minimal_and_reproduce_the_tree():
    tree = ("or", [("and", ["a", "b"]), ("and", ["a", "b", "c"]), ("koon", 2, ["c", "d", "e"]), "f"])
    cuts = fta.cut_sets(tree)
    assert set(cuts) == {frozenset("ab"), frozenset("cd"), frozenset("ce"), frozenset("de"), frozenset("f")}
    names = "abcdef"
    for bits in product([False, True], repeat=6):
        st = dict(zip(names, bits))
        assert _brute(tree, st) == any(all(st[e] for e in c) for c in cuts)


def test_top_probability_bounds_the_exact_value():
    tree = ("or", [("and", ["a", "b"]), ("koon", 2, ["b", "c", "d"])])
    q = {"a": 0.02, "b": 0.03, "c": 0.01, "d": 0.04}
    cuts = fta.cut_sets(tree)
    exact = 0.0
    for bits in product([False, True], repeat=4):
        st = dict(zip("abcd", bits))
        if _brute(tree, st):
            exact += np.prod([q[k] if st[k] else 1 - q[k] for k in "abcd"])
    rare, bound = fta.top_probability(cuts, q)
    assert exact <= bound <= rare
    assert rare == pytest.approx(exact, rel=0.05)


def test_frequency_of_k_of_n_matches_the_markov_and_importance_models():
    n, m, lam, W = 20, 3, 0.0136, 7.0
    q1 = float(importance.down_prob([lam], W)[0])
    names = [f"d{i}" for i in range(n)]
    cuts = fta.cut_sets(("koon", m + 1, names))
    assert len(cuts) == 4845 and all(len(c) == 4 for c in cuts)
    q = dict.fromkeys(names, q1)
    w = dict.fromkeys(names, lam * (1 - q1))
    f = fta.top_frequency(cuts, q, w)
    assert f == pytest.approx(importance.loss_frequency([lam] * n, m, W), rel=0.01)
    assert f == pytest.approx(redundancy.loss_rate(n, m, lam, W), rel=0.01)
    fv = fta.fussell_vesely(cuts, q, w)
    assert fv["d0"] == pytest.approx((m + 1) / n)


def test_mix_environments_matches_the_redundancy_model_and_implied_beta():
    n, m, lam, W, tau2 = 20, 3, 0.0136, 7.0, 0.16
    f = lambda z: redundancy.loss_rate(n, m, lam * z, W)          # noqa: E731
    assert fta.mix_environments(f, 0.0) == pytest.approx(f(1.0))
    mixed = fta.mix_environments(f, tau2, cluster_rr=2.09, cluster_weeks=4)
    assert mixed == pytest.approx(redundancy.p_loss_frailty(n, m, lam, W, tau2, cluster_rr=2.09, cluster_weeks=4),
                                  rel=1e-4)
    # a linear function is unchanged by the frailty (mean 1) and scaled by the cluster's extra exposure
    g = lambda z: 3.0 * z                                          # noqa: E731
    assert fta.mix_environments(g, 0.3) == pytest.approx(3.0)
    assert fta.mix_environments(g, 0.3, 2.0, 52.178571) == pytest.approx(6.0, rel=1e-4)
    assert fta.implied_beta(1e-6 + 0.02 * 1e-3, 1e-6, 0.02) == pytest.approx(1e-3)

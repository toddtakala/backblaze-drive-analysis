import numpy as np

from bbrel import triage as T


def test_lists_by_hand():
    start, drive = np.array([0, 3, 6]), np.array([0, 1, 2, 0, 1, 2])
    score = np.array([.9, .5, .1, .8, .7, .2])
    assert T.daily_list(start, score, 1).tolist() == [0, 3]                  # drive 0 tops the list on both days
    assert T.new_drive_list(start, drive, score, 1).tolist() == [0, 4]       # the second day goes to drive 1
    assert T.new_drive_list(start, drive, score, 2).tolist() == [0, 1, 5]    # only drive 2 is left


def test_ties_never_exceed_the_budget():
    assert len(T.daily_list(np.array([0, 50]), np.ones(50), 7)) == 7


def test_small_groups_are_pulled_to_the_fleet_and_large_ones_are_not():
    rng = np.random.default_rng(0)
    n = [4000] * 8 + [8]
    g = np.repeat([f"m{i}" for i in range(9)], n)
    level = np.r_[rng.normal(-1.5, .6, 8), -1.5]
    x = rng.standard_normal((len(g), 2))
    lin = np.repeat(level, n) + x @ [.8, 0.]
    y = rng.random(len(g)) < 1 / (1 + np.exp(-lin))
    y[g == "m8"] = True                                                       # eight drives, all failed
    m = T.BayesLogit().fit(x, g, y)
    p = m.draws(np.zeros((10, 2)), np.array([f"m{i}" for i in range(9)] + ["new"]), 2000)
    assert np.abs(p[:8].mean(1) - 1 / (1 + np.exp(-level[:8]))).max() < .03
    assert p[8].mean() < .85 and p[9].std() > 3 * p[0].std()
    assert .3 < m.tau_ < 1.3


def test_intervals_cover():
    rng, hit = np.random.default_rng(1), []
    for _ in range(30):
        g = np.repeat(np.arange(12), 60)
        lev = rng.normal(-1, .7, 12)
        x = rng.standard_normal((720, 1))
        y = rng.random(720) < 1 / (1 + np.exp(-(lev[g] + .5 * x[:, 0])))
        d = T.BayesLogit().fit(x, g, y).draws(np.zeros((12, 1)), np.arange(12), 600)
        lo, hi = np.quantile(d, [.05, .95], axis=1)
        t = 1 / (1 + np.exp(-lev))
        hit.append(((lo <= t) & (t <= hi)).mean())
    assert .84 < np.mean(hit) < .95


def test_swap_saving():
    n, s = T.swap_saving(np.array([.5, .05]), np.array([1, 1]), 10, .01)
    assert n == 1 and np.isclose(s, 10 * .99 - 1)

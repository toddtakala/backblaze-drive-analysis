"""The per-tome cut-set sums of scripts/model_mixing.py against brute-force minimal cut sets, for unequal drives."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import model_mixing as mm  # noqa: E402

from bbrel import fta, importance  # noqa: E402


def test_unequal_drives_match_cut_sets():
    rng = np.random.default_rng(1)
    lam = rng.uniform(0.005, 0.08, size=(1, mm.N))
    rel = np.array([1.7])
    ft = {"rebuild_days": 4.0, "kappa": 1.2, "tau2": 1.0,
          "basic_events": {"pending_sector_on_a_survivor": {"q": 0.3}}}
    onset = 0.03
    got = mm.tree_by_tome(lam, rel, ft, onset, rr=1.0, wk=0.0, t2=0.0)[0]

    names = [f"d{i}" for i in range(mm.N)]
    q1 = importance.down_prob(lam[0], ft["rebuild_days"])
    qp = 1 - (1 - 0.3) ** rel[0]
    q = {**dict(zip(names, q1)), "p": qp}
    w = {**dict(zip(names, lam[0] * (1 - q1))), "p": mm.K * onset * rel[0] * (1 - qp)}
    whole = fta.cut_frequency(fta.cut_sets(("koon", mm.M_PAR + 1, names)), q, w).sum() * 1.2 ** mm.M_PAR
    stripe = fta.cut_frequency(fta.cut_sets(("and", ["p", ("koon", mm.M_PAR, names)])), q, w).sum() * 1.2 ** (mm.M_PAR - 1)
    two = fta.cut_frequency(fta.cut_sets(("koon", 2, names)), q, w).sum() * 1.2
    assert got[0] == pytest.approx(whole, rel=1e-10)
    assert got[1] == pytest.approx(stripe, rel=1e-10)
    assert got[2] == pytest.approx(two, rel=1e-10)


def test_scales_and_read_prevalence():
    """down = fail = x is the same tree at x times the rates; rel_q moves only the read's chance of a pending sector;
    a slower down rate with the same failures lowers every branch."""
    rng = np.random.default_rng(2)
    lam = rng.uniform(0.005, 0.08, size=(3, mm.N))
    rel = np.array([0.6, 1.0, 1.9])
    ft = {"rebuild_days": 4.0, "kappa": 1.1, "tau2": 0.4,
          "basic_events": {"pending_sector_on_a_survivor": {"q": 0.3}}}
    for t2 in (0.0, 0.02, 0.4):
        a = mm.tree_by_tome(lam, rel, ft, 0.03, rr=2.0, wk=6.0, t2=t2, down=0.5, fail=0.5)
        b = mm.tree_by_tome(lam * 0.5, rel, ft, 0.03, rr=2.0, wk=6.0, t2=t2)
        assert np.allclose(a, b, rtol=1e-12)
    base = mm.tree_by_tome(lam, rel, ft, 0.03, rr=2.0, wk=6.0, t2=0.4)
    same = mm.tree_by_tome(lam, rel, ft, 0.03, rr=2.0, wk=6.0, t2=0.4, rel_q=rel)
    less = mm.tree_by_tome(lam, rel, ft, 0.03, rr=2.0, wk=6.0, t2=0.4, rel_q=rel * 0.1)
    assert np.allclose(base, same, rtol=1e-12)
    assert np.allclose(less[:, [0, 2, 3]], base[:, [0, 2, 3]], rtol=1e-12)     # only the stripe branch moves
    assert (less[:, 1] < base[:, 1]).all()
    slow = mm.tree_by_tome(lam, rel, ft, 0.03, rr=2.0, wk=6.0, t2=0.4, down=0.5)
    assert (slow < base).all()

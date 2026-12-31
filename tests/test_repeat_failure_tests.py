"""The comparison that tests a cause, on made-up drives whose answer is known."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repeat_failure_tests as rt  # noqa: E402


def made_up(n=40000, own=3.0, cause=1.0, seed=0):
    """Replacements fail `own` times as often by themselves and `cause` times through a sign that 80% of them and 10% of the others have."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"arrival": range(n), "type": rng.choice(rt.ls.TYPES, n, p=[.3, .1, .6]), "model": rng.choice(["A", "B", "C"], n),
                      "vault_id": rng.integers(0, 60, n), "dc": rng.choice(["x", "y"], n), "half": "2025H1", "lpod": rng.choice([0.0, 0.5], n), "band": 0,
                      "days": rng.uniform(50, 400, n)})
    d["sign"] = (rng.random(n) < np.where(d.type == rt.FAILED, .8, .1)).astype(float)
    rate = 2e-4 * np.where(d.type == rt.FAILED, own, 1) * np.where(d.sign == 1, cause, 1) * d.model.map({"A": 1, "B": 2, "C": 4})
    d["y"] = rng.poisson(rate * d.days).astype(float)
    return d


def test_the_fit_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    d = made_up(6000)
    X, model = rt.columns(d, lines=["sign"]), pd.factorize(d.model)[0]
    mine = rt.fit(d.y.to_numpy(), np.log(d.days.to_numpy()), X, model)
    whole = np.column_stack([X, np.eye(3)[model]])
    theirs = sm.GLM(d.y.to_numpy(), whole, family=sm.families.Poisson(), offset=np.log(d.days.to_numpy())).fit().params[: X.shape[1]]
    assert mine == pytest.approx(theirs, abs=1e-4)


def test_adding_up_rows_that_look_alike_changes_nothing():
    d = made_up(6000)
    X, model, vault = rt.columns(d), pd.factorize(d.model)[0], d.vault_id.to_numpy()
    y, off, X2, model2, _ = rt.pack(d, X, model, vault)
    assert len(y) < len(d) and y.sum() == d.y.sum()
    assert rt.fit(y, off, X2, model2) == pytest.approx(rt.fit(d.y.to_numpy(), np.log(d.days.to_numpy()), X, model), abs=1e-5)


def test_a_real_cause_is_found_and_an_innocent_one_is_not():
    found = rt.explained(made_up(own=1.0, cause=4.0), lines=["sign"], draws=40)
    assert found["share_explained"] > 0.8 and found["verdict"] == "supported"
    innocent = rt.explained(made_up(own=4.0, cause=1.0), lines=["sign"], draws=40)
    assert abs(innocent["share_explained"]) < 0.1 and innocent["verdict"] == "not supported"


@pytest.mark.parametrize("share, lo, hi, expected", [(.4, .1, .7, "supported"), (.1, .02, .2, "hint"), (.02, -.05, .06, "not supported"), (.26, -.1, .9, "open")])
def test_verdicts_follow_the_rules_written_beforehand(share, lo, hi, expected):
    assert rt.verdict(share, lo, hi) == expected


def test_a_drive_that_failed_before_the_start_is_left_out():
    t = pd.Timestamp("2025-01-01")
    x = pd.DataFrame({"first_day": t, "last_day": [t + pd.Timedelta(3, "D"), t + pd.Timedelta(50, "D")], "ndays": [4, 51], "failed": [True, True],
                      "fail_day": [t + pd.Timedelta(3, "D"), t + pd.Timedelta(50, "D")]})
    d = rt.follow_up(x, 7)
    assert d.y.sum() == 1 and d.days.sum() == 44

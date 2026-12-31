"""Reliability growth on made-up fleets whose answer is known."""
import numpy as np
import pandas as pd
import pytest

from bbrel import growth


def test_cells_keep_every_drive_year_and_failure():
    d = growth.simulate(np.random.default_rng(0), models=2, drives=500)
    c = growth.cells(d)
    assert c.failures.sum() == d.event.sum()
    assert c.years.sum() == pytest.approx(((d.last_day - d.first_day + 1) / growth.Y).sum())
    assert growth.own_expected(c).sum() == pytest.approx(c.failures.sum())


def test_drift_finds_a_known_improvement():
    d = growth.simulate(np.random.default_rng(1), drives=20000, drift_per_year=0.6, batch_sd=0.1)
    t, _ = growth.by_model(d)
    r = t.set_index("model").loc["M0"]
    assert r.drift_lo < 0.6 < r.drift_hi and r.drift_hi < 0.9 and r.verdict == "improving"


def test_pure_aging_reads_as_decline_only_on_the_drive_year_clock():
    d = growth.simulate(np.random.default_rng(2), models=6, drives=15000, shape=(2.4, 2.6), batch_sd=0.0)
    t, _ = growth.by_model(d)
    assert (t.beta_drive_years_lo > 1).all()
    assert t.beta_age_adjusted.between(0.8, 1.2).all() and (t.verdict == "no clear change").all()


def test_a_model_bought_all_at_once_gets_no_verdict():
    d = growth.simulate(np.random.default_rng(3), models=3, drives=8000, spread=0.05)
    t, _ = growth.by_model(d)
    assert t.verdict.str.startswith("can't tell").all()


def test_crow_amsaa_interval_holds_the_truth():
    T, rng = np.linspace(0, 1, 41), np.random.default_rng(4)
    fits = [growth.crow_amsaa(rng.poisson(2000 * np.diff(T ** 0.7)), np.diff(T)) for _ in range(200)]
    assert np.median([f["beta"] for f in fits]) == pytest.approx(0.7, abs=0.01)
    assert 0.92 <= np.mean([f["lo"] < 0.7 < f["hi"] for f in fits]) <= 1


def test_adjusted_p_values():
    adj = growth.benjamini_hochberg(pd.Series([0.01, 0.04, np.nan, 0.03]))
    assert adj.round(4).tolist()[:2] == [0.03, 0.04] and np.isnan(adj[2])

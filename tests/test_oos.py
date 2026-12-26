import pandas as pd
import pytest

from bbrel import oos


def test_frozen_fleet_failures_counts_only_drives_in_service_at_the_freeze():
    d = pd.DataFrame({
        "model":     ["a", "a", "a", "a", "b", "b"],
        "first_day": [0, 0, 0, 12, 0, 0],
        "last_day":  [15, 10, 30, 18, 10, 20],
        "event":     [True, True, False, True, False, True],
    })
    # freeze at day 10, score to day 20: drive 0 fails inside; drive 1 failed on the freeze day (already out);
    # drive 2 survives; drive 3 was installed after the freeze; drive 4 still in service at day 10, censored;
    # drive 5 fails on day 20
    out = oos.frozen_fleet_failures(d, 10, 20)
    assert out.to_dict() == {"a": 1, "b": 1}
    assert oos.frozen_fleet_failures(d, 10, 19).to_dict() == {"a": 1}


def test_score_forecast():
    fleet = {"expected": 30.0, "pi_disp_lo": 20, "pi_disp_hi": 42}
    models = [{"model": "a", "expected": 20.0, "pi_disp_lo": 12, "pi_disp_hi": 30},
              {"model": "b", "expected": 10.0, "pi_disp_lo": 4, "pi_disp_hi": 17}]
    r = oos.score_forecast(fleet, models, pd.Series({"a": 25, "b": 20, "new": 3}))
    assert r["actual"] == 45 and not r["inside_pi"] and r["model_coverage"] == 0.5
    assert r["failures_in_models_not_forecast"] == 3
    assert r["actual_over_expected"] == pytest.approx(1.5)
    assert r["largest_misses"][0]["model"] == "b"


def test_score_stock():
    f = pd.DataFrame({"a": [1, 1, 5, 1], "b": [0, 0, 0, 0], "c": [2, 2, 2, 2]})
    r = oos.score_stock({"a": 5, "b": 0}, f, 2)
    # 3 windows x 2 pools; a's sums are 2, 6, 6 -> short twice; b never
    assert r["windows"] == 3 and r["short_share"] == pytest.approx(2 / 6)
    assert r["windows_with_any_short"] == pytest.approx(2 / 3) and r["failures_in_pools_without_stock"] == 8
    assert oos.score_stock({"a": 5}, f, 8)["windows"] == 0


def test_score_share_and_ratio():
    r = oos.score_share(0.78, 780, 1000)
    assert r["consistent"] and r["lo"] < 0.78 < r["hi"]
    assert not oos.score_share(0.5, 780, 1000)["consistent"]
    assert oos.score_share(0.5, 0, 0)["n"] == 0
    q = oos.score_ratio(0.02, [0, 0, 30, 0, 2] * 200, [300] * 1000)
    assert q["observed"] == pytest.approx(32 / 1500) and q["consistent"]
    assert not oos.score_ratio(0.2, [0, 0, 30, 0, 2] * 200, [300] * 1000)["consistent"]

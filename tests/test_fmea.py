import math

import pytest

from bbrel import fmea, redundancy

needs_table = pytest.mark.skipif(not fmea.AP_TABLE.exists(), reason="needs data/fmea_msr_ap.csv, see bbrel/fmea.py")


def test_action_priority_without_table(monkeypatch, tmp_path):
    monkeypatch.setattr(fmea, "AP_TABLE", tmp_path / "missing.csv")
    fmea._ap_table.cache_clear()
    assert fmea.action_priority(10, 5, 1) == "n/a"
    fmea._ap_table.cache_clear()


@needs_table
def test_action_priority_monotone_in_frequency_and_monitoring():
    rank = {"L": 0, "M": 1, "H": 2}
    for s in range(1, 11):
        for f in range(1, 11):
            for m in range(1, 11):
                a = rank[fmea.action_priority(s, f, m)]
                if f < 10:
                    assert rank[fmea.action_priority(s, f + 1, m)] >= a
                if m < 10:
                    assert rank[fmea.action_priority(s, f, m + 1)] >= a


def test_frequency_rating_bands():
    assert fmea.frequency_rating(0.25, 1e5) == 10
    assert fmea.frequency_rating(0.10, 1e5) == 9
    assert fmea.frequency_rating(0.0499, 1e5) == 7
    assert fmea.frequency_rating(0.003, 1e5) == 5
    # below 0.1 % per item the fleet count decides
    assert fmea.frequency_rating(5e-4, 1e5) == 4      # 50 expected
    assert fmea.frequency_rating(5e-5, 1e5) == 3      # 5 expected
    assert fmea.frequency_rating(5e-6, 1e5) == 2      # 0.5 expected
    assert fmea.frequency_rating(0.0, 1e5) == 1


def test_monitoring_rating_bands():
    assert fmea.monitoring_rating(1.0) == 1
    assert fmea.monitoring_rating(0.995) == 2
    assert fmea.monitoring_rating(0.97) == 3
    assert fmea.monitoring_rating(0.76) == 6
    assert fmea.monitoring_rating(0.13) == 9
    assert fmea.monitoring_rating(0.0) == 10


def test_life_probability_and_score():
    assert fmea.life_probability(0.01, 5) == pytest.approx(1 - math.exp(-0.05))
    t = fmea.score([{"severity": 5, "p_item": 0.05, "fleet_items": 1e5, "monitored": 0.97},
                    {"severity": 10, "p_item": 1e-6, "fleet_items": 2e4, "monitored": 0.066}])
    assert list(t.F) == [8, 2] and list(t.M) == [3, 10] and set(t.AP) <= {"H", "M", "L", "n/a"}
    assert list(t.RPN) == [120, 200]


def test_ure_rate_round_trip():
    bits = 17 * 20e12 * 8
    rate = fmea.ure_rate_for(0.95, bits)
    assert redundancy.ure_probability(17 * 20, rate) == pytest.approx(0.05, rel=1e-6)

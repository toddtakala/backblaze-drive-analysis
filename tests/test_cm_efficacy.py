import duckdb
import numpy as np
import pandas as pd
import pytest

from bbrel import cm_efficacy as cm


def test_km_cdf_without_censoring_is_the_empirical_cdf():
    t = np.array([1, 2, 2, 5, 9])
    F = cm.km_cdf(t, np.ones(5, bool), [0, 1, 2, 4, 9, 20])
    assert F == pytest.approx([0, 0.2, 0.6, 0.6, 1.0, 1.0])


def test_km_cdf_censoring_and_interval():
    # one drive censored at 3 leaves 3 at risk at day 4: F(4) = 1 - (4/5)(2/3)
    t = np.array([2, 3, 4, 6, 8])
    e = np.array([True, False, True, False, False])
    F, lo, hi = cm.km_cdf(t, e, [4], ci=True)
    assert F[0] == pytest.approx(1 - 0.8 * 2 / 3)
    assert lo[0] < F[0] < hi[0]


def test_poll_lead_grid_single_alarm_day():
    # one failure on day 100, its only alarm on day 90; a second failure never alarms
    fa = pd.DataFrame({"serial_number": ["a"], "day": [90], "fail_day": [100]})
    fdays = pd.Series({"a": 100, "b": 200})
    g = cm.poll_lead_grid(fa, 2, fdays, polls=(1, 7), leads=(1, 10, 11)).set_index(["poll_every_d", "min_lead_d"])
    assert g.loc[(1, 10), "catch"] == pytest.approx(0.5)
    assert g.loc[(1, 11), "catch"] == 0
    assert g.loc[(7, 1), "catch"] == pytest.approx(0.5 / 7)     # read on 1 of 7 poll phases


def test_poll_lead_grid_persistent_alarm_is_robust_to_polling():
    days = np.arange(50, 100)
    fa = pd.DataFrame({"serial_number": "a", "day": days, "fail_day": 100})
    g = cm.poll_lead_grid(fa, 1, pd.Series({"a": 100}), polls=(30,), leads=(1,))
    assert g["catch"].iloc[0] == pytest.approx(1.0)


def test_false_alarm_scale():
    assert cm.false_alarm_scale(0.01, 0.02, 5)["scale"] == 1.0
    r = cm.false_alarm_scale(0.2, 0.0, 5.0)           # x = 1: q = 1 - (1 - e^-1)
    assert r["q"] == pytest.approx(np.exp(-1))
    # small hazard: q ~ hH/2, the average remaining horizon times the hazard
    assert cm.false_alarm_scale(0.001, 0.0, 5.0)["q"] == pytest.approx(0.0025, rel=1e-2)


def test_post_alarm_hazard_counts_exposure_by_bin():
    inc = pd.DataFrame({"t": [10, 100, 400], "event": [True, False, False]})
    h = cm.post_alarm_hazard(inc, bins=(0, 30, 365)).set_index("from_d")
    assert h.loc[0, "failures"] == 1 and h.loc[30, "failures"] == 0
    assert h.loc[0, "drive_years"] == pytest.approx((10 + 30 + 30) / 365.25)
    assert h.loc[30, "drive_years"] == pytest.approx((70 + 335) / 365.25)


def test_post_alarm_risk_breakeven():
    inc = pd.DataFrame({"t": [10, 20, 400, 400, 400], "event": [True, True, False, False, False]})
    r = cm.post_alarm_risk(inc, None, base_rate=0.0).iloc[0]
    assert r.p_fail == pytest.approx(0.4)
    assert r.breakeven_cf_cp == pytest.approx(2.5)
    assert r.breakeven_lo <= r.breakeven_cf_cp <= r.breakeven_hi


def _pol(con, rows):
    cols = ["serial_number", "model", "manufacturer", "day", "fail_day", "policy_high_medium_media",
            "pending_or_offline", "reported_uncorrectable", "realloc_level"]
    df = pd.DataFrame(rows, columns=cols)
    con.register("pol_df", df)
    con.execute("CREATE OR REPLACE TEMP TABLE pol AS SELECT * FROM pol_df")


def test_summarize_and_score_failures():
    con = duckdb.connect()
    D0 = 0
    rows = []
    # a: fails on day 200, reallocation level from 150, alarm (growth) from 160 -> caught, lead 40
    rows += [("a", "M1", "X", d, 200, d >= 160, False, False, d >= 150) for d in range(D0, 201)]
    # b: fails on day 200, no media error before the failure day -> silent
    rows += [("b", "M1", "X", d, 200, d == 200, d == 200, False, d == 200) for d in range(D0, 201)]
    # c: never fails, alarms from day 100 (pending), observed to day 300
    rows += [("c", "M1", "X", d, None, d >= 100, d >= 100, False, False) for d in range(D0, 301)]
    # d: alarm already on at entry
    rows += [("d", "M1", "X", d, None, True, True, False, False) for d in range(D0, 301)]
    _pol(con, rows)
    drv, fa = cm.summarize_drives(con)
    drv = drv.set_index("serial_number")
    assert drv.loc["a", "first_alarm"] == 160 and drv.loc["a", "media_before_fail"]
    assert not drv.loc["b", "media_before_fail"]
    assert drv.loc["d", "alarm_at_entry"]
    f = cm.failures(drv.reset_index(), D0).set_index("serial_number")
    assert f.loc["a", "caught"] and f.loc["a", "lead_d"] == 40
    assert not f.loc["b", "caught"] and f.loc["b", "silent"]
    t = cm.catch_table(f.reset_index(), "model").iloc[0]
    assert t["catch"] == 0.5 and t.silent_share == 0.5 and t.warned_not_alarmed_share == 0
    inc = cm.incident_alarms(drv.reset_index(), D0).set_index("serial_number")
    assert set(inc.index) == {"a", "c"}                 # d alarmed on entry
    assert inc.loc["c", "t"] == 200 and not inc.loc["c", "event"]
    assert inc.loc["c", "kind"] == "pending / uncorrectable"
    assert inc.loc["a", "kind"] == "reallocation growth only"
    assert set(fa.serial_number) == {"a"} and fa.day.max() == 199


def test_weekday_test_same_pattern():
    days = np.arange(0, 700)
    f = pd.DataFrame({"fail_day": np.r_[days, days], "caught": np.r_[np.ones(700, bool), np.zeros(700, bool)]})
    f["silent"] = ~f.caught
    # a failure that warned but never reached the alarm is neither, and is left out
    f = pd.concat([f, pd.DataFrame({"fail_day": [3], "caught": [False], "silent": [False]})], ignore_index=True)
    r = cm.weekday_test(f)
    assert r["p_value"] == pytest.approx(1.0)
    assert r["weekend_share"]["caught"] == pytest.approx(2 / 7)

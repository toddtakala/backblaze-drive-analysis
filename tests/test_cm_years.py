"""Condition monitoring over the full history: out-of-sample alarm limits by year, a fixed alarm follow-up,
and records that end at the first failure."""
import duckdb
import numpy as np
import pandas as pd

from bbrel import alarms, policy_sim

D = lambda s: int(np.datetime64(s, "D").astype(np.int64))  # noqa: E731


def _write(tmp_path, rows, drives):
    con = duckdb.connect()
    con.register("dd_df", pd.DataFrame(rows))
    con.execute(f"COPY (SELECT (DATE '1970-01-01' + date_i::INTEGER) AS date, * EXCLUDE (date_i) FROM dd_df) "
                f"TO '{tmp_path}/dd.parquet' (FORMAT parquet)")
    con.register("dr_df", pd.DataFrame(drives))
    con.execute(f"""COPY (SELECT serial_number, model, 'X' AS manufacturer, event,
                    DATE '1970-01-01' + fd::INTEGER AS first_date, DATE '1970-01-01' + ld::INTEGER AS last_date,
                    (ld - fd + 1)::INTEGER AS drive_days FROM dr_df) TO '{tmp_path}/drives.parquet' (FORMAT parquet)""")


def _row(s, t, realloc=0.0, pending=0.0, failure=False):
    return {"date_i": t, "serial_number": s, "model": "M", "failure": failure, "datacenter": None,
            "reallocated_sectors": realloc, "pending_sectors": pending, "offline_uncorrectable": 0.0,
            "reported_uncorrectable": None, "udma_crc_errors": 0.0, "load_cycle_count": 0.0, "temperature_c": 30.0}


def test_yearly_limits_come_only_from_earlier_years(tmp_path):
    # 2017-18: drive A has 5 reallocated sectors on half its days, so the 90th percentile is 5 and RED/YELLOW
    # need > 5. 2018-19: drive B shows 3 before failing: an alarm under in-sample limits over both years
    # (p90 = 0 there) but not under 2017-18's limits.
    t0, t1 = D("2017-10-01"), D("2018-10-01")
    rows = [_row("A", t, realloc=5.0 if t % 2 else 0.0) for t in range(t0, t1)]
    rows += [_row("B", t, realloc=3.0 if t >= t1 + 50 else 0.0, failure=(t == t1 + 60)) for t in range(t1, t1 + 61)]
    clean = [f"C{k}" for k in range(5)]  # enough clean drive-days that the 90th percentile over both years is 0
    rows += [_row(c, t) for c in clean for t in range(t1, t1 + 365)]
    _write(tmp_path, rows, [{"serial_number": "A", "model": "M", "event": False, "fd": t0, "ld": t1 - 1},
                            {"serial_number": "B", "model": "M", "event": True, "fd": t1, "ld": t1 + 60}]
           + [{"serial_number": c, "model": "M", "event": False, "fd": t1, "ld": t1 + 364} for c in clean])
    con = alarms.connect()
    alarms.build(con, tmp_path / "dd.parquet", tmp_path / "drives.parquet", min_model_days=100)
    r = alarms.score_by_year(con, [2018], min_model_days=100).set_index("level")
    assert r.loc["yellow", "failures"] == 1 and r.loc["yellow", "caught"] == 0
    assert r.loc["yellow", "flag_rate"] == 0
    # the same failure with limits fitted on everything is caught (p90 = 0, so any error alarms)
    s = alarms.score(con, "yellow")
    assert int(s.caught.iloc[0]) == 1


def test_rows_after_the_first_failure_are_dropped(tmp_path):
    t1 = D("2019-01-01")
    rows = [_row("B", t, pending=4.0 if t > t1 + 10 else 0.0, failure=(t == t1 + 10)) for t in range(t1, t1 + 40)]
    _write(tmp_path, rows, [{"serial_number": "B", "model": "M", "event": True, "fd": t1, "ld": t1 + 10}])
    con = alarms.connect()
    alarms.build(con, tmp_path / "dd.parquet", tmp_path / "drives.parquet", min_model_days=1)
    assert con.execute("SELECT max(day), max(crit) FROM dd").fetchone() == (t1 + 10, 0)


def test_monitoring_params_fixed_follow_up(tmp_path):
    t0 = D("2018-01-01")
    end = t0 + 1000
    rows, drives = [], []

    def drive(s, ld, event, alarm_day=None):
        for t in range(t0, ld + 1):
            rows.append(_row(s, t, pending=1.0 if alarm_day is not None and t >= alarm_day else 0.0,
                             failure=event and t == ld))
        drives.append({"serial_number": s, "model": "M", "event": event, "fd": t0, "ld": ld})

    drive("near", t0 + 200, True, alarm_day=t0 + 150)      # alarm 50 d before failure: caught
    drive("far", t0 + 900, True, alarm_day=t0 + 100)       # alarm 800 d before failure: a false alarm, not a catch
    drive("quiet", end, False, alarm_day=t0 + 300)         # alarm, never fails: false alarm
    drive("late", end, False, alarm_day=end - 100)         # alarm too close to the end to judge: not counted
    drive("none", end, False)
    _write(tmp_path, rows, drives)
    m = policy_sim.monitoring_params(tmp_path / "dd.parquet", tmp_path / "drives.parquet", follow_up_d=365)
    assert m.failures == 2 and m.caught == 1 and list(m.lead_days) == [50.0]
    cutoff = end - 365
    dy = sum(min(ld, cutoff) - t0 + 1 for ld in (t0 + 200, t0 + 900, end, end, end)) / 365.25
    assert np.isclose(m.false_alarm_rate, 2 / dy)
    old = policy_sim.monitoring_params(tmp_path / "dd.parquet", tmp_path / "drives.parquet")
    assert old.caught == 2  # without a follow-up the alarm 800 days ahead counts as a catch


def test_yearly_prediction_splits():
    from bbrel import predict
    rng = np.random.default_rng(0)
    dates = pd.date_range("2016-10-01", "2020-09-30", freq="D").date
    n = len(dates) * 30
    df = pd.DataFrame({"date": np.repeat(dates, 30), "serial_number": np.tile([f"s{k}" for k in range(30)], len(dates)),
                       "manufacturer": "Seagate", "capacity_tb": 8.0})
    for c in predict.SMART + [f"d7_{c}" for c in predict.DELTA]:
        df[c] = 0.0
    df["label"] = rng.random(n) < 0.02
    df.loc[df.label, "reallocated_sectors"] = 5.0
    df["fail_date"] = pd.NaT
    df["weight"] = 1.0
    r = predict.yearly_eval(df, [2019, 2020], train_years=3)
    assert list(r.study_year) == [2019]  # 2020-21 has no data
    assert r.train.iloc[0] == "2016-10-01 – 2019-09-23" and r.test.iloc[0] == "2019-10-01 – 2020-09-24"
    assert r.rule_recall.iloc[0] == 1.0 and r.gbm_pr_auc.iloc[0] > 0.9


def test_the_rule_in_use_ignores_reallocated_growth(tmp_path):
    """Growth alone raises an alarm only under the rule plus growth; a pending sector raises one under both."""
    t0 = D("2018-01-01")
    rows, drives = [], []
    for s, extra in (("grew", lambda t: {"realloc": 8.0 if t >= t0 + 20 else 0.0}), ("pending", lambda t: {"pending": 1.0 if t >= t0 + 30 else 0.0}), ("clean", lambda t: {})):
        rows += [_row(s, t, **extra(t)) for t in range(t0, t0 + 60)]
        drives.append({"serial_number": s, "model": "M", "event": False, "fd": t0, "ld": t0 + 59})
    _write(tmp_path, rows, drives)
    paths = tmp_path / "dd.parquet", tmp_path / "drives.parquet"
    days = lambda growth: policy_sim.first_alarms(*paths, growth=growth).set_index("serial_number").first_alarm.astype(float)  # noqa: E731
    plus, use = days(True), days(False)
    assert plus["grew"] == t0 + 20 and np.isnan(use["grew"])
    assert plus["pending"] == use["pending"] == t0 + 30
    assert np.isnan(plus["clean"]) and np.isnan(use["clean"])

"""prep.build: a drive's life record ends at its first failure; daily counts stay raw."""
import datetime as dt

import duckdb
import pandas as pd

from bbrel import prep


def test_life_ends_at_first_failure_but_daily_counts_stay_raw(tmp_path):
    d0 = dt.date(2024, 1, 1)
    rows = []
    for k in range(10):
        day = d0 + dt.timedelta(days=k)
        # A fails on day 3 and goes on reporting to day 9; B never fails
        rows.append((day, "A", "ST16000NM001G", 16e12, k == 3, "phx1", 1000.0 + 24 * k, 30.0))
        rows.append((day, "B", "ST16000NM001G", 16e12, False, "phx1", 5000.0 + 24 * k, 30.0))
    con = duckdb.connect()
    df = pd.DataFrame(rows, columns=["date", "serial_number", "model", "capacity_bytes", "failure", "datacenter",
                                     "power_on_hours", "temperature_c"])
    con.register("df", df)
    con.execute(f"COPY (SELECT date::DATE AS date, * EXCLUDE (date), capacity_bytes::BIGINT AS capacity_bytes FROM df) "
                f"TO '{tmp_path}/dd.parquet' (FORMAT parquet)")
    prep.build(tmp_path / "dd.parquet", tmp_path)
    drv = pd.read_parquet(tmp_path / "drives.parquet").set_index("serial_number")
    assert bool(drv.loc["A", "event"]) and drv.loc["A", "drive_days"] == 4
    assert pd.Timestamp(drv.loc["A", "last_date"]).date() == d0 + dt.timedelta(days=3)
    assert abs(drv.loc["A", "exit_age_d"] - (1000 / 24 + 4)) < 1e-9
    assert not bool(drv.loc["B", "event"]) and drv.loc["B", "drive_days"] == 10
    daily = pd.read_parquet(tmp_path / "daily_counts.parquet")
    assert daily.drives.sum() == 20 and daily.failures.sum() == 1


def test_counter_rollover_is_not_a_reset(tmp_path):
    d0 = dt.date(2024, 1, 1)
    rows = []
    for k in range(10):
        day = d0 + dt.timedelta(days=k)
        # W wraps at 78,156 h between days 4 and 5; R has a real reset (a 3,000 h drop)
        rows.append((day, "W", "ST8000NM0055", 8e12, False, "phx1", (78_060.0 + 24 * k) % 78_156, 30.0))
        rows.append((day, "R", "ST8000NM0055", 8e12, False, "phx1", 5000.0 + 24 * k - (3000 if k >= 5 else 0), 30.0))
    con = duckdb.connect()
    df = pd.DataFrame(rows, columns=["date", "serial_number", "model", "capacity_bytes", "failure", "datacenter",
                                     "power_on_hours", "temperature_c"])
    con.register("df", df)
    con.execute(f"COPY (SELECT date::DATE AS date, * EXCLUDE (date), capacity_bytes::BIGINT AS capacity_bytes FROM df) "
                f"TO '{tmp_path}/dd.parquet' (FORMAT parquet)")
    prep.build(tmp_path / "dd.parquet", tmp_path)
    drv = pd.read_parquet(tmp_path / "drives.parquet").set_index("serial_number")
    assert not bool(drv.loc["W", "had_reset"]) and bool(drv.loc["R", "had_reset"])
    assert abs(drv.loc["W", "exit_age_d"] - (78_060 / 24 + 10)) < 1e-9   # age keeps counting through the wrap

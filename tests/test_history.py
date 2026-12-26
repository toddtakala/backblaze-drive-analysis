import zipfile
from pathlib import Path

import duckdb
import pytest

from bbrel import history

OLD = "date,serial_number,model,capacity_bytes,failure,smart_5_raw,smart_9_raw\n"
NEW = "date,serial_number,model,capacity_bytes,failure,datacenter,smart_5_raw,smart_9_raw,smart_194_raw\n"


def make_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return path


def test_period_covers_years_and_quarters():
    assert history.period("data_2014") == ("2014-01-01", "2014-12-31")
    assert history.period("data_Q1_2016") == ("2016-01-01", "2016-03-31")
    assert history.period("data_Q4_2025") == ("2025-10-01", "2025-12-31")
    with pytest.raises(ValueError):
        history.period("data_Q5_2020")
    names = ["data_Q1_2016", "data_2013", "data_Q4_2015", "data_2015"]
    assert sorted(names, key=history.sort_key)[0] == "data_2013"


def test_load_casts_fills_missing_columns_and_counts_problems(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "history"
    raw.mkdir()
    make_zip(raw / "data_2013.zip", {
        "2013/2013-04-10.csv": OLD + "2013-04-10,A1, ST3000 ,3000,0,0,100\n2013-04-10,A2,ST3000,3000,1,8,200\n",
        "2013/2013-04-11.csv": OLD + "2013-04-11,A1,ST3000,3000,0,,124\n2013-04-11,,ST3000,3000,0,0,5\n"
                                     "2013-04-11,A1,ST3000,3000,0,0,124\n2014-01-01,A3,ST3000,oops,0,0,1\n",
        "__MACOSX/2013/._2013-04-10.csv": "junk",
        "2013/readme.txt": "not data",
    })
    m = history.load_new(raw, out)
    e = m["data_2013"]
    assert (e["csv_files"], e["raw_rows"], e["rows"], e["rows_dropped"]) == (2, 6, 4, 1)
    assert (e["days"], e["failures"], e["duplicate_drive_days"], e["duplicates_removed"]) == (3, 1, 1, 1)
    assert e["rows_outside_period"] == 1 and e["failed_casts"] == 1
    assert "datacenter" in e["missing_columns"] and "smart_194_raw" in e["missing_columns"]
    assert (e["rows_dated_unlike_their_file"], e["capacities_missing"], e["dates_reformatted"]) == (1, 1, 0)
    assert len(history.problems(e)) == 5
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{out}/data_2013.parquet'").fetchall()]
    assert cols == list(history.COLUMNS)
    row = con.execute(f"SELECT model, datacenter, temperature_c, reallocated_sectors, failure FROM '{out}/data_2013.parquet' "
                      "WHERE serial_number = 'A2'").fetchone()
    assert row == ("ST3000", None, None, 8.0, True)
    assert not list(out.glob(".*")) and not list(out.glob("*.part"))


def test_load_is_incremental_and_reloads_a_changed_archive(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "history"
    raw.mkdir()
    make_zip(raw / "data_Q1_2026.zip", {"2026-01-01.csv": NEW + "2026-01-01,B1,WD,1,0,phx1,0,1,30\n"})
    first = history.load_new(raw, out)["data_Q1_2026"]
    stamp = (out / "data_Q1_2026.parquet").stat().st_mtime_ns
    history.load_new(raw, out)
    assert (out / "data_Q1_2026.parquet").stat().st_mtime_ns == stamp
    make_zip(raw / "data_Q1_2026.zip", {"2026-01-01.csv": NEW + "2026-01-01,B1,WD,1,0,phx1,0,1,30\n2026-01-01,B2,WD,1,1,phx1,0,1,31\n"})
    again = history.load_new(raw, out)["data_Q1_2026"]
    assert (first["rows"], again["rows"], again["failures"]) == (1, 2, 1)
    assert history.problems(again) == [] and again["missing_columns"] == sorted(
        s for s, _ in history.COLUMNS.values() if s.startswith("smart_") and s not in ("smart_5_raw", "smart_9_raw", "smart_194_raw"))


def test_verify_names_the_column_that_differs(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "history"
    raw.mkdir()
    make_zip(raw / "data_Q1_2026.zip", {"2026-01-01.csv": NEW + "2026-01-01,B1,WD,1,0,phx1,0,1,30\n2026-01-01,B2,WD,1,1,phx1,4,1,31\n"})
    history.load_new(raw, out)
    study = tmp_path / "study.parquet"
    con = duckdb.connect()
    con.execute(f"COPY (SELECT * FROM '{out}/data_Q1_2026.parquet') TO '{study}' (FORMAT parquet)")
    assert history.verify(study, out)["differences"] == {}
    con.execute(f"COPY (SELECT * REPLACE (reallocated_sectors + 1 AS reallocated_sectors) FROM '{out}/data_Q1_2026.parquet') TO '{study}' (FORMAT parquet)")
    assert list(history.verify(study, out)["differences"]) == ["reallocated_sectors_sum"]


def test_a_file_saved_from_a_spreadsheet_is_repaired(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "history"
    raw.mkdir()
    make_zip(raw / "data_Q1_2018.zip", {
        "2018-02-24.csv": OLD + "2018-02-24,Z1,ST4000,4000787030016,0,0,10\n2018-02-24,Z2,ST8000,8001563222016,0,0,10\n",
        "2018-02-25.csv": OLD + "2/25/18,Z1,ST4000,4.00079E+12,0,0,34\n2/25/18,Z2,ST8000,8.00156E+12,1,0,34\n",
    })
    e = history.load_new(raw, out)["data_Q1_2018"]
    assert (e["dates_reformatted"], e["capacities_rounded"], e["null_dates"], e["failed_casts"]) == (2, 2, 0, 0)
    assert history.problems(e) == []
    got = duckdb.connect().execute(f"SELECT date::VARCHAR, serial_number, capacity_bytes, failure FROM '{out}/data_Q1_2018.parquet' "
                                   "WHERE date = DATE '2018-02-25' ORDER BY serial_number").fetchall()
    assert got == [("2018-02-25", "Z1", 4000787030016, False), ("2018-02-25", "Z2", 8001563222016, True)]


def test_a_daily_file_that_copies_another_day_is_dropped_and_the_gap_is_listed(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "history"
    raw.mkdir()
    day = lambda d: NEW + f"{d},C1,WD,1,0,phx1,0,1,30\n{d},C2,WD,1,1,phx1,0,1,30\n"
    make_zip(raw / "data_Q4_2022.zip", {"2022-12-09.csv": day("2022-12-09"), "2022-12-10.csv": day("2022-12-11"),
                                        "2022-12-11.csv": day("2022-12-11")})
    e = history.load_new(raw, out)["data_Q4_2022"]
    assert (e["rows"], e["days"], e["failures"], e["duplicate_drive_days"], e["duplicates_removed"]) == (4, 2, 2, 2, 2)
    assert history.gaps(out) == ["2022-12-10"]


def write_history(out: Path, rows: list[tuple]) -> None:
    """rows: (date, serial, power_on_hours, temperature, failure) -> one archive Parquet with every column."""
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("CREATE TABLE t (date DATE, serial_number VARCHAR, poh DOUBLE, temp DOUBLE, failure BOOLEAN)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?)", rows)
    cols = []
    for name, (_, typ) in history.COLUMNS.items():
        expr = {"date": "date", "serial_number": "serial_number", "failure": "failure", "model": "'ST8000'",
                "capacity_bytes": "8000000000000", "datacenter": "'phx1'", "power_on_hours": "poh",
                "temperature_c": "temp"}.get(name, "NULL")
        cols.append(f"{expr}::{typ} AS {name}")
    con.execute(f"COPY (SELECT {', '.join(cols)} FROM t) TO '{out}/data_Q1_2026.parquet' (FORMAT parquet)")


def test_combine_nulls_smart_only_on_a_scrambled_day(tmp_path):
    import datetime as dt
    out, dest = tmp_path / "history", tmp_path / "processed" / "drive_days.parquet"
    d0 = dt.date(2026, 1, 1)
    rows = []
    for i in range(20):
        base = 1000 * (i + 1)
        for k in range(5):
            poh = base + 24 * k
            if k == 2 and i < 18:      # day 3: 90 % of drives carry another drive's hours
                poh = 1000 * ((i + 7) % 20 + 1)
            rows.append((d0 + dt.timedelta(days=k), f"S{i}", poh, 30.0, i == 0 and k == 4))
    write_history(out, rows)
    r = history.combine(out, dest, memory="1GB", threads=1)
    assert [b["date"] for b in r["scrambled_days"]] == ["2026-01-03"]
    assert (r["rows"], r["days"], r["failures"]) == (100, 5, 1)
    con = duckdb.connect()
    by_day = dict(con.execute(f"SELECT date::VARCHAR, count(power_on_hours) + count(temperature_c) FROM '{dest}' GROUP BY 1").fetchall())
    assert by_day == {"2026-01-01": 40, "2026-01-02": 40, "2026-01-03": 0, "2026-01-04": 40, "2026-01-05": 40}
    assert not dest.with_suffix(".parquet.part").exists()


def test_combine_leaves_a_counter_reset_alone(tmp_path):
    import datetime as dt
    out, dest = tmp_path / "history", tmp_path / "processed" / "drive_days.parquet"
    d0 = dt.date(2026, 1, 1)
    # every drive's counter rolls over on day 3 and stays low: a reset, not a scrambled file
    rows = [(d0 + dt.timedelta(days=k), f"S{i}", (78000 + 24 * k) if k < 2 else 24 * (k - 2), 30.0, False)
            for i in range(10) for k in range(5)]
    write_history(out, rows)
    assert history.combine(out, dest, memory="1GB", threads=1)["scrambled_days"] == []


def test_combine_keeps_only_models_in_the_named_archive(tmp_path):
    out, dest = tmp_path / "history", tmp_path / "processed" / "drive_days.parquet"
    out.mkdir()
    con = duckdb.connect()
    def archive(name, rows):
        sel = ", ".join(f"{ {'date': 'd', 'serial_number': 's', 'model': 'm', 'failure': 'f'}.get(c, 'NULL')}::{t} AS {c}"
                        for c, (_, t) in history.COLUMNS.items())
        vals = ", ".join(f"(DATE '{d}', '{s}', '{m}', {f})" for d, s, m, f in rows)
        con.execute(f"COPY (SELECT {sel} FROM (VALUES {vals}) v(d, s, m, f)) TO '{out}/{name}.parquet' (FORMAT parquet)")
    archive("data_2015", [("2015-01-01", "A", "HGST HUH721212ALN604", True), ("2015-01-01", "B", "ST4000DM000", True),
                          ("2015-01-02", "C", "WDC WUH721816ALE6L4", False)])
    archive("data_Q3_2026", [("2026-07-01", "D", "HUH721212ALN604", False), ("2026-07-01", "E", "WUH721816ALE6L4", False)])
    r = history.combine(out, dest, memory="1GB", threads=1, models_from="data_Q3_2026")
    assert r["models"] == ["HUH721212ALN604", "WUH721816ALE6L4"]
    kept = sorted(x[0] for x in duckdb.connect().execute(f"SELECT serial_number FROM '{dest}'").fetchall())
    assert kept == ["A", "C", "D", "E"] and r["failures"] == 1

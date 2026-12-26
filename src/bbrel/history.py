"""Load every published Drive Stats archive into Parquet, one archive at a time.

`bbrel.ingest` reads the study's four quarters in one pass. This module builds the full history
(2013 onward) beside it without touching that file:

  * Each zip in data/raw/ becomes one Parquet file in data/history/, with the same columns and
    types as data/processed/drive_days.parquet. Only one archive's CSVs are on disk at a time.
  * The run is incremental: an archive whose zip hasn't changed (same size and SHA-256) is skipped.
  * The file layout changed over the years (85 columns in 2013, about 197 now; no datacenter
    column at first), so every column is read as text and cast, and a column an archive lacks
    is written as NULL.
  * Every load is checked, and the results are kept in data/history/manifest.json: rows, days,
    failures, rows dropped, duplicate drive-days, values that failed to cast, and dates outside
    the archive's own period.

    python -m bbrel.history              # load whatever is new in data/raw/
    python -m bbrel.history --verify     # compare the study's quarters with drive_days.parquet
    python -m bbrel.history --combine    # every archive -> one data/processed/drive_days.parquet
    python -m bbrel.history --combine --models-from data_Q3_2026   # only the models still reporting then
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import duckdb

from .ingest import SMART_RAW
from .prep import CANONICAL_MODEL_SQL

RAW, OUT = Path("data/raw"), Path("data/history")
MANIFEST = "manifest.json"
VERSION = 2  # raise when the loading rules change, so every archive is reloaded
# output column -> (source column, type)
COLUMNS = {
    "date": ("date", "DATE"),
    "serial_number": ("serial_number", "VARCHAR"),
    "model": ("model", "VARCHAR"),
    "capacity_bytes": ("capacity_bytes", "BIGINT"),
    "failure": ("failure", "BOOLEAN"),
    "datacenter": ("datacenter", "VARCHAR"),
    **{name: (f"smart_{k}_raw", "DOUBLE") for k, name in SMART_RAW.items()},
}


# A few daily files were saved from a spreadsheet: dates as 2/25/18, and capacities rounded to
# 4.00079E+12. The date is read in either form. A rounded capacity is replaced with the exact
# value the same drive reports on other days of the archive.
DATE_SQL = "coalesce(try_cast(date AS DATE), try_strptime(date, '%m/%d/%y')::DATE)"
FILE_DATE_SQL = r"regexp_extract(filename, '(\d{4}-\d{2}-\d{2})\.csv$', 1)::DATE"


def period(name: str) -> tuple[str, str]:
    """First and last date an archive should cover: data_2014 -> the year, data_Q3_2026 -> the quarter."""
    if m := re.fullmatch(r"data_(\d{4})", name):
        return f"{m[1]}-01-01", f"{m[1]}-12-31"
    if m := re.fullmatch(r"data_Q([1-4])_(\d{4})", name):
        q, y = int(m[1]), m[2]
        end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[q]
        return f"{y}-{3 * q - 2:02d}-01", f"{y}-{end}"
    raise ValueError(f"unrecognized archive name: {name}")


def sort_key(name: str) -> tuple[int, int]:
    start, _ = period(name)
    return int(start[:4]), int(start[5:7])


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_csvs(zip_path: Path, dest: Path) -> int:
    """Unpack only the daily CSVs, flat, by base name. Returns how many were written."""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            base = Path(info.filename).name
            if info.is_dir() or "__MACOSX" in info.filename or not re.fullmatch(r"\d{4}-\d{2}-\d{2}\.csv", base):
                continue
            with z.open(info) as src, open(dest / base, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n += 1
    return n


def select_sql(present: set[str]) -> tuple[str, str]:
    """The SELECT list that casts each column, and an expression counting values that failed to cast."""
    cols, bad = [], []
    for out, (src, typ) in COLUMNS.items():
        if src not in present:
            cols.append(f"NULL::{typ} AS {out}")
        elif out == "date":
            cols.append(f"{DATE_SQL} AS date")
            bad.append(f"(date IS NOT NULL AND date <> '' AND {DATE_SQL} IS NULL)")
        elif out == "capacity_bytes":
            cols.append("CASE WHEN capacity_bytes ILIKE '%e%' THEN fix.exact_capacity ELSE try_cast(capacity_bytes AS BIGINT) END AS capacity_bytes")
            bad.append("(capacity_bytes IS NOT NULL AND capacity_bytes <> '' AND try_cast(capacity_bytes AS DOUBLE) IS NULL)")
        elif out == "model":
            cols.append("trim(model) AS model")
        elif out == "failure":
            cols.append("try_cast(failure AS TINYINT)::BOOLEAN AS failure")
            bad.append("(failure IS NOT NULL AND failure <> '' AND try_cast(failure AS TINYINT) IS NULL)")
        elif typ == "VARCHAR":
            cols.append(f"src.{src} AS {out}")
        else:
            cols.append(f"try_cast({src} AS {typ}) AS {out}")
            bad.append(f"({src} IS NOT NULL AND {src} <> '' AND try_cast({src} AS {typ}) IS NULL)")
    return ",\n  ".join(cols), " + ".join(f"{b}::INT" for b in bad)


def load_archive(zip_path: Path, out_dir: Path, memory: str = "12GB", threads: int = 6) -> dict:
    name = zip_path.stem
    start, end = period(name)
    out_path = out_dir / f"{name}.parquet"
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{name}-") as tmp:
        files = extract_csvs(zip_path, Path(tmp))
        if files == 0:
            raise RuntimeError(f"{zip_path}: no daily CSV files found")
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory}'; SET threads={threads}; SET temp_directory='{tmp}/duck';")
        con.execute(f"CREATE VIEW src AS SELECT * FROM read_csv('{tmp}/*.csv', header=true, union_by_name=true, "
                    "all_varchar=true, filename=true)")
        src = "src"
        present = {r[0] for r in con.execute("DESCRIBE src").fetchall()}
        missing = sorted(s for s, _ in COLUMNS.values() if s not in present)
        cols, bad = select_sql(present)
        keep = "serial_number IS NOT NULL AND model IS NOT NULL"
        raw_rows, dropped, bad_casts, odd_dates, wrong_file, rounded = con.execute(
            f"""SELECT count(*), count(*) FILTER (WHERE NOT ({keep})), coalesce(sum({bad}), 0),
                       count(*) FILTER (WHERE try_cast(date AS DATE) IS NULL AND {DATE_SQL} IS NOT NULL),
                       count(*) FILTER (WHERE {DATE_SQL} IS DISTINCT FROM {FILE_DATE_SQL}),
                       count(*) FILTER (WHERE capacity_bytes ILIKE '%e%') FROM src""").fetchone()
        # exact capacity per drive, needed only when some values were rounded
        con.execute("CREATE TEMP TABLE fix AS SELECT serial_number, mode(try_cast(capacity_bytes AS BIGINT)) AS exact_capacity "
                    "FROM src WHERE " + ("capacity_bytes NOT ILIKE '%e%'" if rounded else "false") + " GROUP BY serial_number")
        src = "src LEFT JOIN fix USING (serial_number)"
        part = out_path.with_suffix(".parquet.part")
        con.execute(f"COPY (SELECT {cols} FROM {src} WHERE {keep}) TO '{part}' (FORMAT parquet, COMPRESSION zstd)")
        rows, days, fails, first, last, outside, null_dates, null_cap = con.execute(
            f"""SELECT count(*), count(DISTINCT date), coalesce(sum(failure::INT), 0), min(date), max(date),
                       count(*) FILTER (WHERE date < DATE '{start}' OR date > DATE '{end}'),
                       count(*) FILTER (WHERE date IS NULL), count(*) FILTER (WHERE capacity_bytes IS NULL)
                FROM read_parquet('{part}')""").fetchone()
        dupes = con.execute(
            f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) n FROM read_parquet('{part}') GROUP BY date, serial_number HAVING n > 1)"
        ).fetchone()[0]
        removed = 0
        if dupes:
            # The same drive-day more than once, as when one daily file is a copy of another day's.
            # Keep one row for each, from the file named for that date when there is one.
            con.execute(f"""COPY (SELECT {cols} FROM {src} WHERE {keep}
                                  QUALIFY row_number() OVER (PARTITION BY {DATE_SQL}, serial_number
                                                             ORDER BY ({DATE_SQL} = {FILE_DATE_SQL}) DESC, filename) = 1)
                            TO '{part}' (FORMAT parquet, COMPRESSION zstd)""")
            kept, days, fails = con.execute(
                f"SELECT count(*), count(DISTINCT date), coalesce(sum(failure::INT), 0) FROM read_parquet('{part}')").fetchone()
            removed, rows = rows - kept, kept
        con.close()
        part.replace(out_path)
    return dict(archive=name, loader_version=VERSION, zip_bytes=zip_path.stat().st_size, zip_sha256=sha256_of(zip_path), csv_files=files,
                raw_rows=raw_rows, rows=rows, rows_dropped=dropped, days=days, failures=int(fails),
                first_date=str(first), last_date=str(last), rows_outside_period=outside, null_dates=null_dates,
                duplicate_drive_days=int(dupes), duplicates_removed=int(removed), failed_casts=int(bad_casts), dates_reformatted=odd_dates,
                rows_dated_unlike_their_file=wrong_file, capacities_rounded=rounded, capacities_missing=null_cap,
                missing_columns=missing,
                parquet_bytes=out_path.stat().st_size, seconds=round(time.time() - t0, 1))


def problems(entry: dict) -> list[str]:
    """What in a load needs a person to look. Empty when the archive is clean."""
    start, end = period(entry["archive"])
    out = []
    if entry["rows"] == 0:
        out.append("no rows")
    if entry["null_dates"]:
        out.append(f"{entry['null_dates']:,} rows without a date")
    if entry["rows_outside_period"]:
        out.append(f"{entry['rows_outside_period']:,} rows dated outside {start} to {end}")
    if entry["duplicate_drive_days"] != entry.get("duplicates_removed", 0):
        out.append(f"{entry['duplicate_drive_days']:,} duplicate drive-days")
    if entry["failed_casts"]:
        out.append(f"{entry['failed_casts']:,} values that would not cast")
    if entry.get("rows_dated_unlike_their_file"):
        out.append(f"{entry['rows_dated_unlike_their_file']:,} rows whose date differs from their file's name")
    if entry.get("capacities_missing"):
        out.append(f"{entry['capacities_missing']:,} rows without a capacity")
    if entry["rows_dropped"]:
        out.append(f"{entry['rows_dropped']:,} rows dropped for a missing serial number or model")
    return out


def read_manifest(out_dir: Path) -> dict:
    p = out_dir / MANIFEST
    return json.loads(p.read_text()) if p.exists() else {}


def gaps(out_dir: Path = OUT) -> list[str]:
    """Dates with no rows between the first and last day of the history."""
    con = duckdb.connect()
    return [str(r[0]) for r in con.execute(
        f"""WITH d AS (SELECT DISTINCT date FROM read_parquet('{out_dir}/data_*.parquet'))
            SELECT g::DATE FROM generate_series((SELECT min(date) FROM d), (SELECT max(date) FROM d), INTERVAL 1 DAY) t(g)
            WHERE g::DATE NOT IN (SELECT date FROM d) ORDER BY 1""").fetchall()]


def load_new(raw_dir: Path = RAW, out_dir: Path = OUT, only: list[str] | None = None, force: bool = False, **kw) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(out_dir)
    zips = sorted((z for z in raw_dir.glob("data_*.zip") if not only or z.stem in only), key=lambda z: sort_key(z.stem))
    for z in zips:
        old = read_manifest(out_dir).get(z.stem)
        if not force and old and old.get("loader_version") == VERSION and old["zip_bytes"] == z.stat().st_size and (out_dir / f"{z.stem}.parquet").exists() \
                and old["zip_sha256"] == sha256_of(z):
            continue
        entry = load_archive(z, out_dir, **kw)
        manifest = read_manifest(out_dir)  # another run may have added archives meanwhile
        manifest[z.stem] = entry
        ordered = dict(sorted(manifest.items(), key=lambda kv: sort_key(kv[0])))
        (out_dir / MANIFEST).write_text(json.dumps(ordered, indent=2) + "\n")
        notes = problems(entry)
        print(f"{z.stem}: {entry['rows']:,} drive-days, {entry['days']} days, {entry['failures']:,} failures, "
              f"{entry['parquet_bytes'] / 2**20:.0f} MB in {entry['seconds']:.0f}s" + (f"  CHECK: {'; '.join(notes)}" if notes else ""),
              flush=True)
    return read_manifest(out_dir)


def verify(study: Path, out_dir: Path = OUT) -> dict:
    """Compare the history with the study's drive_days.parquet over the study's own dates.

    Both sides are summarized column by column (count of values and their sum, or a hash for
    text), so a difference names the column it is in.
    """
    con = duckdb.connect()
    lo, hi = con.execute(f"SELECT min(date), max(date) FROM '{study}'").fetchone()
    aggs = ["count(*) AS rows"]
    for out, (_, typ) in COLUMNS.items():
        if typ == "DOUBLE" or typ == "BIGINT":
            aggs.append(f"count({out}) AS {out}_n")
            aggs.append(f"sum({out}::HUGEINT) AS {out}_sum" if typ == "BIGINT" else f"sum({out}) AS {out}_sum")
        elif typ == "BOOLEAN":
            aggs.append(f"sum({out}::INT) AS {out}_n")
        else:
            aggs.append(f"bit_xor(hash({out})) AS {out}_hash")
    q = "SELECT " + ", ".join(aggs) + " FROM {} WHERE date BETWEEN DATE '" + str(lo) + "' AND DATE '" + str(hi) + "'"
    def run(source: str) -> dict:
        cur = con.execute(q.format(source))
        return dict(zip([d[0] for d in cur.description], cur.fetchone()))

    a, b = run(f"'{study}'"), run(f"read_parquet('{out_dir}/data_*.parquet')")

    def same(x, y) -> bool:
        return x == y or (isinstance(x, float) and isinstance(y, float) and abs(x - y) <= 1e-9 * abs(x))

    diff = {k: (a[k], b[k]) for k in a if not same(a[k], b[k])}
    return dict(first=str(lo), last=str(hi), rows=int(a["rows"]), differences=diff)


# Share of a day's drives whose power-on hours disagree with both neighbouring days, above which
# that day's SMART values are taken to belong to other drives. The one such day, 2019-06-17
# (a file saved from a spreadsheet), has 94 %; no other day exceeds 1 %.
SCRAMBLED_SHARE = 0.10


def scrambled_days(con: duckdb.DuckDBPyConnection, source: str) -> list[tuple[str, int, float]]:
    """Days whose SMART columns are out of step with their serial numbers: (date, drives checked, share off)."""
    return [(str(d), n, s) for d, n, s in con.execute(f"""
        WITH x AS (SELECT date, power_on_hours p, lag(power_on_hours) OVER w lp, lead(power_on_hours) OVER w np,
                          lag(date) OVER w ld, lead(date) OVER w nd
                   FROM {source} WINDOW w AS (PARTITION BY serial_number ORDER BY date))
        SELECT date, count(*), avg((abs(p - lp - 24) > 48 AND abs(np - p - 24) > 48)::INT) AS off
        FROM x WHERE ld = date - 1 AND nd = date + 1 AND p IS NOT NULL AND lp IS NOT NULL AND np IS NOT NULL
        GROUP BY 1 HAVING off > {SCRAMBLED_SHARE} ORDER BY 1""").fetchall()]


def combine(out_dir: Path = OUT, dest: Path = Path("data/processed/drive_days.parquet"),
            memory: str = "48GB", threads: int = 16, models_from: str | None = None) -> dict:
    """Write every archive into one drive_days.parquet, in date order, for the study's pipeline.

    The archive files are kept as loaded; the one repair made here is to set the SMART values of a
    scrambled day to NULL. Its rows, and their failure flags, are kept: identity and failure columns
    on that day agree with the days around it.

    models_from, an archive name such as data_Q3_2026, keeps only the models that report in that
    archive, over their whole history. Names are compared in prep's canonical form, so a model
    logged with and without its vendor prefix in different years is kept under both spellings.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'; SET threads={threads}; SET preserve_insertion_order=false; "
                f"SET temp_directory='{dest.parent}/.duck';")
    src = f"read_parquet('{out_dir}/data_*.parquet')"
    bad = scrambled_days(con, src)
    smart = [c for c, (_, t) in COLUMNS.items() if c not in ("date", "serial_number", "model", "capacity_bytes", "failure", "datacenter")]
    dates = ", ".join(f"DATE '{d}'" for d, _, _ in bad) or "NULL"
    repl = ", ".join(f"CASE WHEN date IN ({dates}) THEN NULL ELSE {c} END AS {c}" for c in smart)
    where, models = "", []
    if models_from:
        canon = CANONICAL_MODEL_SQL
        models = [r[0] for r in con.execute(
            f"SELECT DISTINCT {canon} FROM read_parquet('{out_dir}/{models_from}.parquet') ORDER BY 1").fetchall()]
        con.execute(f"CREATE TEMP TABLE keep_models AS SELECT DISTINCT {canon} AS m FROM read_parquet('{out_dir}/{models_from}.parquet')")
        where = f"WHERE {canon} IN (SELECT m FROM keep_models)"
    part = dest.with_suffix(".parquet.part")
    con.execute(f"COPY (SELECT * REPLACE ({repl}) FROM {src} {where} ORDER BY date) TO '{part}' (FORMAT parquet, COMPRESSION zstd)")
    rows, days, fails, lo, hi = con.execute(
        f"SELECT count(*), count(DISTINCT date), sum(failure::INT), min(date), max(date) FROM read_parquet('{part}')").fetchone()
    part.replace(dest)
    return dict(rows=rows, days=days, failures=int(fails), first=str(lo), last=str(hi), models=models,
                scrambled_days=[dict(date=d, drives=n, share_off=round(s, 4)) for d, n, s in bad])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--only", nargs="+", help="archive names to load, e.g. data_2013 data_Q3_2026")
    p.add_argument("--force", action="store_true", help="reload even when the archive hasn't changed")
    p.add_argument("--gaps", action="store_true", help="list the dates with no data and exit")
    p.add_argument("--verify", action="store_true", help="compare with data/processed/drive_days.parquet and exit")
    p.add_argument("--study", type=Path, default=Path("data/processed/drive_days.parquet"))
    p.add_argument("--combine", type=Path, nargs="?", const=Path("data/processed/drive_days.parquet"), metavar="DEST",
                   help="write the whole history to one daily Parquet (default data/processed/drive_days.parquet) and exit")
    p.add_argument("--models-from", metavar="ARCHIVE",
                   help="with --combine, keep only the models that report in this archive, e.g. data_Q3_2026")
    a = p.parse_args()
    if a.combine:
        r = combine(a.out, a.combine, models_from=a.models_from)
        if a.models_from:
            print(f"kept the {len(r['models'])} models in {a.models_from}")
        print(f"wrote {a.combine}: {r['rows']:,} drive-days, {r['days']} days, {r['failures']:,} failures, {r['first']} to {r['last']}")
        for b in r["scrambled_days"]:
            print(f"  SMART set to NULL on {b['date']}: {b['share_off']:.1%} of {b['drives']:,} drives out of step with their neighbours")
        return
    if a.verify:
        r = verify(a.study, a.out)
        print(f"{r['rows']:,} study rows, {r['first']} to {r['last']}: " + ("history matches" if not r["differences"] else f"DIFFERENT {r['differences']}"))
        raise SystemExit(1 if r["differences"] else 0)
    if a.gaps:
        g = gaps(a.out)
        print(f"{len(g)} dates without data: {', '.join(g)}")
        return
    m = load_new(a.raw, a.out, a.only, a.force)
    print(f"{len(m)} archives, {sum(e['rows'] for e in m.values()):,} drive-days, "
          f"{sum(e['failures'] for e in m.values()):,} failures, {sum(e['parquet_bytes'] for e in m.values()) / 2**30:.1f} GB of Parquet")


if __name__ == "__main__":
    main()

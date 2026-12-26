"""Boot drives, solid-state and spinning, from the raw archives (do the methods carry over?).

The study's scope is data HDDs (4 TB and up). Backblaze's servers also boot from small drives: 250 to 500 GB SSDs
since 2018, beside the 2.5-inch HDDs they replace. Both do the same job in the same servers, so the boot HDDs are
the natural comparison for the SSDs. The history Parquet (bbrel.history) keeps only HDD SMART attributes, so this
module reads the raw archives again, keeps only boot-drive rows, and adds the SSD attributes:

    wear and life left   173 (wear leveling count), 177 (Samsung wear leveling count), 202 (percent lifetime used,
                         Micron and Crucial), 231 (SSD life left, Seagate and others), 233 (media wearout indicator,
                         Intel and others); each raw and normalised, since vendors put the percentage in either
    flash errors         170 (available reserved space), 171 and 172 (program and erase fail count), 181 and 182
                         (program and erase fail count, total), 183 (runtime bad block), 232 (available reserved space)
    shared with HDDs     5, 9, 12, 187, 188, 194, 197, 198, 199, 241, 242; 3 (spin-up time) and 1 for the HDDs

The output columns use the history's names where they overlap (power_on_hours, temperature_c, reallocated_sectors
...), so bbrel.prep.build runs on it unchanged with scope=SCOPE.

    python -m bbrel.ssd              # load whatever is new in data/raw/ (archives from 2018)
    python -m bbrel.ssd --combine    # -> data/ssd/drive_days.parquet (every boot drive-day from 2018), then the
                                     #    drive table in data/ssd/ for the study window START to END
    python -m bbrel.ssd --extended   # -> data/ssd/extended/: to EXT_END, swaps from 2025 as failures (needs
                                     #    scripts/boot_exits.py first)
    python -m bbrel.ssd --pods       # -> data/ssd/pods/: each pod-day's boot drive and data-drive count, from Q2 2023
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb

from .history import DATE_SQL, RAW, extract_csvs, period, sha256_of, sort_key

OUT = Path("data/ssd")
FIRST_ARCHIVE = "data_Q1_2018"
MAX_BOOT_BYTES = 4_000_000_000_000           # below the study's data-HDD scope
# The study window. On 2019-06-17 and 18 about 1,900 boot drives of 13 models report power-on hours that jump back
# by a median of 11,000 h, and the jump is not consistent: for some models the readings before it are wrong, for
# others those after it, which then climb by hundreds of hours a day. Almost every SSD entered after May 2019, so
# the window starts after the jump and ages are anchored at each drive's first reading inside it. From 2025 no boot
# drive is flagged as failed (the data drives still are, about 4,300 that year), though boot drives keep leaving the
# data, so the window ends with 2024.
START, END = "2019-07-01", "2024-12-31"
SCOPE = (f"capacity_bytes > 0 AND capacity_bytes < {MAX_BOOT_BYTES} "
         f"AND date BETWEEN DATE '{START}' AND DATE '{END}'")
VERSION = 1
NAMED = {1: "read_error_rate", 3: "spin_up_time", 5: "reallocated_sectors", 9: "power_on_hours",
         12: "power_cycle_count", 187: "reported_uncorrectable", 188: "command_timeout", 194: "temperature_c",
         197: "pending_sectors", 198: "offline_uncorrectable", 199: "udma_crc_errors", 241: "lbas_written",
         242: "lbas_read"}
SSD_RAW = (170, 171, 172, 173, 174, 177, 181, 182, 183, 202, 231, 232, 233)
SSD_NORMALIZED = (170, 173, 177, 202, 231, 232, 233)
SSD_MODEL_RE = re.compile(r"SSD|\bZA\d|MTFD|DELLBOSS|WDS\d|SA510|MZ7|^CT\d+MX")


def is_ssd(model: str) -> bool:
    """Solid-state boot drives by model name (checked against spin-up time in the study: SSDs report none)."""
    return bool(SSD_MODEL_RE.search(model))


def columns() -> dict[str, tuple[str, str]]:
    cols = {"date": ("date", "DATE"), "serial_number": ("serial_number", "VARCHAR"), "model": ("model", "VARCHAR"),
            "capacity_bytes": ("capacity_bytes", "BIGINT"), "failure": ("failure", "BOOLEAN"),
            "datacenter": ("datacenter", "VARCHAR")}
    cols |= {name: (f"smart_{k}_raw", "DOUBLE") for k, name in NAMED.items()}
    cols |= {f"smart_{k}_raw": (f"smart_{k}_raw", "DOUBLE") for k in SSD_RAW}
    cols |= {f"smart_{k}_normalized": (f"smart_{k}_normalized", "DOUBLE") for k in SSD_NORMALIZED}
    return cols


def load_archive(zip_path: Path, out_dir: Path = OUT, memory: str = "16GB", threads: int = 6) -> dict:
    name = zip_path.stem
    start, end = period(name)
    out_path = out_dir / f"{name}.parquet"
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{name}-") as tmp:
        files = extract_csvs(zip_path, Path(tmp))
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory}'; SET threads={threads}; SET temp_directory='{tmp}/duck'; SET enable_progress_bar=false;")
        con.execute(f"CREATE VIEW src AS SELECT * FROM read_csv('{tmp}/*.csv', header=true, union_by_name=true, "
                    "all_varchar=true)")
        present = {r[0] for r in con.execute("DESCRIBE src").fetchall()}
        sel = []
        for out, (src, typ) in columns().items():
            if src not in present:
                sel.append(f"NULL::{typ} AS {out}")
            elif out == "date":
                sel.append(f"{DATE_SQL} AS date")
            elif out == "model":
                sel.append("trim(model) AS model")
            elif out == "failure":
                sel.append("try_cast(failure AS TINYINT)::BOOLEAN AS failure")
            elif out == "capacity_bytes":
                sel.append("try_cast(try_cast(capacity_bytes AS DOUBLE) AS BIGINT) AS capacity_bytes")
            elif typ == "VARCHAR":
                sel.append(f"{src} AS {out}")
            else:
                sel.append(f"try_cast({src} AS {typ}) AS {out}")
        keep = (f"serial_number IS NOT NULL AND model IS NOT NULL AND try_cast(capacity_bytes AS DOUBLE) > 0 "
                f"AND try_cast(capacity_bytes AS DOUBLE) < {MAX_BOOT_BYTES}")
        part = out_path.with_suffix(".parquet.part")
        con.execute(f"""COPY (SELECT {', '.join(sel)} FROM src WHERE {keep}
                              QUALIFY row_number() OVER (PARTITION BY {DATE_SQL}, serial_number) = 1)
                        TO '{part}' (FORMAT parquet, COMPRESSION zstd)""")
        rows, fails, outside = con.execute(
            f"""SELECT count(*), coalesce(sum(failure::INT), 0),
                       count(*) FILTER (WHERE date < DATE '{start}' OR date > DATE '{end}') FROM read_parquet('{part}')""").fetchone()
        con.close()
        part.replace(out_path)
    return dict(archive=name, loader_version=VERSION, zip_sha256=sha256_of(zip_path), csv_files=files, rows=rows,
                failures=int(fails), rows_outside_period=outside,
                missing_columns=sorted(s for s, _ in columns().values() if s not in present),
                seconds=round(time.time() - t0, 1))


def load_all(jobs: int = 3) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mpath = OUT / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    zips = sorted((z for z in RAW.glob("data_*.zip") if sort_key(z.stem) >= sort_key(FIRST_ARCHIVE)),
                  key=lambda z: sort_key(z.stem))
    todo = [z for z in zips if manifest.get(z.stem, {}).get("loader_version") != VERSION
            or not (OUT / f"{z.stem}.parquet").exists()]
    print(f"{len(zips)} archives from {FIRST_ARCHIVE}, {len(todo)} to load", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for e in ex.map(load_archive, todo):
            manifest[e["archive"]] = e
            mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
            print(f"  {e['archive']}: {e['rows']:,} boot drive-days, {e['failures']} failures, "
                  f"{e['rows_outside_period']} outside the period, {e['seconds']:.0f}s", flush=True)


FIRST_POD_ARCHIVE = "data_Q2_2023"          # the first archive with vault_id and pod_id
PODS = OUT / "pods"


def load_pods(zip_path: Path, out_dir: Path = PODS, memory: str = "16GB", threads: int = 6) -> dict:
    """Where each drive sits, from Q2 2023: one row per pod-day with its boot drive(s) and data-drive count.

    Each storage pod has one boot drive (no pod_slot_num) beside its data drives, so a boot drive that leaves while
    its pod keeps reporting was swapped, and one that leaves with its pod went with a retirement or migration."""
    name = zip_path.stem
    out_path = out_dir / f"{name}.parquet"
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{name}-") as tmp:
        files = extract_csvs(zip_path, Path(tmp))
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory}'; SET threads={threads}; SET temp_directory='{tmp}/duck'; SET enable_progress_bar=false;")
        con.execute(f"""CREATE VIEW src AS SELECT {DATE_SQL} AS date, serial_number, trim(model) AS model,
                               try_cast(try_cast(capacity_bytes AS DOUBLE) AS BIGINT) AS capacity_bytes,
                               try_cast(failure AS TINYINT)::BOOLEAN AS failure,
                               try_cast(vault_id AS INT) AS vault_id, try_cast(pod_id AS INT) AS pod_id
                        FROM read_csv('{tmp}/*.csv', header=true, union_by_name=true, all_varchar=true)
                        WHERE serial_number IS NOT NULL AND try_cast(capacity_bytes AS DOUBLE) > 0""")
        part = out_path.with_suffix(".parquet.part")
        con.execute(f"""COPY (
            SELECT date, vault_id, pod_id,
                   count(*) FILTER (WHERE capacity_bytes >= {MAX_BOOT_BYTES}) AS data_drives,
                   list({{'serial_number': serial_number, 'model': model, 'failure': failure}})
                       FILTER (WHERE capacity_bytes < {MAX_BOOT_BYTES}) AS boot
            FROM src GROUP BY ALL) TO '{part}' (FORMAT parquet, COMPRESSION zstd)""")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{part}')").fetchone()[0]
        con.close()
        part.replace(out_path)
    return dict(archive=name, csv_files=files, pod_days=rows, seconds=round(time.time() - t0, 1))


def load_all_pods(jobs: int = 2) -> None:
    zips = sorted((z for z in RAW.glob("data_*.zip") if sort_key(z.stem) >= sort_key(FIRST_POD_ARCHIVE)),
                  key=lambda z: sort_key(z.stem))
    todo = [z for z in zips if not (PODS / f"{z.stem}.parquet").exists()]
    print(f"{len(zips)} archives from {FIRST_POD_ARCHIVE}, {len(todo)} to load", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for e in ex.map(load_pods, todo):
            print(f"  {e['archive']}: {e['pod_days']:,} pod-days, {e['seconds']:.0f}s", flush=True)


def combine() -> None:
    from .prep import build
    con = duckdb.connect()
    files = sorted(OUT.glob("data_*.parquet"), key=lambda p: sort_key(p.stem))
    lst = "[" + ", ".join(f"'{p}'" for p in files) + "]"
    con.execute(f"COPY (SELECT * FROM read_parquet({lst}, union_by_name=true)) TO '{OUT / 'drive_days.parquet'}' "
                "(FORMAT parquet, COMPRESSION zstd)")
    build(OUT / "drive_days.parquet", OUT, scope=SCOPE)


# The extended window: from 2025 a boot drive's failure is not flagged, but its pod still gets a new boot drive
# (scripts/boot_exits.py; in 2023-24, 188 of 189 flagged SSD and boot-HDD failures are such swaps, and 3 of 628
# unflagged exits are).
# Here a swap from SWAP_FROM counts as a failure on the drive's last day, and the window runs to the last day a
# swap can be seen (30 days before the last data).
SWAP_FROM, EXT_END = "2025-01-01", "2026-08-31"
EXT = OUT / "extended"
EXT_SCOPE = (f"capacity_bytes > 0 AND capacity_bytes < {MAX_BOOT_BYTES} "
             f"AND date BETWEEN DATE '{START}' AND DATE '{EXT_END}'")


def combine_extended() -> None:
    from .prep import build
    EXT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"""COPY (
        SELECT d.* REPLACE (coalesce(d.failure, false) OR s.serial_number IS NOT NULL AS failure)
        FROM '{OUT / 'drive_days.parquet'}' d
        LEFT JOIN (SELECT serial_number, l FROM '{OUT / 'boot_exits.parquet'}'
                   WHERE kind = 'swapped' AND NOT flagged AND l >= DATE '{SWAP_FROM}') s
               ON s.serial_number = d.serial_number AND s.l = d.date
        WHERE d.date BETWEEN DATE '{START}' AND DATE '{EXT_END}')
        TO '{EXT / 'drive_days.parquet'}' (FORMAT parquet, COMPRESSION zstd)""")
    build(EXT / "drive_days.parquet", EXT, scope=EXT_SCOPE)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combine", action="store_true")
    p.add_argument("--extended", action="store_true", help="the drive table to EXT_END with swaps as failures")
    p.add_argument("--pods", action="store_true", help="load pod placement from Q2 2023 into data/ssd/pods/")
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    if a.extended:
        combine_extended()
    elif a.pods:
        load_all_pods(a.jobs)
    elif a.combine:
        combine()
    else:
        load_all(a.jobs)


if __name__ == "__main__":
    main()

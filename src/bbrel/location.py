"""Where each data drive sits, from Q3 2023: vault, pod and slot.

Drive Stats added vault_id and pod_id in Q2 2023, and datacenter, cluster_id and pod_slot_num from 2023-07-01. A
Backblaze Vault is 20 storage pods; a file's 17+3 shards go to one drive in each pod, and the drives that share a
slot number across the vault's 20 pods form a tome. So the tome (vault, slot) is the redundancy group, the pod is
the shared chassis, power and backplane, and the slot is the position a replacement drive inherits.

Vault ids are reused across datacenters (vault 1000 is in iad1, sac0 and yyz1 at once), so a vault is
(datacenter, vault_id); pod-days are counted per datacenter, and the study keys every group on it.

The loader keeps one row per stint: a drive's run of days at one (vault, pod, slot), with its first and last day,
the day it failed if it did, and its power-on hours on its first day there. Stints from different archives are
merged in `combine`.

    PYTHONPATH=src python -m bbrel.location            # load every archive from FIRST_ARCHIVE, then combine
"""
from __future__ import annotations

import argparse
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb

from .history import DATE_SQL, RAW, extract_csvs, sort_key
from .prep import MIN_DATA_HDD_BYTES

OUT = Path("data/location")
FIRST_ARCHIVE = "data_Q3_2023"     # the first archive with pod_slot_num (from 2023-07-01)
STINTS = OUT / "stints.parquet"
POD_DAYS = OUT / "pod_days.parquet"


def source(name: str) -> Path:
    """stints.parquet or pod_days.parquet: the data engineering project's, or this module's own where the data predate the contract."""
    from .paths import DATA
    return DATA / name if (DATA / name).exists() else OUT / name


def load_archive(zip_path: Path, out_dir: Path = OUT, memory: str = "16GB", threads: int = 6) -> dict:
    name = zip_path.stem
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{name}-") as tmp:
        files = extract_csvs(zip_path, Path(tmp))
        con = duckdb.connect()
        con.execute(f"SET memory_limit='{memory}'; SET threads={threads}; SET temp_directory='{tmp}/duck'; "
                    "SET enable_progress_bar=false;")
        con.execute(f"""CREATE VIEW src AS SELECT {DATE_SQL} AS date, serial_number, trim(model) AS model,
                               try_cast(try_cast(capacity_bytes AS DOUBLE) AS BIGINT) AS capacity_bytes,
                               coalesce(try_cast(failure AS TINYINT), 0)::BOOLEAN AS failure,
                               datacenter, try_cast(cluster_id AS INT) AS cluster_id,
                               try_cast(vault_id AS INT) AS vault_id, try_cast(pod_id AS INT) AS pod_id,
                               try_cast(pod_slot_num AS INT) AS slot, try_cast(smart_9_raw AS DOUBLE) AS poh
                        FROM read_csv('{tmp}/*.csv', header=true, union_by_name=true, all_varchar=true)
                        WHERE serial_number IS NOT NULL
                          AND try_cast(capacity_bytes AS DOUBLE) >= {MIN_DATA_HDD_BYTES}""")
        stints = out_dir / f"stints_{name}.parquet"
        con.execute(f"""COPY (
            SELECT serial_number, any_value(model) AS model, max(capacity_bytes) AS capacity_bytes,
                   any_value(datacenter) AS datacenter, any_value(cluster_id) AS cluster_id, vault_id, pod_id, slot,
                   min(date) AS first_day, max(date) AS last_day, count(DISTINCT date) AS days,
                   min(date) FILTER (WHERE failure) AS fail_day, arg_min(poh, date) AS first_poh
            FROM src GROUP BY serial_number, vault_id, pod_id, slot) TO '{stints}.part' (FORMAT parquet)""")
        pods = out_dir / f"pod_days_{name}.parquet"
        con.execute(f"""COPY (SELECT date, datacenter, vault_id, pod_id, count(*) AS drives, count(*) FILTER (WHERE failure) AS failures
                              FROM src GROUP BY ALL) TO '{pods}.part' (FORMAT parquet)""")
        rows = con.execute(f"SELECT count(*), count(*) FILTER (WHERE slot IS NULL) FROM read_parquet('{stints}.part')"
                           ).fetchone()
        con.close()
        Path(f"{stints}.part").replace(stints)
        Path(f"{pods}.part").replace(pods)
    return dict(archive=name, csv_files=files, stints=rows[0], no_slot=rows[1], seconds=round(time.time() - t0, 1))


def combine(out_dir: Path = OUT) -> None:
    """Merge each drive's stints at the same (vault, pod, slot) across archives. A drive that leaves a slot and
    comes back to it later is merged too; `days` still counts only days it reported."""
    con = duckdb.connect()
    con.execute(f"""COPY (
        SELECT serial_number, any_value(model) AS model, max(capacity_bytes) AS capacity_bytes,
               arg_min(datacenter, first_day) AS datacenter, arg_min(cluster_id, first_day) AS cluster_id,
               vault_id, pod_id, slot, min(first_day) AS first_day, max(last_day) AS last_day, sum(days) AS days,
               min(fail_day) AS fail_day, arg_min(first_poh, first_day) AS first_poh
        FROM read_parquet('{out_dir}/stints_data_*.parquet') GROUP BY serial_number, vault_id, pod_id, slot
        ) TO '{out_dir / STINTS.name}' (FORMAT parquet, COMPRESSION zstd)""")
    con.execute(f"""COPY (SELECT * FROM read_parquet('{out_dir}/pod_days_data_*.parquet'))
                    TO '{out_dir / POD_DAYS.name}' (FORMAT parquet, COMPRESSION zstd)""")


def load_all(jobs: int = 3) -> None:
    zips = sorted((z for z in RAW.glob("data_*.zip") if sort_key(z.stem) >= sort_key(FIRST_ARCHIVE)),
                  key=lambda z: sort_key(z.stem))
    todo = [z for z in zips if not (OUT / f"stints_{z.stem}.parquet").exists()]
    print(f"{len(zips)} archives from {FIRST_ARCHIVE}, {len(todo)} to load", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for e in ex.map(load_archive, todo):
            print(f"  {e['archive']}: {e['stints']:,} stints ({e['no_slot']:,} without a slot), "
                  f"{e['seconds']:.0f}s", flush=True)
    combine()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--combine", action="store_true", help="only merge the per-archive files")
    a = ap.parse_args()
    combine() if a.combine else load_all(a.jobs)

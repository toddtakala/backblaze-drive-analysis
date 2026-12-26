"""Ingest Backblaze Drive Stats daily CSVs into a compact Parquet file.

Each raw quarter is ~12 GB across ~91 CSVs with ~197 columns; every quarter folder under
data/ (data_Q*_YYYY) is read together. Reliability work only
needs identity/fleet columns plus a curated set of SMART raw values, so we project
those columns with explicit types (avoids per-file type-inference drift) and write
one zstd-compressed Parquet file that every downstream step reads.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

from . import DUCKDB_MEMORY, DUCKDB_THREADS

# SMART attributes with a documented link to HDD/SSD failure (Backblaze, Pinheiro et al. 2007)
SMART_RAW = {
    5: "reallocated_sectors",
    9: "power_on_hours",
    12: "power_cycle_count",
    187: "reported_uncorrectable",
    188: "command_timeout",
    193: "load_cycle_count",
    194: "temperature_c",
    197: "pending_sectors",
    198: "offline_uncorrectable",
    199: "udma_crc_errors",
    241: "lbas_written",  # lifetime; units vendor-specific, validated in workload checks
    242: "lbas_read",
}

BASE_TYPES = {
    "date": "DATE",
    "serial_number": "VARCHAR",
    "model": "VARCHAR",
    "capacity_bytes": "BIGINT",
    "failure": "TINYINT",
    "datacenter": "VARCHAR",
}


def ingest(raw_dirs: list[Path], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    types = dict(BASE_TYPES)
    types.update({f"smart_{k}_raw": "DOUBLE" for k in SMART_RAW})
    types_sql = "{" + ", ".join(f"'{k}': '{v}'" for k, v in types.items()) + "}"
    smart_cols = ",\n        ".join(f"smart_{k}_raw AS {v}" for k, v in SMART_RAW.items())

    globs = "[" + ", ".join(f"'{d}/*.csv'" for d in raw_dirs) + "]"
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS};")
    t0 = time.time()
    con.execute(
        f"""
        COPY (
          SELECT
            date, serial_number, trim(model) AS model,
            capacity_bytes, failure::BOOLEAN AS failure, datacenter,
            {smart_cols}
          FROM read_csv({globs}, header=true, union_by_name=true,
                        types={types_sql})
          WHERE serial_number IS NOT NULL AND model IS NOT NULL
        ) TO '{out_path}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    n, days, fails = con.execute(
        f"SELECT count(*), count(DISTINCT date), sum(failure::INT) FROM '{out_path}'"
    ).fetchone()
    print(f"wrote {out_path}: {n:,} drive-days, {days} days, {fails:,} failures "
          f"in {time.time() - t0:.0f}s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, nargs="+",
                   default=sorted(Path("data").glob("data_Q*_*")),
                   help="quarter folders of daily CSVs (default: every data/data_Q* folder)")
    p.add_argument("--out", type=Path, default=Path("data/processed/drive_days.parquet"))
    a = p.parse_args()
    ingest(a.raw, a.out)


if __name__ == "__main__":
    main()

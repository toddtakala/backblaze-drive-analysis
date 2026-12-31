"""Build analysis tables from the daily drive-day Parquet.

Outputs
-------
drives.parquet : one row per data HDD, in the left-truncated, right-censored (LTRC)
    form survival analysis needs:
      entry_age_d  age (days of power-on time) when the drive first appears in the study window
      exit_age_d   age when it fails or leaves observation
      event        True if the drive failed, False if right-censored
      drive_days   days observed in the window (exposure for AFR)
      age_ok       False when SMART 9 is unusable (counter reset/missing) -> excluded
                   from age-based methods but still counted in AFR

Data-quality rules (documented in the README):
  * Model names are canonicalized (vendor prefix stripped) so naming variants merge.
  * Scope = data HDDs (capacity >= 4 TB). Boot SSDs / small boot HDDs are excluded,
    matching Backblaze's own quarterly reports.
  * Drive age comes from SMART 9 (power-on hours), anchored at the first valid
    reading and advanced by calendar time (validated: median POH/calendar ratio ~1.00).
    A new drive often has no reading on its first day, which puts its entry age a few hours
    below zero. It counts as new (age 0); more than a day below zero is not trusted.
  * Drives whose POH counter drops by >48 h day-over-day had a counter reset; models
    where this is widespread are flagged age-unreliable as a whole. A rollover is not a reset:
    four Seagate models (ST8000DM002, ST8000NM0055, ST10000NM0086, ST8000DM005) wrap their counter
    at about 78,156 h (8.9 years), dropping from ~78,170 to ~10 overnight. Age is anchored at the
    drive's first reading and advanced by calendar time, and no drive of these models first
    appears after a wrap, so their ages are right once the wrap is not counted as a reset.
  * A drive's record ends at its first failure. Some drives are flagged failed and then go on
    reporting (returned to service, or a reused serial): 1 in the one-year study, 525 of 22,937
    failed drives over the full history, some for years. Without the cut, the failure would be
    dated to the drive's last day, at the wrong age and in the wrong year, and the days after it
    counted as exposure. daily_counts stays a raw daily snapshot (every drive-day and failure
    flag, as Backblaze counts them).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from . import DUCKDB_MEMORY, DUCKDB_THREADS

MIN_DATA_HDD_BYTES = 4_000_000_000_000
# share of a model's drives with a POH reset above which the whole model's ages are distrusted
MODEL_RESET_SHARE = 0.01
# how far below zero (days) a back-counted entry age may fall: a new drive often has no reading on its first day
AGE_TOLERANCE_D = 1
# a POH counter rollover: from at least WRAP_FROM_H hours to under WRAP_TO_H the next reading
WRAP_FROM_H, WRAP_TO_H = 70_000, 1_000

MANUFACTURER_SQL = """
CASE
  WHEN model LIKE 'ST%' OR model LIKE 'Seagate%' THEN 'Seagate'
  WHEN model LIKE 'HGST%' OR model LIKE 'HUH%' OR model LIKE 'HUS%' OR model LIKE 'HMS%' OR model LIKE 'Hitachi%' OR model LIKE 'HDS%' THEN 'HGST'
  WHEN model LIKE 'WDC%' OR model LIKE 'WD%' OR model LIKE 'WUH%' OR model LIKE 'WUS%' THEN 'WDC'
  WHEN model LIKE 'TOSHIBA%' OR model LIKE 'MG%' OR model LIKE 'HDW%' THEN 'Toshiba'
  ELSE 'Other'
END
"""


# Backblaze logs some models with and without a vendor prefix ("WDC WUH721816ALE6L4" and
# "WUH721816ALE6L4", and in 2020-22 "WDC  WUH721816ALE6L4" with two spaces; "Hitachi HDS5C4040ALE630" and
# "HDS5C4040ALE630"); the vendor lives in `manufacturer`, so strip it to merge the variants.
CANONICAL_MODEL_SQL = "regexp_replace(model, '^(WDC|HGST|TOSHIBA|Hitachi) +', '')"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    # window functions over 33M+ rows segfaulted with defaults on this machine
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS}; SET preserve_insertion_order=false;")
    return con


def build(daily: Path, out_dir: Path, scope: str = f"capacity_bytes >= {MIN_DATA_HDD_BYTES}",
          age_tolerance_d: float = AGE_TOLERANCE_D) -> None:
    """scope: the SQL filter on drive-days (default: data HDDs; bbrel.ssd passes its boot-drive scope).
    age_tolerance_d: 0 gives the rule used before December 2026, which forecasts frozen under it are scored with."""
    con = connect()
    out_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
      CREATE VIEW d AS
      SELECT * REPLACE ({CANONICAL_MODEL_SQL} AS model), {MANUFACTURER_SQL} AS manufacturer
      FROM '{daily}' WHERE {scope}
    """)
    # the drive-level life table stops at a drive's first failure (see the module notes)
    con.execute("""
      CREATE TEMP TABLE first_fail AS
      SELECT serial_number, min(date) FILTER (WHERE failure) AS fail_date FROM d GROUP BY 1
    """)
    con.execute("""
      CREATE VIEW life AS
      SELECT d.* FROM d JOIN first_fail f USING (serial_number)
      WHERE f.fail_date IS NULL OR d.date <= f.fail_date
    """)
    after = con.execute("""SELECT count(DISTINCT serial_number), count(*) FROM d JOIN first_fail f USING (serial_number)
                           WHERE d.date > f.fail_date""").fetchone()
    print(f"{after[0]:,} drives report after their first failure; {after[1]:,} drive-days after it are left out of the life table")

    # per-drive POH reset detection (day-over-day drop > 48 h)
    con.execute(f"""
      CREATE TEMP TABLE resets AS
      SELECT serial_number,
             bool_or(power_on_hours < prev - 48
                     AND NOT (prev >= {WRAP_FROM_H} AND power_on_hours < {WRAP_TO_H})) AS had_reset,
             bool_or(prev >= {WRAP_FROM_H} AND power_on_hours < {WRAP_TO_H}) AS had_wrap
      FROM (SELECT serial_number, power_on_hours,
                   lag(power_on_hours) OVER (PARTITION BY serial_number ORDER BY date) AS prev
            FROM life)
      GROUP BY 1
    """)

    con.execute(f"""
      CREATE TEMP TABLE drives AS
      WITH s AS (
        SELECT serial_number,
               any_value(model) AS model,
               any_value(manufacturer) AS manufacturer,
               round(any_value(capacity_bytes) / 1e12) AS capacity_tb,
               mode(datacenter) AS datacenter,
               min(date) AS first_date,
               max(date) AS last_date,
               count(*) AS drive_days,
               bool_or(failure) AS event,
               arg_min(power_on_hours, date) FILTER (WHERE power_on_hours > 0) AS poh_first,
               min(date) FILTER (WHERE power_on_hours > 0) AS poh_first_date,
               avg(temperature_c) FILTER (WHERE temperature_c BETWEEN 10 AND 80) AS mean_temp_c
        FROM life GROUP BY 1
      )
      SELECT s.*,
             -- anchor age at first valid POH, back-extrapolate to first observation
             poh_first / 24.0 - (poh_first_date - first_date) AS entry_age_d,
             r.had_reset
      FROM s JOIN resets r USING (serial_number)
    """)

    con.execute(f"""
      CREATE TEMP TABLE model_flags AS
      SELECT model, avg(had_reset::INT) AS reset_share,
             avg(had_reset::INT) > {MODEL_RESET_SHARE} AS model_age_unreliable
      FROM drives GROUP BY 1
    """)

    con.execute(f"""
      COPY (
        SELECT d.* EXCLUDE (poh_first, poh_first_date),
               greatest(entry_age_d, 0) AS entry_age_d_clip,
               greatest(entry_age_d, 0) + (last_date - first_date + 1) AS exit_age_d,
               coalesce(poh_first IS NOT NULL AND entry_age_d >= -{age_tolerance_d}
                        AND NOT had_reset AND NOT f.model_age_unreliable, false) AS age_ok
        FROM drives d JOIN model_flags f USING (model)
      ) TO '{out_dir / "drives.parquet"}' (FORMAT parquet)
    """)
    # rename clipped entry age to the canonical column
    con.execute(f"""
      COPY (SELECT * EXCLUDE (entry_age_d, entry_age_d_clip), entry_age_d_clip AS entry_age_d
            FROM '{out_dir / "drives.parquet"}')
      TO '{out_dir / "drives_tmp.parquet"}' (FORMAT parquet)
    """)
    (out_dir / "drives_tmp.parquet").replace(out_dir / "drives.parquet")

    # daily counts by model for SPC, trend and special-cause tests
    con.execute(f"""
      COPY (SELECT date, manufacturer, model, count(*) AS drives, sum(failure::INT) AS failures
            FROM d GROUP BY 1, 2, 3 ORDER BY 1, 2, 3)
      TO '{out_dir / "daily_counts.parquet"}' (FORMAT parquet)
    """)

    print(con.execute(f"""
      SELECT count(*) drives, sum(event::INT) failures, sum(drive_days) drive_days,
             sum(age_ok::INT) age_ok_drives, sum((age_ok AND event)::INT) age_ok_failures
      FROM '{out_dir / "drives.parquet"}'
    """).df().to_string(index=False))
    print(con.execute("SELECT count(*) FILTER (WHERE had_wrap) AS drives_with_counter_rollover FROM resets").df()
          .to_string(index=False))
    print(con.execute("SELECT * FROM model_flags WHERE reset_share > 0 ORDER BY reset_share DESC")
          .df().to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--daily", type=Path, default=Path("data/processed/drive_days.parquet"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--age-tolerance", type=float, default=AGE_TOLERANCE_D, metavar="DAYS",
                   help="how far below zero an entry age may fall (0 to score forecasts frozen before December 2026)")
    a = p.parse_args()
    build(a.daily, a.out, age_tolerance_d=a.age_tolerance)


if __name__ == "__main__":
    main()

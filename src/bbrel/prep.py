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
  * Drives whose POH counter drops by >48 h day-over-day had a counter reset; models
    where this is widespread are flagged age-unreliable as a whole.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

MIN_DATA_HDD_BYTES = 4_000_000_000_000
# share of a model's drives with a POH reset above which the whole model's ages are distrusted
MODEL_RESET_SHARE = 0.01

MANUFACTURER_SQL = """
CASE
  WHEN model LIKE 'ST%' OR model LIKE 'Seagate%' THEN 'Seagate'
  WHEN model LIKE 'HGST%' OR model LIKE 'HUH%' OR model LIKE 'HMS%' THEN 'HGST'
  WHEN model LIKE 'WDC%' OR model LIKE 'WD%' OR model LIKE 'WUH%' OR model LIKE 'WUS%' THEN 'WDC'
  WHEN model LIKE 'TOSHIBA%' OR model LIKE 'MG%' THEN 'Toshiba'
  ELSE 'Other'
END
"""


# Backblaze logs some models with and without a vendor prefix ("WDC WUH721816ALE6L4" and
# "WUH721816ALE6L4"); the vendor lives in `manufacturer`, so strip it to merge the variants.
CANONICAL_MODEL_SQL = "regexp_replace(model, '^(WDC|HGST|TOSHIBA) ', '')"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    # window functions over 33M+ rows segfaulted with defaults on this machine
    con.execute("SET memory_limit='16GB'; SET threads=6; SET preserve_insertion_order=false;")
    return con


def build(daily: Path, out_dir: Path) -> None:
    con = connect()
    out_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
      CREATE VIEW d AS
      SELECT * REPLACE ({CANONICAL_MODEL_SQL} AS model), {MANUFACTURER_SQL} AS manufacturer
      FROM '{daily}' WHERE capacity_bytes >= {MIN_DATA_HDD_BYTES}
    """)

    # per-drive POH reset detection (day-over-day drop > 48 h)
    con.execute("""
      CREATE TEMP TABLE resets AS
      SELECT serial_number, bool_or(power_on_hours < prev - 48) AS had_reset
      FROM (SELECT serial_number, power_on_hours,
                   lag(power_on_hours) OVER (PARTITION BY serial_number ORDER BY date) AS prev
            FROM d)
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
        FROM d GROUP BY 1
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
               coalesce(poh_first IS NOT NULL AND entry_age_d >= 0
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
    print(con.execute("SELECT * FROM model_flags WHERE reset_share > 0 ORDER BY reset_share DESC")
          .df().to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--daily", type=Path, default=Path("data/processed/drive_days.parquet"))
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    a = p.parse_args()
    build(a.daily, a.out)


if __name__ == "__main__":
    main()

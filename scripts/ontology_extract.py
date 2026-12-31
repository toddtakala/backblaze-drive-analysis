"""The two small tables the ontology needs and the reports don't have. Needs the full data; everything after this doesn't.

    PYTHONPATH=src python scripts/ontology_extract.py

* reports/tables/ontology_slot_stays.csv: which drives sat in the 42 slots with three or more failures, and when.
* reports/tables/smart_readings_by_maker.csv: the share of each maker's drives that report a reading, on the last day of the data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1] / "src")]
from location_study import MERGED, rekey  # noqa: E402

from bbrel.paths import TABLES  # noqa: E402

KEY = ["vault_id", "pod_id", "slot"]
READINGS = ["reallocated_sectors", "reported_uncorrectable", "pending_sectors", "offline_uncorrectable"]


def slot_stays(stays: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    s = stays.merge(bad[KEY], on=KEY).rename(columns={"vault_raw": "vault", "pod_id": "pod", "cluster_id": "cluster"})
    s = s.sort_values(["datacenter", "vault", "pod", "slot", "first_day", "last_day"])
    return s[["datacenter", "cluster", "vault", "pod", "slot", "serial_number", "model", "first_day", "last_day", "fail_day"]]


def readings_by_maker(daily: str, drives: str) -> pd.DataFrame:
    shares = ", ".join(f"round(avg(({r} IS NOT NULL)::INT), 4) AS {r}" for r in READINGS)
    return duckdb.sql(f"""SELECT manufacturer, count(*) AS drives, {shares}
        FROM '{daily}' d JOIN '{drives}' m USING (serial_number, model)
        WHERE d.date = (SELECT max(date) FROM '{daily}') GROUP BY 1 ORDER BY 1""").df()


def main() -> None:
    bad = pd.read_csv(TABLES / "location_bad_slots.csv")
    stays = slot_stays(rekey(pd.read_parquet(MERGED)), bad)
    assert stays.fail_day.notna().sum() == bad.O.sum(), "the stays don't hold the failures the location study counted"
    stays.to_csv(TABLES / "ontology_slot_stays.csv", index=False, date_format="%Y-%m-%d")
    readings_by_maker("data/processed/drive_days.parquet", "data/processed/drives.parquet").to_csv(
        TABLES / "smart_readings_by_maker.csv", index=False)
    print(f"{len(stays)} stays in {len(bad)} slots")


if __name__ == "__main__":
    main()

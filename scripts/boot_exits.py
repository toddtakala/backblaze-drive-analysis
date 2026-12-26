"""Boot drives in 2025-26: Backblaze stopped flagging their failures. Were they still swapped? (docs/ssd.md)

    PYTHONPATH=src python -m bbrel.ssd --pods          # data/ssd/pods/, from Q2 2023
    PYTHONPATH=src python scripts/boot_exits.py

From Q2 2023 the archives say which pod each drive is in, and a pod's boot drive has no slot number. For each boot
drive that leaves the data, this looks at its pod in the 30 days after its last day:

    swapped     the pod keeps reporting at least half its data drives, and a boot serial it didn't have appears
    pod left    the pod stops reporting, or keeps under half its data drives: a retirement or migration
    other       the pod keeps reporting with no new boot drive; in 2023-24 almost always with no boot drive at all

Flagged failures in 2023-24 check the method: they should be mostly swaps. Then the swap rate per drive-year, by
year, flagged or not, says whether the failures went on in 2025-26 without the flag.
Writes reports/tables/boot_exits.csv and reports/boot_exits.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from bbrel import afr, ssd  # noqa: E402
from ssd_study import connect, drives, group  # noqa: E402

FOLLOW = 30
START = "2023-07-01"          # a month after the first pod data, so a drive's last day has a pod history behind it
TABLES = Path("reports/tables")
SWAPS = ssd.OUT / "boot_exits.parquet"      # every classified exit, for ssd_study.py --extended


def last_day(con) -> pd.Timestamp:
    """The last day an exit can be classified: FOLLOW days before the last pod data."""
    return pd.Timestamp(con.execute(f"SELECT max(date) FROM read_parquet('{ssd.PODS}/data_*.parquet')").fetchone()[0]) \
        - pd.Timedelta(days=FOLLOW)


def exits(con) -> pd.DataFrame:
    pods = f"read_parquet('{ssd.PODS}/data_*.parquet')"
    end = last_day(con)
    con.execute(f"""CREATE TEMP TABLE boot AS
        SELECT date, vault_id, pod_id, data_drives, b.serial_number, b.model, b.failure
        FROM (SELECT date, vault_id, pod_id, data_drives, unnest(boot) AS b FROM {pods})""")
    con.execute(f"CREATE TEMP TABLE pod AS SELECT date, vault_id, pod_id, data_drives FROM {pods}")
    return con.execute(f"""
      WITH last AS (SELECT serial_number, any_value(model) AS model, max(date) AS l, bool_or(failure) AS flagged,
                           min(date) AS f FROM boot GROUP BY 1),
           gone AS (SELECT l.*, b.vault_id, b.pod_id, b.data_drives AS dd0
                  FROM last l JOIN boot b ON b.serial_number = l.serial_number AND b.date = l.l
                  WHERE l.l BETWEEN DATE '{START}' AND DATE '{end.date()}'),
           after AS (SELECT a.serial_number,
                            max(p.data_drives) FILTER (WHERE p.date > a.l + INTERVAL 7 DAY) AS dd_after,
                            count(DISTINCT p.date) AS pod_days_after
                     FROM gone a LEFT JOIN pod p ON p.vault_id = a.vault_id AND p.pod_id = a.pod_id
                          AND p.date > a.l AND p.date <= a.l + INTERVAL {FOLLOW} DAY GROUP BY 1),
           newboot AS (SELECT a.serial_number, count(DISTINCT b.serial_number) AS new_boot
                       FROM gone a JOIN boot b ON b.vault_id = a.vault_id AND b.pod_id = a.pod_id
                            AND b.date > a.l AND b.date <= a.l + INTERVAL {FOLLOW} DAY
                       WHERE b.serial_number NOT IN (SELECT serial_number FROM boot b2
                                                     WHERE b2.vault_id = a.vault_id AND b2.pod_id = a.pod_id
                                                       AND b2.date <= a.l)
                       GROUP BY 1)
      SELECT gone.*, coalesce(dd_after, 0) AS dd_after, pod_days_after, coalesce(new_boot, 0) AS new_boot
      FROM gone LEFT JOIN after USING (serial_number) LEFT JOIN newboot USING (serial_number)""").df()


def classify(e: pd.DataFrame) -> pd.Series:
    alive = (e.dd0 > 0) & (e.dd_after >= 0.5 * e.dd0)
    return pd.Series(["swapped" if a and n else ("pod left" if not a else "other")
                      for a, n in zip(alive, e.new_boot > 0)], index=e.index)


def exposure(con, end: pd.Timestamp) -> pd.DataFrame:
    """Boot drive-years by calendar year and group, from the pod data, over the days an exit can be classified."""
    x = con.execute("SELECT year(date) AS year, model, count(*) / 365.25 AS drive_years FROM boot "
                    f"WHERE date BETWEEN DATE '{START}' AND DATE '{end.date()}' GROUP BY ALL").df()
    x["group"] = x.model.map(group)
    return x.groupby(["year", "group"], as_index=False).drive_years.sum()


def main() -> None:
    con = connect()
    d, _ = drives(con)
    data_models = set(d.model)                       # boot models only (the study's own filter)
    e = exits(con)
    e["model"] = e.model.str.replace(r"^(WDC|HGST|TOSHIBA|Hitachi) +", "", regex=True)
    e = e[e.model.isin(data_models) | e.model.map(ssd.is_ssd)].copy()
    e["group"] = e.model.map(group)
    e["kind"] = classify(e)
    e["year"] = pd.to_datetime(e.l).dt.year
    ex = exposure(con, last_day(con))
    t = (e.groupby(["year", "group", "flagged", "kind"]).size().rename("drives").reset_index())
    print(t.pivot_table(index=["group", "year"], columns=["flagged", "kind"], values="drives", fill_value=0)
          .to_string(), flush=True)

    # rates: flagged failures, and swaps (flagged or not), per drive-year
    rows = []
    for (y, g), s in e.groupby(["year", "group"]):
        dy = ex[(ex.year == y) & (ex.group == g)].drive_years.sum()
        for name, k in (("flagged failures", int(s.flagged.sum())),
                        ("swaps", int((s.kind == "swapped").sum())),
                        ("unflagged swaps", int(((s.kind == "swapped") & ~s.flagged).sum())),
                        ("exits", len(s))):
            lo, hi = afr.poisson_ci(k, dy)
            rows.append({"year": int(y), "group": g, "count": name, "events": k, "drive_years": dy,
                         "rate_pct": 100 * k / dy, "lo": 100 * lo, "hi": 100 * hi})
    r = pd.DataFrame(rows)
    print(r[r.group.isin(["SSD", "boot HDD"])].round(2).to_string(index=False))
    check = e[e.flagged & (e.year <= 2024)].kind.value_counts().to_dict()
    TABLES.mkdir(exist_ok=True)
    e[["serial_number", "model", "group", "l", "flagged", "kind"]].to_parquet(SWAPS)
    r.to_csv(TABLES / "boot_exits.csv", index=False)
    Path("reports/boot_exits.json").write_text(json.dumps(
        {"start": START, "end": str(last_day(con).date()), "follow_days": FOLLOW, "exits": int(len(e)),
         "flagged_2023_24_by_kind": check,
         "by_kind": t.to_dict("records")}, indent=1, default=int) + "\n")


if __name__ == "__main__":
    main()

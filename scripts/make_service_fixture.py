"""Write the training/serving skew fixture: real drive-days, as raw readings and as the training pipeline saw them.

    PYTHONPATH=src python scripts/make_service_fixture.py

For a sample of rows of features_all.parquet (every positive kind of row, healthy rows, rows with missing SMART
values, drives reported with a vendor prefix), it takes the drive's raw readings for that day and the 7 days
before it from drive_days.parquet, as Drive Stats columns. Beside them it stores the features the training SQL
computed and the probability bbrel.service_model gives. service/tests/test_skew.py rebuilds both from the raw
readings with drivescore alone, so the service is held to training without the 10 GB of data.

Drive Stats is Backblaze's public data, used with attribution: a few hundred rows are kept here as test data.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from bbrel import service_model as sm
from bbrel.ingest import SMART_RAW
from bbrel.paths import DATA as PROC

OUT = Path("service/tests/fixtures/skew_cases.json")
WINDOW = ("2025-10-01", "2026-09-30")
SEED = 7


def clean(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def main() -> None:
    current = Path("models/CURRENT").read_text().strip()
    model = json.loads(Path(f"models/{current}/model.json").read_text())
    f = pd.read_parquet(PROC / "features_all.parquet", filters=[("date", ">=", pd.Timestamp(WINDOW[0]).date())])
    rng = np.random.default_rng(SEED)

    def pick(mask, n):
        idx = np.flatnonzero(mask.to_numpy())
        return list(rng.choice(idx, min(n, len(idx)), replace=False))

    gaps = f[sm.BASE].isna().any(axis=1)
    rows = sorted(set(pick(f.label, 60) + pick(~f.label, 100) + pick(gaps & ~f.label, 20) + pick(gaps & f.label, 10)
                      + pick(~f.label & (f.reallocated_sectors > 0), 10)))
    s = f.iloc[rows].reset_index(drop=True)

    con = duckdb.connect()
    con.register("want", s[["serial_number", "date"]])
    smart = {v: k for k, v in SMART_RAW.items() if v in sm.BASE}
    raw = con.execute(f"""
        SELECT w.serial_number, w.date AS scored, d.date, d.model, d.capacity_bytes,
               {", ".join(f"d.{c}" for c in smart)}
        FROM want w JOIN '{PROC / "drive_days.parquet"}' d
          ON d.serial_number = w.serial_number AND d.date BETWEEN w.date - 7 AND w.date
        ORDER BY w.serial_number, w.date, d.date""").df()
    raw["scored"], raw["date"] = pd.to_datetime(raw.scored), pd.to_datetime(raw.date)

    # a few drives as Backblaze sometimes reports them, with the vendor prefix the pipeline strips
    prefixed = {"WUH": "WDC ", "HUH": "HGST ", "MG": "TOSHIBA "}
    score = sm.score(model, s)
    cases = []
    for i, r in s.iterrows():
        g = raw[(raw.serial_number == r.serial_number) & (raw.scored == pd.Timestamp(r.date))]
        assert len(g) and g.date.iloc[-1] == pd.Timestamp(r.date), (r.serial_number, r.date)
        name = g.model.iloc[-1]
        for start, vendor in prefixed.items():
            if name.startswith(start) and i % 5 == 0:
                name = vendor + name
        drive = {"serial_number": r.serial_number, "model": name, "capacity_bytes": int(g.capacity_bytes.iloc[-1]),
                 "readings": [{"date": str(x.date.date()), **{f"smart_{n}_raw": clean(getattr(x, c)) for c, n in smart.items()}}
                              for x in g.itertuples()]}
        cases.append({"drive": drive,
                      "expected": {"model": r.model, "manufacturer": r.manufacturer,
                                   "features": {c: clean(float(r[c])) for c in sm.BASE},
                                   "probability": float(score[i]), "alarm": bool(score[i] >= model["alarm"]["threshold"]),
                                   "label": bool(r.label)}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"model_version": model["version"], "source": "Backblaze Drive Stats",
                               "cases": cases}, indent=1) + "\n")
    print(f"wrote {OUT}: {len(cases)} cases, {int(s.label.sum())} positive, {int(gaps.iloc[rows].sum())} with gaps, "
          f"{sum(c['drive']['model'] != c['expected']['model'] for c in cases)} with a vendor prefix, "
          f"{sum(len(c['drive']['readings']) for c in cases)} readings")


if __name__ == "__main__":
    main()

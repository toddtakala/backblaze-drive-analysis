"""Freeze the baselines a frozen failure forecast is scored against, and record how they did in the backtest.

    PYTHONPATH=src python scripts/freeze_baselines.py
    BBREL_DATA=data/processed_2026-12-31 BBREL_REPORTS=reports_2026-12-31 \
        PYTHONPATH=src python scripts/freeze_baselines.py --freeze 2026-12-31

For predictions/frozen_<date>_full_history.json it writes predictions/frozen_<date>_baselines.json (and its
.sha256): for each horizon and each of the forecast's models, the expected failures under bbrel.live's
baselines (last quarter's rate, last year's rate, the datasheet AFR), computed from data up to the freeze date
only. Like the forecast, the file is written once and never edited. Run it before the first quarter after the
freeze date is published.

It also writes reports/tables/forecast_baselines_backtest.csv: the same baselines at every rolling-backtest
origin, scored beside the life-model forecast, so the record of how each method did before going live is
fixed with the freeze.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from bbrel import forecast, live, oos
from bbrel.paths import DATA as PROC, TABLES

OUT = Path("predictions")
FREEZE = "2026-09-30"                                   # --freeze


def summary(bt: pd.DataFrame) -> dict:
    out = {}
    for (h, b), g in bt.groupby(["horizon_months", "baseline"]):
        out.setdefault(f"{h}_months", {})[b] = {
            "origins": int(len(g)), "forecast_better_wape": int((g.skill > 0).sum()),
            "median_skill": float(g.skill.median()),
            "median_forecast_wape": float(g.forecast_wape.median()), "median_baseline_wape": float(g.baseline_wape.median()),
            "fleet_forecast_closer": int((np.log(g.forecast_ratio).abs() < np.log(g.baseline_ratio).abs()).sum()),
            "median_baseline_model_coverage": float(g.baseline_model_coverage.median())}
    return out


def main() -> None:
    global FREEZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=FREEZE, help="the forecast's freeze date (default %(default)s)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    FREEZE = a.freeze
    src = OUT / f"frozen_{FREEZE}_full_history.json"
    out = OUT / f"frozen_{FREEZE}_baselines.json"
    sha = Path(str(src) + ".sha256").read_text().split()[0]
    if oos.sha256_of(src) != sha:
        sys.exit(f"{src} does not match its recorded sha256")
    if out.exists() and not a.force:
        sys.exit(f"{out} exists. Frozen baselines are not regenerated.")
    fz = json.load(open(src))
    fd = forecast.load_drives(PROC / "drives.parquet")
    last = forecast.day(FREEZE)
    if int(fd.last_day.max()) != last:
        sys.exit(f"drives.parquet ends on day {fd.last_day.max()}, not on the freeze date {FREEZE}: the baselines "
                 f"must be computed from the data the forecast had")

    bt = live.backtest(fd, pd.read_csv(TABLES / "forecast_rolling_by_model.csv"))
    bt.to_csv(TABLES / "forecast_baselines_backtest.csv", index=False)

    horizons = []
    for h in fz["predictions"]["failure_forecast"]["horizons"]:
        b = live.baselines(fd, FREEZE, h["through"], models=[m["model"] for m in h["models"]])
        cols = ["model", "drives"] + [c for n in live.BASELINES for c in (n, f"{n}_lo", f"{n}_hi")]
        fleet = {n: {"models": int(b[n].notna().sum()), "expected": float(b[n].sum()),
                     "forecast_expected_same_models": float(sum(m["expected"] for m in h["models"]
                                                                if m["model"] in set(b.model[b[n].notna()])))}
                 for n in live.BASELINES}
        horizons.append({"through": h["through"], "fleet": fleet,
                         "models": json.loads(b[cols].to_json(orient="records"))})

    frozen = {
        "what": "Baselines for the frozen failure forecast: the same count, for the same drives, by naive methods.",
        "forecast": src.name, "forecast_sha256": sha, "data_through": FREEZE, "written": date.today().isoformat(),
        "methods": {"last_quarter": "each model's failures per drive-year over the 91 days to the freeze date",
                    "last_year": "the same over the 365 days to the freeze date",
                    "datasheet": "the maker's stated AFR, or the AFR its MTBF implies; models with a datasheet only"},
        "expected": "drives in service on the freeze date x years in the horizon x rate; the fleet is frozen, as in "
                    "the forecast. Intervals are Poisson 90 %, as a naive user would draw them.",
        "scoring_rule": "For each horizon, on the models a baseline covers: actual / expected for the total, and the "
                        "weighted absolute percentage error across models (sum |actual - expected| / sum actual) for "
                        "the forecast and the baseline. Skill = 1 - forecast WAPE / baseline WAPE; positive means "
                        "the forecast beat the baseline. Also: share of models inside the baseline's interval.",
        "backtest": {"table": str(TABLES / "forecast_baselines_backtest.csv"), "summary": summary(bt)},
        "horizons": horizons,
    }
    out.write_text(json.dumps(frozen, indent=1) + "\n")
    Path(str(out) + ".sha256").write_text(f"{oos.sha256_of(out)}  {out.name}\n")
    print(f"wrote {out} and {TABLES / 'forecast_baselines_backtest.csv'}")
    for h in horizons:
        f = h["fleet"]
        print(f"  to {h['through']}: " + "; ".join(f"{n} {v['expected']:.0f} (forecast {v['forecast_expected_same_models']:.0f}, "
                                                    f"{v['models']} models)" for n, v in f.items()))


if __name__ == "__main__":
    main()

"""Survivorship check: the full-history results are for the models still reporting in Q3 2026. Models retired
earlier were left out; if they were retired because they failed often, the kept fleet is a survivor sample and
the brand, wear-out and workload results could lean on that. This reruns those results on every data HDD model
(data/processed_all, built by `python -m bbrel.history --combine data/processed_all/drive_days.parquet` and
`python -m bbrel.prep --daily data/processed_all/drive_days.parquet --out data/processed_all`), next to the
current-models build (data/processed).

    PYTHONPATH=src python scripts/survivorship.py
Writes reports/tables/survivorship_*.csv and reports/survivorship.json.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from bbrel import DUCKDB_MEMORY, DUCKDB_THREADS, afr, apc, timeline, warranty
from bbrel.weibull import fit_weibull_ltrc, retruncate
from bbrel.paths import DATA

warnings.filterwarnings("ignore")
TABLES = Path("reports/tables")
MIN_WEIBULL_FAILURES = 20      # as run_all
WORKLOAD_MIN_DRIVES = 400


def year_cuts(drives: pd.DataFrame) -> list:
    d0, d1 = pd.Timestamp(drives.first_date.min()).date(), pd.Timestamp(drives.last_date.max()).date()
    return [timeline.year_start(d0)] + [timeline.year_span(y)[1] + pd.Timedelta(1, "D")
                                        for y in range(timeline.study_year(d0), timeline.study_year(d1) + 1)]


def fleet_by_year(proc: Path) -> pd.DataFrame:
    d = pd.read_parquet(proc / "daily_counts.parquet")
    d["study_year"] = timeline.study_year(d.date).to_numpy()
    g = d.groupby("study_year").agg(drive_days=("drives", "sum"), failures=("failures", "sum"),
                                    models=("model", "nunique")).reset_index()
    g["afr_pct"] = 100 * g.failures / (g.drive_days / 365)
    return g


def weibull_regimes(drives: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in drives[drives.age_ok].groupby("model"):
        if g.event.sum() < MIN_WEIBULL_FAILURES:
            continue
        e, x, ev, *_ = retruncate(g.entry_age_d / 365.25, g.exit_age_d / 365.25, g.event)
        if ev.sum() < MIN_WEIBULL_FAILURES:
            continue
        s = fit_weibull_ltrc(e, x, ev).summary()
        rows.append({"model": model, "manufacturer": g.manufacturer.iloc[0], "failures": int(g.event.sum()),
                     "beta": s["beta"], "beta_lo": s["beta_lo"], "beta_hi": s["beta_hi"], "regime": s["regime"],
                     "age_max_y": float(g.exit_age_d.max() / 365.25)})
    return pd.DataFrame(rows)


def workload(proc: Path, drives: pd.DataFrame) -> dict:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS};")
    wl = warranty.workload_per_drive(con, proc / "drive_days.parquet", proc / "drives.parquet")
    lmk = warranty.workload_landmark(con, proc / "drive_days.parquet", proc / "drives.parquet",
                                     origins=timeline.origins(pd.Timestamp(drives.last_date.max()).date()) or None)
    con.close()
    wm = warranty.workload_models(wl)
    usable = wm[wm.usable & (wm.drives >= WORKLOAD_MIN_DRIVES)].model.tolist()
    return {**warranty.workload_trend(lmk, usable), "models": len(usable)}


def run(proc: Path, name: str) -> tuple[dict, dict]:
    drives = pd.read_parquet(proc / "drives.parquet")
    cuts = year_cuts(drives)
    out, tabs = {"build": name, "drives": int(len(drives)), "failures": int(drives.event.sum()),
                 "models": int(drives.model.nunique()), "age_ok_drives": int(drives.age_ok.sum()),
                 "age_ok_failures": int((drives.age_ok & drives.event).sum())}, {}
    fy = fleet_by_year(proc)
    tabs["fleet"] = fy.assign(build=name)
    out["afr_pct_all_years"] = float(100 * fy.failures.sum() / (fy.drive_days.sum() / 365))

    # "Other" (one small model in the all-models build, no age-usable failures) has no estimable brand term
    irr, info = afr.poisson_glm_split(drives[drives.manufacturer != "Other"], cuts, year_term=True)
    tabs["glm"] = irr.assign(build=name)
    out["glm_dispersion"] = info.get("dispersion")
    cells = apc.model_cells(drives, cuts)
    cr = apc.cluster_robust_brand(cells)
    tabs["brand_clustered"] = cr.assign(build=name)
    eff, yrs, ages, m, cc = apc.model_effects(cells)
    first = pd.to_datetime(drives.groupby("model").first_date.min()).dt.year
    br, bi = apc.brand_meta(eff)
    brv, bvi = apc.brand_meta(eff, vintage=first)
    tabs["brand_meta"] = pd.concat([br.assign(vintage=False), brv.assign(vintage=True)]).assign(build=name)
    out["brand_meta"] = {"tau2": bi["tau2"], "tau2_with_vintage": bvi["tau2"], "models": bi["models"]}
    tabs["age"] = ages.assign(build=name)
    tabs["year"] = apc.decompose_years(cc, m, yrs).assign(build=name)

    wr = weibull_regimes(drives)
    tabs["weibull"] = wr.assign(build=name)
    out["weibull"] = {"models": int(len(wr)), "regimes": wr.regime.value_counts().to_dict()}
    out["workload"] = workload(proc, drives)
    return out, tabs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", type=Path, default=DATA)
    p.add_argument("--all", type=Path, default=Path("data/processed_all"))
    a = p.parse_args()
    res, tabs = {}, {}
    for proc, name in ((a.current, "current models"), (a.all, "all models")):
        print("==", name, proc, flush=True)
        r, t = run(proc, name)
        res[name] = r
        for k, v in t.items():
            tabs.setdefault(k, []).append(v)
    for k, v in tabs.items():
        pd.concat(v, ignore_index=True).to_csv(TABLES / f"survivorship_{k}.csv", index=False)
    # the retired models themselves: which, how many failures, how they compare
    cur = set(pd.read_parquet(a.current / "drives.parquet", columns=["model"]).model.unique())
    alld = pd.read_parquet(a.all / "drives.parquet")
    ret = alld[~alld.model.isin(cur)].groupby(["model", "manufacturer"]).agg(
        drives=("serial_number", "size"), failures=("event", "sum"), drive_days=("drive_days", "sum"),
        last_date=("last_date", "max"), age_ok=("age_ok", "mean")).reset_index()
    ret["afr_pct"] = 100 * ret.failures / (ret.drive_days / 365)
    ret = ret.sort_values("failures", ascending=False)
    ret.to_csv(TABLES / "survivorship_retired_models.csv", index=False)
    res["retired_models"] = {"models": int(len(ret)), "drives": int(ret.drives.sum()),
                             "failures": int(ret.failures.sum()),
                             "afr_pct": float(100 * ret.failures.sum() / (ret.drive_days.sum() / 365)),
                             "by_manufacturer": ret.groupby("manufacturer").apply(
                                 lambda g: {"models": int(len(g)), "failures": int(g.failures.sum()),
                                            "afr_pct": float(100 * g.failures.sum() / (g.drive_days.sum() / 365))},
                                 include_groups=False).to_dict()}
    Path("reports/survivorship.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

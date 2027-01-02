"""The action plan priced for the alarm rule in use, the alarms already standing, and the one large purchase.

    BBREL_DATA=<full history> BBREL_DUCKDB_MEMORY=48GB PYTHONPATH=src python scripts/rule_in_use.py

1. The five-year simulation (policy_sim) for two rules: the rule in use (pending, offline-uncorrectable or reported
   uncorrectable above zero) and the same rule plus reallocated-sector growth, which the designed experiment rejected.
   For each: unplanned failures, drives swapped, cost against running to failure, the cost ratio at which it breaks even,
   and the share of avoided failures that, if they had only been pulls of sound drives, would end the saving at 10:1.
2. The backlog: drives in service on the last day whose counters already meet the rule in use. What such drives did in past
   years says what swapping them is worth: of those standing on 30 September, the share that failed within a year.
3. HUH721212ALN604: replace all now, or act on alarms only, priced from what its never-alarmed drives did last year: how
   often they raised a first alarm and how often they failed without one. Plus how much worse those rates would have to
   get before replacing every drive now won.
4. The worst model, ST24000NM002H: what its alarms are worth under the rule in use.

Writes reports/rule_in_use.json and reports/tables/rule_in_use_*.csv.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from bbrel import DUCKDB_MEMORY, DUCKDB_THREADS, warranty
from bbrel import forecast as fc
from bbrel import policy_sim as ps

PROC = Path(os.environ.get("BBREL_DATA", "data/processed"))
TABLES, OUT = Path("reports/tables"), Path("reports/rule_in_use.json")
FREEZE, H, SEEDS, LINK_D, CP = "2026-09-30", 5.0, 3, 365, 10
RATIOS = (2, 3, 5, 10, 20)
RULES = {"rule in use": False, "plus reallocated growth": True}
HUH, ST24 = "HUH721212ALN604", "ST24000NM002H"
NEW_AFR, NEW_CATCH = 0.010, 0.53                 # a new drive, as in plan_pricing.py


def params(d: pd.DataFrame) -> ps.MonitoringParams:
    return ps.params_from_alarms(d.event.astype(bool).to_numpy(), d.fd.to_numpy(), d.ld.to_numpy(), d.drive_days.to_numpy(),
                                 d.first_alarm.to_numpy(dtype=float), LINK_D)


def simulate(fd, drives, first) -> tuple[pd.DataFrame, dict]:
    life = fc.fit_life_models(fc.as_of(fd, fc.day(FREEZE)))
    slots, curves = ps.build_slots(fd, FREEZE), ps.curves_from_life_models(life)
    hz = warranty.hazard_by_age_year(drives[drives.age_ok])
    new = ps.cumhaz_piecewise(hz[hz.age_y < 8].afr.to_numpy() / 100)
    rows, par = [], {}
    for rule, d in first.items():
        mon = params(d)
        par[rule] = {"catch": mon.catch, "lead_median_d": float(np.median(mon.lead_days)), "false_alarm_rate": mon.false_alarm_rate}
        for pol in ("run to failure", "monitoring"):
            for seed in range(SEEDS):
                t = ps.summarize(ps.simulate(slots, curves, new, {}, mon, pol, H, seed=seed), len(slots), pol, H)
                rows.append(t.assign(rule=rule, seed=seed))
    return pd.concat(rows, ignore_index=True), par


def backlog(con) -> pd.DataFrame:
    """Drives in service each 30 September with the rule in use already met, and what they did in the next year."""
    firing = "(coalesce(pending_sectors,0)+coalesce(offline_uncorrectable,0)>0 OR coalesce(reported_uncorrectable,0)>0)"
    days = ", ".join(f"DATE '{y}-09-30'" for y in range(2018, 2027))
    return con.execute(f"""
        SELECT year(d.date) AS y, f.model, {firing} AS standing, count(*) AS drives,
               sum((f.event AND f.last_date > d.date AND f.last_date <= d.date + 365)::INT) AS failed_1y
        FROM '{PROC / 'drive_days.parquet'}' d JOIN '{PROC / 'drives.parquet'}' f USING (serial_number)
        WHERE d.date IN ({days}) AND NOT (f.event AND f.last_date = d.date) GROUP BY ALL""").df()


def huh(first: pd.DataFrame) -> dict:
    """HUH721212ALN604's drives priced on what its own drives did last year. Many of its failures come years after the first
    alarm, so a catch rate with a one-year link misses them. Counting drives that had never alarmed avoids the question:
    how often they raised a first alarm, and how often they failed without one."""
    d = first[first.model == HUH]
    end = d.ld.max()
    fa = d.first_alarm.to_numpy(dtype=float)
    fa = np.where(np.isnan(fa), np.inf, fa)
    ld, ev = d.ld.to_numpy(float), d.event.astype(bool).to_numpy()
    a = np.maximum(d.fd.to_numpy(float), end - 365)
    b = np.minimum(ld, fa)
    clean = b > a
    years = (b - a)[clean].sum() / ps.Y
    alarm = ((fa <= ld) & clean).sum() / years
    silent_n = (ev & (fa >= ld) & clean).sum()
    failed = ev & (ld > end - 365)
    here = (ld == end) & ~ev
    alarmed, n = int((here & (fa < np.inf)).sum()), int(here.sum())
    generic = ps.params_from_alarms(first.event.astype(bool).to_numpy(), first.fd.to_numpy(), first.ld.to_numpy(),
                                    first.drive_days.to_numpy(), first.first_alarm.to_numpy(dtype=float), LINK_D)
    r_new = NEW_AFR * (NEW_CATCH + (1 - NEW_CATCH) * CP) + generic.false_alarm_rate   # a new drive's yearly cost
    t = (np.arange(0, H, 0.01) + 0.005)

    def alarms_only(growth: float) -> float:
        """Alarmed drives swapped now, the rest as they alarm or fail; both rates multiplied by `growth`."""
        la, ls = alarm * growth, silent_n / years * growth
        dens = np.exp(-(la + ls) * t) * 0.01
        return alarmed * (1 + r_new * H) + (n - alarmed) * float((dens * (la * (1 + r_new * (H - t)) + ls * (CP + r_new * (H - t)))).sum())

    now = n * (1 + r_new * H)
    grid = np.arange(1, 40, 0.1)
    return {"drives": n, "ever_alarmed": alarmed, "never_alarmed_drive_years": float(years), "first_alarm_rate": float(alarm),
            "silent_failure_rate": float(silent_n / years), "failures_last_year": int(failed.sum()),
            "failures_last_year_alarmed_before": float((failed & (fa < ld)).sum() / failed.sum()),
            "failures_last_year_alarmed_within_1y": float((failed & (fa < ld) & (ld - fa <= LINK_D)).sum() / failed.sum()),
            "new_cost_per_year": float(r_new), "replace_now": float(now), "alarms_only": alarms_only(1.0), "alarms_only_rates_doubled": alarms_only(2.0),
            "rates_times_to_break_even": next((float(g) for g in grid if alarms_only(g) >= now), None)}


def main() -> None:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS}")
    fd, drives = fc.load_drives(PROC / "drives.parquet"), pd.read_parquet(PROC / "drives.parquet")
    first = {r: ps.first_alarms(PROC / "drive_days.parquet", PROC / "drives.parquet", growth=g) for r, g in RULES.items()}
    by_year, par = simulate(fd, drives, first)
    by_year.to_csv(TABLES / "rule_in_use_by_year.csv", index=False)
    cnt = ["unplanned_failures", "planned_swaps", "removals_backblaze"]
    tot = by_year.groupby(["rule", "policy", "seed"])[cnt].sum().groupby(["rule", "policy"]).mean()
    yr = by_year.groupby(["rule", "policy", "year"])[cnt].mean()
    rules = {}
    for r in RULES:
        a, m = tot.loc[(r, "run to failure")], tot.loc[(r, "monitoring")]
        avoided = a.unplanned_failures - m.unplanned_failures
        rules[r] = par[r] | {
            "failures_run_to_failure": a.unplanned_failures, "failures": m.unplanned_failures, "failures_avoided": avoided,
            "drives_swapped_run_to_failure": a.removals_backblaze, "drives_swapped": m.removals_backblaze,
            "break_even_ratio": m.planned_swaps / avoided, "year1_removals": yr.loc[(r, "monitoring", 0), "removals_backblaze"],
            "failures_by_year": yr.loc[(r, "monitoring")].unplanned_failures.round().tolist(),
            "pull_share_that_ends_the_saving": (a.unplanned_failures * CP - m.unplanned_failures * CP - m.planned_swaps) / ((CP - 1) * avoided),
            "cost_vs_rtf": {c: (m.unplanned_failures * c + m.planned_swaps) / (a.unplanned_failures * c) for c in RATIOS}}
    bl = backlog(con)
    bl.to_csv(TABLES / "rule_in_use_backlog.csv", index=False)
    g = bl.groupby(["y", "standing"])[["drives", "failed_1y"]].sum()
    hist = g[g.index.get_level_values(0) < 2026]
    now = bl[(bl.y == 2026) & bl.standing]
    last = g.loc[(2025, True)]
    p_last, p0_last = last.failed_1y / last.drives, g.loc[(2025, False)].failed_1y / g.loc[(2025, False)].drives
    d = first["rule in use"]
    end = d.ld.max() - LINK_D
    inc = d[(d.first_alarm > d.fd) & (d.first_alarm <= end)]
    inc = inc.assign(f1=inc.event.astype(bool) & (inc.ld - inc.first_alarm <= LINK_D))
    st = inc[inc.model == ST24]
    res = {"freeze": FREEZE, "link_d": LINK_D, "horizon_y": H, "cost_ratio": CP, "rules": rules,
           "backlog": {"drives": int(now.drives.sum()), "by_model": now.set_index("model").drives.sort_values(ascending=False).head(10).to_dict(),
                       "standing_2025": int(last.drives), "failed_within_1y_2025": float(p_last), "others_2025": float(p0_last),
                       "break_even_2025": float(1 / (p_last - p0_last)),
                       "by_year": {int(y): float(r.failed_1y / r.drives) for (y, s), r in hist.iterrows() if s}},
           "huh": huh(first["rule in use"]),
           "st24": {"alarms": int(len(st)), "failed_1y": float(st.f1.mean()), "catch_1y": params(d[d.model == ST24]).catch},
           "first_alarm_failed_1y": float(inc.f1.mean()),
           "caught_any_time_before": float((d.event.astype(bool) & (d.first_alarm < d.ld)).fillna(False).sum() / d.event.sum())}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

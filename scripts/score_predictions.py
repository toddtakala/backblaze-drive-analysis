"""Score the frozen predictions against data ingested after the freeze date.

After a new quarter is unzipped to data/, ingested and prepped (`python -m bbrel.ingest && python -m bbrel.prep`):

    .venv/bin/python scripts/score_predictions.py                  # through the last day of the data
    .venv/bin/python scripts/score_predictions.py --through 2026-12-31

Writes predictions/score_through_<date>.json. `--rehearse` runs every scoring rule on the last quarter before the
freeze date instead, to check that the script works; those numbers are in-sample and are printed, not saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, "src")
from bbrel import alarms, cm_efficacy, forecast, lse, oos, shrinkage, spares  # noqa: E402

PROC, OUT = Path("data/processed"), Path("predictions")
DD, DR, DC = PROC / "drive_days.parquet", PROC / "drives.parquet", PROC / "daily_counts.parquet"
SCREEN_WINDOW, SCREEN_BURN_IN = 3, 3                     # as in run_all.py


def iso(day: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=day)).isoformat()


def month_end(d: date) -> bool:
    return (d + timedelta(days=1)).day == 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default=str(OUT / "frozen_2026-09-30.json"))
    ap.add_argument("--through")
    ap.add_argument("--rehearse", action="store_true")
    a = ap.parse_args()

    sha = Path(a.frozen + ".sha256").read_text().split()[0]
    if oos.sha256_of(a.frozen) != sha:
        sys.exit(f"{a.frozen} does not match its recorded sha256: the frozen predictions were changed.")
    fz = json.load(open(a.frozen))
    P = fz["predictions"]
    last = duckdb.sql(f"SELECT max(last_date)::VARCHAR FROM '{DR}'").fetchall()[0][0]
    freeze = fz["data_through"]
    if a.rehearse:
        fzd = date.fromisoformat(freeze)
        after = (date(fzd.year, 3 * ((fzd.month - 1) // 3) + 1, 1) - timedelta(days=1)).isoformat()
        through = freeze
        print(f"REHEARSAL on {after} .. {through}: in-sample, checks the mechanics only\n")
    else:
        after, through = freeze, a.through or last
        if through <= freeze or last <= freeze:
            sys.exit(f"The data end on {last}; nothing after the freeze date {freeze} to score yet.")
        if through > last:
            sys.exit(f"--through {through} is after the last day of data, {last}.")
    t0, t1 = forecast.day(after), forecast.day(through)
    res = {"frozen": a.frozen, "frozen_sha256": sha, "scored_after": after, "scored_through": through,
           "rehearsal": a.rehearse}

    # ---- 1. failure forecast
    hz = next((h for h in P["failure_forecast"]["horizons"] if h["through"] == through), None)
    if a.rehearse:
        hz = P["failure_forecast"]["horizons"][0]
    if hz is None:
        res["failure_forecast"] = {"skipped": f"{through} is not a frozen horizon "
                                              f"({[h['through'] for h in P['failure_forecast']['horizons']]})"}
    else:
        fd = forecast.load_drives(DR)
        res["failure_forecast"] = oos.score_forecast(hz["fleet"], hz["models"], oos.frozen_fleet_failures(fd, t0, t1))

    # ---- 2. early-warning watch list
    drives = pd.read_parquet(DR)
    drives["event"] = drives.event.astype(bool)
    scr = shrinkage.screen(shrinkage.monthly_cells(drives), window=SCREEN_WINDOW, burn_in=SCREEN_BURN_IN)
    month = through[:7]
    row = scr[scr.month == month].set_index("model")
    d_after, d_through = date.fromisoformat(after), date.fromisoformat(through)
    months_after = 12 * (d_through.year - d_after.year) + d_through.month - d_after.month
    full = months_after >= SCREEN_WINDOW and month_end(d_through) and month_end(d_after)
    wl = []
    for m in P["early_warning_watch_list"]["models"]:
        r = row.loc[m["model"]] if m["model"] in row.index else None
        wl.append({"model": m["model"], "frozen_ratio": m["ratio"],
                   **({"screened": False} if r is None else
                      {"screened": True, "observed": int(r.observed), "expected": float(r.expected),
                       "ratio": float(r.ratio), "ratio_lo": float(r.ratio_lo), "confirmed": bool(r.ratio_lo > 1),
                       "still_flagged": bool(r.flag_eb)})})
    scored = [w for w in wl if w["screened"]]
    res["early_warning_watch_list"] = {
        "screen_month": month, "window_is_wholly_after_freeze": bool(full),
        "flagged": len(wl), "screened": len(scored), "confirmed": sum(w["confirmed"] for w in scored),
        "expected_confirmed": P["early_warning_watch_list"]["expected_confirmed"], "models": wl}

    # ---- 3. alarm catch rates
    con = alarms.connect()
    alarms.build_policy(con, DD, DR)
    drv, _ = cm_efficacy.summarize_drives(con)
    f = cm_efficacy.failures(drv)
    f = f[(f.fail_day > t0) & (f.fail_day <= t1)].copy()
    f["lead7"] = f.first_alarm.notna() & (f.first_alarm <= f.fail_day - 7)
    C = P["alarm_catch_rate"]
    res["alarm_catch_rate"] = {
        "fleet": {"any_lead": oos.score_share(C["fleet"]["any_lead"], int(f.caught.sum()), len(f)),
                  "lead_7d": oos.score_share(C["fleet"]["lead_7d"], int(f.lead7.sum()), len(f))},
        "by_model": {m: {"any_lead": oos.score_share(v["any_lead"], int(g.caught.sum()), len(g)),
                         "lead_7d": oos.score_share(v["lead_7d"], int(g.lead7.sum()), len(g))}
                     for m, v in C["by_model"].items() for g in [f[f.model == m]]}}

    # ---- 4. pending-sector prevalence
    _, per = lse.daily_summary(con, DD, DR, after=after, through=through)
    L = P["pending_sector_prevalence"]
    res["pending_sector_prevalence"] = {
        "fleet": oos.score_ratio(L["fleet"], per.pos_days, per.days),
        "by_model": {m: oos.score_ratio(v, g.pos_days, g.days)
                     for m, v in L["by_model"].items() for g in [per[per.model == m]]}}

    # ---- 5. spares stock
    start = iso(t0 + 1)
    w = spares.weekly_counts(con, DC, start, (t1 - t0) // 7)
    w = w[w.week >= 0]
    F = spares.pool_matrix(w)
    S = P["spares_stock"]
    res["spares_stock"] = {"weeks": int(len(F)), "target_short_share": round(1 - S["service"], 3),
                           "by_lead_weeks": [oos.score_stock(v, F, int(k)) for k, v in S["stock_by_lead_weeks"].items()]}
    con.close()

    show(res)
    if not a.rehearse:
        out = OUT / f"score_through_{through}.json"
        out.write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f"\nwrote {out}")


def show(r: dict) -> None:
    print(f"scored {r['scored_after']} .. {r['scored_through']}")
    f = r["failure_forecast"]
    if "skipped" in f:
        print("forecast: skipped,", f["skipped"])
    else:
        print(f"forecast: expected {f['expected']:.0f} ({f['pi'][0]}-{f['pi'][1]}), actual {f['actual']} "
              f"({f['actual_over_expected']:.2f}x), inside interval: {f['inside_pi']}; "
              f"{100 * f['model_coverage']:.0f} % of {f['models']} models inside theirs")
    e = r["early_warning_watch_list"]
    print(f"watch list ({e['screen_month']}, window wholly after the freeze: {e['window_is_wholly_after_freeze']}): "
          f"{e['confirmed']} of {e['screened']} screened confirmed (expected about {e['expected_confirmed']} of {e['flagged']})")
    for k, lab in (("any_lead", "alarm before failure"), ("lead_7d", "alarm 7+ days before")):
        c = r["alarm_catch_rate"]["fleet"][k]
        if c["n"]:
            print(f"catch, {lab}: frozen {100 * c['frozen']:.1f} %, now {100 * c['observed']:.1f} % "
                  f"({100 * c['lo']:.1f}-{100 * c['hi']:.1f}, n = {c['n']}), consistent: {c['consistent']}")
    p = r["pending_sector_prevalence"]["fleet"]
    print(f"pending sectors: frozen {100 * p['frozen']:.2f} %, now {100 * p['observed']:.2f} % "
          f"({100 * p['lo']:.2f}-{100 * p['hi']:.2f}), consistent: {p['consistent']}")
    for s in r["spares_stock"]["by_lead_weeks"]:
        if s["windows"]:
            print(f"spares, {s['lead_weeks']}-week lead: {100 * s['short_share']:.1f} % of model-windows short "
                  f"({s['windows']} windows; target {100 * r['spares_stock']['target_short_share']:.0f} %)")


if __name__ == "__main__":
    main()

"""How much of the 7-day failure model is the technicians' rule? (bbrel.leakage; write-up in docs/technician-rule.md)

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/leakage_study.py
    PYTHONPATH=src python scripts/leakage_study.py --figure          # redraw figure 44 from the tables only
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/leakage_study.py --figure

Fits the service model's recipe on each yearly test set of the full history and writes reports/tables/leakage_*.csv,
reports/leakage.json and figure 44. Reads data/processed (features_all.parquet from run_all.py, drive_days and drives).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from bbrel import alarms, cm_efficacy, leakage, predict, timeline
from bbrel import service_model as sm
from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
from bbrel.paths import DATA as PROC

TABLES = Path("reports/tables")
COLS = ["date", "serial_number", "model", "manufacturer"] + sm.BASE + ["label", "fail_date", "weight"]
FIRST_YEAR = 2019            # as the yearly prediction tests (run_all.PREDICT_FIRST_YEAR)


def figure() -> None:
    """44: does the failure model predict drives, or technicians?"""
    setup()
    onset = pd.read_csv(TABLES / "leakage_onset.csv")
    later = pd.read_csv(TABLES / "leakage_later.csv")
    lead = pd.read_csv(TABLES / "leakage_by_lead.csv")
    hol = pd.read_csv(TABLES / "leakage_holiday.csv")
    fig, ((a1, a2), (a3, a4)) = plt.subplots(2, 2, figsize=(12, 8.6))

    # a: first warnings during the shutdown against the weeks around it
    style = {"pending / uncorrectable": ("-", "pending or uncorrectable"),
             "reallocation growth only": ("--", "reallocation growth only")}
    for kind, (ls, kname) in style.items():
        for onset_, color, oname in (("around", SERIES[0], "weeks around it"), ("holiday", SERIES[1], "holiday shutdown")):
            g = onset[(onset.kind == kind) & (onset.onset == onset_)].sort_values("days")
            a1.fill_between(g.days, 100 * g.lo, 100 * g.hi, color=color, alpha=0.15, lw=0)
            a1.plot(g.days, 100 * g.failed, ls, color=color, marker="o", ms=4, label=f"{kname}, {oname}")
    a1.set_xscale("log")
    plain_log_ticks(a1, [7, 14, 30, 90, 180, 365])
    a1.set_xlabel("Days after the drive's first SMART warning")
    a1.set_ylabel("% failed")
    a1.set_ylim(0, 40)
    a1.set_title("Warned while nobody pulls drives: they fail as often", fontsize=10)
    a1.legend(fontsize=7.5, loc="upper left")

    # b: flagged drive-days not followed by a failure within 7 days
    order = sorted(later.days.unique(), key=lambda d: int(d.split("-")[0]))
    med = later.groupby(["days", "flagged"]).failure_share.median().unstack().loc[order]
    per_year = later.pivot_table(index=["label", "days"], columns="flagged", values="failure_share")
    ratio = (per_year[True] / per_year[False]).groupby(level="days").median()      # as in the write-up
    x = np.arange(len(med))
    a2.set_axisbelow(True)
    for k, (fl, color, name) in enumerate(((True, SERIES[0], "flagged by the model"), (False, NEUTRAL, "not flagged"))):
        a2.bar(x + (k - 0.5) * 0.36, 100 * med[fl], 0.36, color=color, label=name)
    for i, d in enumerate(med.index):
        a2.text(i, 100 * med.loc[d, True] * 2.2, f"{ratio[d]:.0f}× the unflagged rate", ha="center",
                color=TEXT_2, fontsize=9)
    a2.set_yscale("log")
    plain_log_ticks(a2, [0.01, 0.1, 1, 10, 100], axis="y")
    a2.set_ylim(0.01, 200)
    a2.set_xticks(x, [f"days {d.replace('-', '–')}" for d in med.index])
    a2.set_ylabel("% failing, median of 7 test years (log scale)")
    a2.set_title("Flagged but not removed within the week: risk stays high", fontsize=10)
    a2.legend(fontsize=8, loc="upper left")

    # c: recall by days before failure
    piv = lead.pivot(index="lead_d", columns="label", values="recall")
    a3.fill_between(piv.index, 100 * piv.min(axis=1), 100 * piv.max(axis=1), color=SERIES[0], alpha=0.18, lw=0,
                    label="range over 7 test years")
    a3.plot(piv.index, 100 * piv.median(axis=1), "-o", color=SERIES[0], ms=5, label="median")
    a3.set_xticks(piv.index, ["failure\nday"] + [str(i) for i in piv.index[1:]])
    a3.set_xlabel("Days before the recorded failure")
    a3.set_ylabel("% of failure-week drive-days flagged")
    a3.set_ylim(0, 70)
    a3.set_title("Not just the day the technician acts", fontsize=10)
    a3.legend(fontsize=8, loc="lower left")

    # d: holidays against normal weeks, by test year
    h = hol.pivot(index="label", columns="period")
    x = np.arange(len(h))
    for col, color, name in (("base_rate", NEUTRAL, "failures within 7 days (base rate)"),
                             ("precision", SERIES[1], "precision of the model's alarms"),
                             ("lift", SERIES[0], "lift: how well it ranks drives")):
        a4.plot(x, h[col]["holiday"] / h[col]["normal"], "-o", color=color, ms=5, label=name)
    a4.axhline(1, color=TEXT_2, lw=1, ls=":")
    a4.set_xticks(x, h.index, rotation=45)
    a4.set_ylabel("holiday ÷ normal weeks")
    a4.set_ylim(0, 1.8)
    a4.set_title("Holidays: fewer recorded failures, same ranking", fontsize=10)
    a4.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    save(fig, "44_technician_rule")


def main() -> None:
    if "--figure" in sys.argv:
        figure()
        return
    f = pd.read_parquet(PROC / "features_all.parquet", columns=COLS)
    day = np.asarray(f.date, dtype="datetime64[D]")
    last = day.max()
    follow_until = str(last - np.timedelta64(90, "D"))
    td = lambda n: np.timedelta64(n, "D")  # noqa: E731
    tabs = {k: [] for k in ("summary", "by_lead", "by_class", "holiday", "later")}
    year = FIRST_YEAR
    while True:
        y0 = np.datetime64(f"{year}-10-01", "D")
        test_end = np.datetime64(f"{year + 1}-09-30", "D") - td(predict.HORIZON - 1)
        if test_end > last - td(predict.HORIZON - 1):
            break
        start = np.datetime64(f"{year - predict.TRAIN_YEARS}-10-01", "D")
        tr = f[(day >= start) & (day <= y0 - td(predict.GAP_DAYS))]
        te = f[(day >= y0) & (day <= test_end)]
        r = leakage.year_tables(tr, te, follow_until)
        label = timeline.label(year)
        tabs["summary"].append({"study_year": year, "label": label, **r["summary"]})
        for k in ("by_lead", "by_class", "holiday", "later"):
            tabs[k] += [{"study_year": year, "label": label, **x} for x in r[k]]
        print(f"{label}: PR-AUC {r['summary']['pr_auc']:.4f}, without failure day "
              f"{r['summary']['pr_auc_without_failure_day']:.4f}; holiday precision "
              f"{r['holiday'][1]['precision']:.4f} vs {r['holiday'][0]['precision']:.4f}")
        year += 1

    con = alarms.connect()
    alarms.build_policy(con, PROC / "drive_days.parquet", PROC / "drives.parquet")
    drv, _ = cm_efficacy.summarize_drives(con)
    onset = leakage.onset_comparison(cm_efficacy.incident_alarms(drv))

    out = {k: pd.DataFrame(v) for k, v in tabs.items()} | {"onset": onset}
    for k, v in out.items():
        v.to_csv(TABLES / f"leakage_{k}.csv", index=False)
    s, h, c, la = out["summary"], out["holiday"], out["by_class"], out["later"]
    hp = h.pivot(index="study_year", columns="period")
    M = {"years": int(len(s)),
         "median": {k: float(s[k].median()) for k in ("pr_auc", "pr_auc_without_failure_day", "pr_auc_future_refit",
                                                       "pr_auc_without_changes", "failure_day_share_of_positives")},
         "holiday_precision_ratio": [float(x) for x in hp.precision.holiday / hp.precision.normal],
         "holiday_lift_ratio": [float(x) for x in hp.lift.holiday / hp.lift.normal],
         "holiday_base_rate_ratio": [float(x) for x in hp.base_rate.holiday / hp.base_rate.normal],
         "by_class_median": c.groupby("class")[["share_of_positives", "share_of_healthy_days", "recall",
                                                 "share_of_flags", "roc_auc_within"]].median().to_dict("index"),
         "later_median": la.groupby(["days", "flagged"]).failure_share.median().unstack().rename(
             columns={True: "flagged", False: "not_flagged"}).to_dict("index")}
    Path("reports/leakage.json").write_text(json.dumps(M, indent=1) + "\n")
    print(json.dumps(M, indent=1))
    figure()


if __name__ == "__main__":
    main()

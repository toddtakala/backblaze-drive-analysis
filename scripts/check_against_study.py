"""Compare a full-history run with the committed one-year study, on the study's own year.

Where the full-history pipeline counts the same thing the study did, the last study year must match it
exactly: drive-days and failures for the fleet and for every model, and the daily counts behind the
u-chart. A full history built with --models-from keeps only the models still reporting then, so the
study's daily counts are rebuilt from its daily_counts.parquet (--study-daily) without the models the run
dropped, and those models are listed. Those are hard checks; the script exits 1 if any fails. Where the method is the same but its
inputs now come from the whole history (drive ages, age_ok flags, the workload landmark's usable models),
the numbers are printed side by side for review, not checked.

    python scripts/check_against_study.py            # against the study's reports/ (tag study-2025-26)
    python scripts/check_against_study.py --ref v1   # against another commit
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from bbrel import spc
from bbrel.paths import DATA

TABLES = Path("reports/tables")


def ref_file(ref: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{ref}:{path}"], check=True, capture_output=True, text=True).stdout


def ref_csv(ref: str, name: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(ref_file(ref, f"reports/tables/{name}.csv")))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", default="study-2025-26",
                   help="commit holding the one-year study's reports (default: the tag study-2025-26)")
    p.add_argument("--study-daily", type=Path, default=Path("data/processed_study/daily_counts.parquet"),
                   help="the one-year study's daily_counts.parquet")
    a = p.parse_args()
    study = json.loads(ref_file(a.ref, "reports/metrics.json"))
    full = json.loads(Path("reports/metrics.json").read_text())
    lo, hi = study["fleet"]["dates"]
    fails = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    ly = full["last_year"]
    check("last year is the study's year", ly["dates"] == [lo, hi], f"{ly['dates']} vs {[lo, hi]}")
    sd = pd.read_parquet(a.study_daily)
    fd = pd.read_parquet(DATA / "daily_counts.parquet")
    kept = set(fd.model)
    gone = sd[~sd.model.isin(kept)].groupby("model").agg(drive_days=("drives", "sum"), failures=("failures", "sum"),
                                                          last_seen=("date", "max"))
    check("study's daily counts add up to its metrics", (int(sd.drives.sum()), int(sd.failures.sum())) ==
          (study["fleet"]["drive_days"], study["fleet"]["failures"]))
    if len(gone):
        print(f"      {len(gone)} study models are not in this run (not reporting at its end):\n"
              + gone.to_string().replace("\n", "\n      ").join(["      ", ""]))
    sk = sd[sd.model.isin(kept)]
    want_dd, want_f = int(sk.drives.sum()), int(sk.failures.sum())
    check("fleet drive-days, study models kept", ly["drive_days"] == want_dd, f"{ly['drive_days']:,} vs {want_dd:,}")
    check("fleet failures, study models kept", ly["failures"] == want_f, f"{ly['failures']:,} vs {want_f:,}")

    sy = pd.read_csv(TABLES / "afr_by_study_year_model.csv")
    sy = sy[sy.study_year == pd.Timestamp(lo).year].set_index("model")
    ref = ref_csv(a.ref, "afr_by_model").set_index("model")
    both = ref.join(sy[["drive_days", "failures"]].add_suffix("_full"), how="left")
    bad = both[(both.drive_days != both.drive_days_full) | (both.failures != both.failures_full)]
    check(f"drive-days and failures for each of the study's {len(ref)} ranked models", bad.empty,
          "" if bad.empty else bad[["drive_days", "drive_days_full", "failures", "failures_full"]].to_string())

    u_ref = sk.groupby(sk.date.astype(str))[["drives", "failures"]].sum()
    u = pd.read_csv(TABLES / "u_chart_daily.csv").set_index("date")[["drives", "failures"]].loc[lo:hi]
    diff = (u_ref - u.reindex(u_ref.index)).abs().sum().sum()
    check("daily drives and failures behind the u-chart", len(u) == len(u_ref) and diff == 0,
          f"{len(u)} vs {len(u_ref)} days, total absolute difference {diff:g}")

    # control charts and special causes: the within-year (Phase I) charts and the study's own windows in
    # 2025-26 must equal the study's method applied to the study's daily counts for the models kept
    def same(a: pd.DataFrame, b: pd.DataFrame, cols) -> float:
        a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        if len(a) != len(b):
            return float("inf")
        return float(max((a[c].astype(float) - b[c].astype(float)).abs().max() for c in cols))

    cols = ["drives", "failures", "u", "center", "ucl_laney", "lcl_laney", "rule1", "rule1_laney", "rule4"]
    ud = pd.read_csv(TABLES / "u_chart_daily.csv")
    ud = ud[ud.study_year == pd.Timestamp(lo).year]
    e = same(ud, spc.u_chart(sk), cols)
    check("daily u′-chart within 2025–26 = the study's chart on the models kept", e < 1e-9, f"max difference {e:.3g}")
    uw = pd.read_csv(TABLES / "u_chart_weekly.csv")
    uw = uw[uw.study_year == pd.Timestamp(lo).year]
    e = same(uw, spc.weekly_u_chart(sk), cols)
    check("weekly u′-chart within 2025–26 = the study's chart on the models kept", e < 1e-9, f"max difference {e:.3g}")
    win = pd.read_csv(TABLES / "special_cause_windows.csv").set_index("window")
    ref_w = ref_csv(a.ref, "special_cause_windows").set_index("window")
    for name in ("holiday", "campaign"):
        mine = win.loc[f"study_{name}"]
        want = spc.window_rate_ratio(sk, mine.start, mine.end)
        e = max(abs(float(mine[k]) - want[k]) for k in ("failures", "rate_ratio", "rr_lo", "rr_hi"))
        check(f"study's {name} window in 2025–26 = its method on the models kept", e < 1e-9,
              f"rate ratio {mine.rate_ratio:.4f} ({mine.rr_lo:.3f}–{mine.rr_hi:.3f}); committed study "
              f"{ref_w.loc[name, 'rate_ratio']:.4f} ({ref_w.loc[name, 'rr_lo']:.3f}–{ref_w.loc[name, 'rr_hi']:.3f})")
    det = win.loc[["cluster"]] if "cluster" in win.index else win.iloc[:0]
    det = det[det.study_year == pd.Timestamp(lo).year]
    c0, c1 = ref_w.loc["campaign", "start"], ref_w.loc["campaign", "end"]
    hit = det[(det.start <= c1) & (det.end >= c0)]
    check("a detected 2025–26 cluster overlaps the study's campaign window", len(hit) > 0,
          "; ".join(f"{r.start} – {r.end}, rate ratio {r.rate_ratio:.3f}" for r in hit.itertuples())
          + f" (study: {c0} – {c1})")

    print("\nSame method, inputs from the whole history (for review):")
    t_s, t_f = study["warranty"]["workload"]["trend"], full["warranty"]["workload"].get("trend_last_origin", {})
    print(f"  workload landmark, rate ratio per doubling: study {t_s['rr_per_doubling']:.3f} "
          f"({t_s['drives']:,} drives, {t_s['failures']:,} failures, {t_s['models']} models); "
          f"last origin {t_f.get('rr_per_doubling', float('nan')):.3f} "
          f"({t_f.get('drives', 0):,} drives, {t_f.get('failures', 0):,} failures, {t_f.get('models', 0)} models)")
    print(f"  age-usable drives: study {study['fleet']['age_ok_drives']:,}; full history {full['fleet']['age_ok_drives']:,} "
          f"(of {full['fleet']['drives']:,})")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()

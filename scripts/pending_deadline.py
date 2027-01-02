"""A repair deadline for pending sectors, priced on the recalibrated fault tree.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/pending_deadline.py    # after tome_overlap.py
    PYTHONPATH=src python scripts/run_all.py --fault-tree                          # prices each deadline on the tree
    PYTHONPATH=src python scripts/pending_deadline.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/pending_deadline.py --figure

The tree's stripe branch, 98% of its top event, needs a pending sector on one of the 17 drives a rebuild reads; the
tome check measured that chance on each failure's surviving tome-mates at 35%. A repair deadline (every pending
sector rewritten, remapped or its drive replaced within D days of onset) shortens pending episodes, and so the share
of time a drive carries one.

Episodes come from the study's data drives over the same window as the tome check, July 2023 to September 2026: a
run of days with SMART 197 above zero that starts after a day at zero. Their durations are summarized by
Kaplan-Meier (an episode still pending at the end of the data is censored), and in steady state a drive's
prevalence is onset rate x mean time pending / (1 + the same) (bbrel.lse). A deadline caps the time pending at D, and
the prevalence with it rests only on episodes up to D days, which the window sees whole. Without a deadline the
formula leans on the long tail of episodes still open at the end of the data and gives 2.4%, where the drives were
pending on 1.66% of days. So a deadline scales prevalence by r(D) = prevalence with the deadline / the observed
prevalence, at most 1; the formula's own ratio (against its 2.4%) is kept as the optimistic case.

Each pending drive is then kept pending with probability r(D), independently: for a failure with n surviving mates,
x of them pending, the chance a 17-drive read meets one is 1 - sum_h P(h) (1 - r)^h, h hypergeometric (17 of n,
x pending), so pending sectors clustered in a tome stay clustered. Averaged over the failures, with 500 vault
resamples for the interval. scripts/run_all.py --fault-tree puts each deadline's chance through the tree.

Writes reports/pending_deadline.json and reports/tables/pending_deadline.csv; figure 72.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402

from bbrel import alarms, lse  # noqa: E402
from bbrel.paths import DATA as PROC  # noqa: E402

TABLES = ls.TABLES
OUT = Path("reports/pending_deadline.json")
READ = 17
GRID = list(range(1, 366))
B = 500


def era_episodes() -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Durations and ended flags of the episodes that start in the location window; the onset rate per drive-year
    not pending and the observed prevalence there."""
    con = alarms.connect()
    dd, dr = PROC / "drive_days.parquet", PROC / "drives.parquet"
    after = (ls.START - pd.Timedelta(1, "D")).date().isoformat()
    cells, _ = lse.daily_summary(con, dd, dr, after=after)
    rows = lse.positive_drive_days(con, dd, dr)
    drives = pd.read_parquet(dr, columns=["serial_number", "event", "last_date"])
    con.close()
    last = int((pd.Timestamp(drives.last_date.max()) - pd.Timestamp("1970-01-01")).days)
    ep = lse.episodes(rows, drives.set_index("serial_number").event.astype(bool), last)
    start = int((ls.START - pd.Timestamp("1970-01-01")).days)
    inc = ep[ep.incident & (ep.start >= start)]
    tot = cells[["days", "pos_days", "risk_days", "onsets"]].sum()
    onset = float(tot.onsets / tot.risk_days * lse.Y)
    return (inc.dur.to_numpy(), (inc.outcome != "open").to_numpy(), onset, float(tot.pos_days / tot.days),
            last - start + 1)


def q_with_ratio(per: pd.DataFrame, r: float) -> np.ndarray:
    """Per failure: chance a read of 17 of its n surviving mates meets a pending sector when each pending mate stays
    pending with probability r."""
    return lse.p_read_meets_mates(per.n, per.x, READ, r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    dur, ended, onset, observed, span = era_episodes()
    km_mean = lambda d: lse.restricted_mean_days(dur, ended, d)  # noqa: E731
    none = lse.steady_prevalence(onset, km_mean(span))
    print(f"{len(dur):,} episodes from {ls.START.date()}, {ended.mean():.1%} ended; onset {onset:.4f}/drive-year; "
          f"prevalence observed {observed:.4f}, steady state {none:.4f}", flush=True)
    per = pd.read_csv(TABLES / "tome_overlap_read17.csv")
    per = per[per.n >= READ].reset_index(drop=True)
    vaults = np.sort(per.vault_id.unique())
    vi = per.vault_id.map({v: i for i, v in enumerate(vaults)}).to_numpy()
    cnt = np.bincount(vi, minlength=len(vaults))
    rng = np.random.default_rng(0)
    K = rng.multinomial(len(vaults), np.full(len(vaults), 1 / len(vaults)), size=B)

    rows = []
    for d in GRID + [None]:
        m = km_mean(d) if d else km_mean(span)
        prev = lse.steady_prevalence(onset, m)
        r = min(1.0, prev / observed) if d else 1.0
        r_model = prev / none
        q = q_with_ratio(per, r)
        s = np.bincount(vi, q, minlength=len(vaults))
        reps = (K @ s) / (K @ cnt)
        rows.append({"deadline_d": d if d else np.nan, "mean_days_pending": m, "prevalence_steady": prev,
                     "prevalence_ratio": r, "q": float(q.mean()), "q_lo": float(np.quantile(reps, 0.025)),
                     "q_hi": float(np.quantile(reps, 0.975)), "prevalence_ratio_model": r_model,
                     "q_model": float(q_with_ratio(per, r_model).mean())})
    t = pd.DataFrame(rows)
    print(t[t.deadline_d.isin([1, 3, 7, 14, 30, 63, 90, 180, 365]) | t.deadline_d.isna()].round(4).to_string(),
          flush=True)
    TABLES.mkdir(exist_ok=True)
    t.to_csv(TABLES / "pending_deadline.csv", index=False)
    S = 1 - lse.km_cdf(dur, ended, np.array([1, 7, 30, 90, 365]))
    res = {"window_from": str(ls.START.date()), "episodes": int(len(dur)), "ended_share": float(ended.mean()),
           "onset_per_drive_year": onset, "prevalence_observed": observed, "prevalence_steady_no_deadline": none,
           "mean_days_pending_no_deadline": km_mean(span), "follow_days": span,
           "still_pending_after": {str(d): float(v) for d, v in zip((1, 7, 30, 90, 365), S)},
           "failures": int(len(per)), "q_no_deadline": float(t.q.iloc[-1]),
           "deadlines": t.replace({np.nan: None}).to_dict(orient="records")}
    OUT.write_text(json.dumps(res, indent=1) + "\n")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    res = json.loads(OUT.read_text())
    t = pd.DataFrame(res["deadlines"]).dropna(subset=["deadline_d"])
    ft = json.loads(Path("reports/metrics.json").read_text())["fault_tree"]
    rd = pd.DataFrame(ft["repair_deadline"]["rows"])
    tg = ft["repair_deadline"]
    pal = SERIES
    fig, ax = plt.subplots(1, 2, figsize=(14.2, 5.4))

    a = ax[0]
    a.plot(t.deadline_d, 100 * t.q, color=pal[0], lw=2, label="a 17-drive rebuild read meets one")
    a.fill_between(t.deadline_d, 100 * t.q_lo, 100 * t.q_hi, color=pal[0], alpha=0.2, lw=0)
    a.plot(t.deadline_d, 100 * t.prevalence_ratio, color=pal[2], lw=2, ls="--",
           label="a drive's share of time pending, against no deadline")
    a.axhline(100 * res["q_no_deadline"], color=pal[0], lw=0.8, ls=":")
    a.text(1.05, 100 * res["q_no_deadline"] + 1.5, f"no deadline: {100 * res['q_no_deadline']:.0f}%", fontsize=8.5,
           color=pal[0])
    for d in (7, 30, 90):
        r_ = t[t.deadline_d == d].iloc[0]
        a.annotate(f"{d} d: {100 * r_.q:.0f}%", (d, 100 * r_.q), xytext=(d * 1.6, 100 * r_.q + 14), fontsize=8.5,
                   arrowprops=dict(arrowstyle="-", lw=0.6, color=TEXT_2))
    a.set_xscale("log")
    a.set_xticks([1, 3, 7, 14, 30, 90, 365], ["1", "3", "7", "14", "30", "90", "365"])
    a.set(xlabel="repair deadline, days after a pending sector appears (log)", ylabel="%", ylim=(0, 105),
          title=f"Pending sectors under a repair deadline\n{res['episodes']:,} episodes since July 2023, "
                f"{100 * res['still_pending_after']['30']:.0f}% still pending after 30 days")
    a.legend(fontsize=8.5, loc="upper left")

    a = ax[1]
    a.plot(rd.deadline_d, 1e6 * rd.top, color=pal[0], lw=2, label="the tree, with a deadline")
    a.fill_between(rd.deadline_d, 1e6 * rd.top_lo, 1e6 * rd.top_hi, color=pal[0], alpha=0.2, lw=0)
    a.axhline(1e6 * tg["no_deadline"], color=pal[0], lw=0.8, ls=":")
    a.text(1.05, 1e6 * tg["no_deadline"] * 1.08, f"no deadline: {1e6 * tg['no_deadline']:.1f} in a million", fontsize=8.5,
           color=pal[0])
    a.axhline(1e6 * tg["before_check"], color=NEUTRAL, lw=1, ls="--")
    a.text(1.05, 1e6 * tg["before_check"] * 1.08, f"the tree before the check: {1e6 * tg['before_check']:.1f}",
           fontsize=8.5, color=TEXT_2)
    a.plot(rd.deadline_d, 1e6 * rd.whole_group, color=pal[1], lw=1.5, label="of which whole group lost (no pending needed)")
    for d in (7, 30, 90):
        r_ = rd[rd.deadline_d == d].iloc[0]
        a.annotate(f"{d} d: {1e6 * r_.top:.{2 if r_.top < 1e-6 else 1}f}\n1 in {r_.fleet_years:.0f} y", (d, 1e6 * r_.top),
                   xytext=(d * 0.45, 1e6 * r_.top * 2.1), fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=0.6, color=TEXT_2))
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks([1, 3, 7, 14, 30, 90, 365], ["1", "3", "7", "14", "30", "90", "365"])
    a.set(xlabel="repair deadline, days (log)", ylabel="data-loss events per million tome-years (log)",
          title=f"The top event under a repair deadline\nback to the tree's earlier 1.2 at {tg['deadline_for_before_check']} d,"
                f" to 1 in a million at {tg['deadline_for_1e-6']} d")
    a.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "72_pending_deadline")


if __name__ == "__main__":
    main()

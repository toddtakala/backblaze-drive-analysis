"""Latent sector errors, measured from SMART 197 (current pending sector count).

A sector the drive could not read is counted as pending until it is rewritten (and remapped if it fails again) or
read successfully on a retry. While it is pending, a read of that sector fails. For an erasure-coded group with all
its parity in use, a pending sector on a surviving drive is a lost stripe, so what the rebuild needs to know is the
chance that a drive carries at least one pending sector on the day it is read: the prevalence.

The redundancy model elsewhere takes that chance from the datasheet's unrecoverable-read limit (1 per 10^15 bits),
which is a bound, not a measurement. This module measures it:

* prevalence: the share of drive-days with a pending count above zero, with an interval that treats the drive, not
  the day, as the sampling unit;
* onsets: episodes that start (the count goes from zero to above zero) per drive-year at risk;
* what happens to an episode: cleared, the drive failed, the drive was removed, or still pending;
* the link between the two: in steady state prevalence = onset rate x mean time pending / (1 + the same), so
  a deadline for repairing pending sectors sets the prevalence. `prevalence_with_deadline` uses the restricted
  mean of the measured episode durations.

What it cannot see: sectors that have gone bad but have not been read since (they are not pending yet), and
whether a pending sector holds live data. The count's unit is vendor-specific (512-byte logical sectors on most
4K drives, physical sectors on others), so only "any pending sector" is compared across models, never the count.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bbrel.cm_efficacy import km_cdf

Y = 365.25
AGE_BANDS = (0, 1, 3, 5, 7, 40)


def daily_summary(con, drive_days, drives, after: str | None = None,
                  through: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One pass over the drive-days with a reported pending count (optionally only dates in (after, through]).
    Returns
    cells: model x manufacturer x age band (NULL band where the age is unusable) with days, pos_days, risk_days and
    onsets; per_drive: days and pos_days for each drive (for the clustered interval)."""
    bands = " ".join(f"WHEN age_y < {hi} THEN {lo}" for lo, hi in zip(AGE_BANDS[:-1], AGE_BANDS[1:]))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE lse_days AS
        SELECT d.serial_number, m.model, m.manufacturer, d.pending_sectors > 0 AS pos,
               lag(d.pending_sectors > 0) OVER (PARTITION BY d.serial_number ORDER BY d.date) AS prev_pos,
               CASE WHEN m.age_ok THEN d.power_on_hours / 8766.0 END AS age_y
        FROM '{drive_days}' d JOIN '{drives}' m USING (serial_number)
        WHERE d.pending_sectors IS NOT NULL AND d.date <= m.last_date
          {f"AND d.date > DATE '{after}'" if after else ""} {f"AND d.date <= DATE '{through}'" if through else ""}""")
    cells = con.execute(f"""
        SELECT model, manufacturer, CASE WHEN age_y IS NULL THEN NULL {bands} END AS age_lo,
               count(*) AS days, sum(pos::INT) AS pos_days, sum((NOT pos)::INT) AS risk_days,
               sum((pos AND prev_pos = false)::INT) AS onsets
        FROM lse_days GROUP BY ALL""").df()
    per_drive = con.execute("""
        SELECT serial_number, model, manufacturer, count(*) AS days, sum(pos::INT) AS pos_days
        FROM lse_days GROUP BY ALL""").df()
    return cells, per_drive


def positive_drive_days(con, drive_days, drives) -> pd.DataFrame:
    """Every observed day of the study drives that ever show a pending sector: serial_number, day, p."""
    return con.execute(f"""
        WITH pos AS (SELECT DISTINCT serial_number FROM '{drive_days}' WHERE pending_sectors > 0)
        SELECT d.serial_number, (d.date - DATE '1970-01-01')::INT AS day, d.pending_sectors AS p
        FROM '{drive_days}' d JOIN pos USING (serial_number) JOIN '{drives}' m USING (serial_number)
        WHERE d.pending_sectors IS NOT NULL AND d.date <= m.last_date ORDER BY 1, 2""").df()


def ratio_ci(x, n, z: float = 1.96) -> tuple[float, float, float]:
    """Ratio estimate sum(x) / sum(n) over clusters (drives), with a linearized (cluster-robust) interval."""
    x, n = np.asarray(x, float), np.asarray(n, float)
    p = x.sum() / n.sum()
    k = len(x)
    se = np.sqrt(k / (k - 1) * ((x - p * n) ** 2).sum()) / n.sum()
    return float(p), float(max(p - z * se, 0.0)), float(p + z * se)


def episodes(rows: pd.DataFrame, failed: pd.Series, last_day: int) -> pd.DataFrame:
    """Runs of consecutive observed days with a pending count above zero. rows: serial_number, day, p (observed
    days only, any order); failed: bool by serial_number; last_day: the last day of the data.

    incident: the run started after a day with a zero count (not already pending when first seen).
    outcome: cleared (a zero count follows), failed / removed (the drive left while pending), open (still pending
    on the last day of the data). dur: days from the first to the last pending day, inclusive."""
    r = rows.sort_values(["serial_number", "day"]).copy()
    r["pos"] = r.p > 0
    prev = r.groupby("serial_number").pos.shift(1)
    r["start"] = r.pos & ~prev.eq(True)
    r["eid"] = r.groupby("serial_number").start.cumsum()
    span = r.groupby("serial_number").day.agg(first_day="min", last_seen="max")
    e = (r[r.pos].groupby(["serial_number", "eid"])
         .agg(start=("day", "min"), end=("day", "max"), max_count=("p", "max")).reset_index())
    e = e.join(span, on="serial_number")
    e["failed"] = e.serial_number.map(failed).eq(True)
    e["incident"] = e.start > e.first_day
    at_exit = e.end == e.last_seen
    e["outcome"] = np.where(~at_exit, "cleared",
                            np.where(e.failed, "failed", np.where(e.last_seen >= last_day, "open", "removed")))
    e["dur"] = e.end - e.start + 1
    return e.drop(columns=["eid", "first_day", "last_seen", "failed"])


def status_by_day(inc: pd.DataFrame, last_day: int, horizon: int = 90) -> pd.DataFrame:
    """Where incident episodes stand h days after onset, h = 0..horizon, among those that started at least
    `horizon` days before the end of the data (so none is censored): shares still pending, cleared, failed,
    removed."""
    f = inc[inc.start <= last_day - horizon]
    rows = []
    for h in range(horizon + 1):
        ended = f.dur <= h
        rows.append({"day": h, "episodes": len(f), "pending": float((~ended).mean()),
                     **{o: float((ended & (f.outcome == o)).mean()) for o in ("cleared", "failed", "removed")}})
    return pd.DataFrame(rows)


def restricted_mean_days(dur, ended, limit: float) -> float:
    """Mean of min(time pending, limit) from the product-limit estimate; episodes still open at the end of the
    data are censored. `ended` is true for cleared, failed and removed (the pending sector left the group)."""
    grid = np.arange(0, int(np.ceil(limit)))          # S(t) is constant on [d, d+1) for whole-day durations
    S = 1 - km_cdf(dur, ended, grid)
    w = np.minimum(grid + 1, limit) - grid
    return float((S * w).sum())


def steady_prevalence(onset_rate_per_year: float, mean_days: float) -> float:
    """Alternating renewal: share of time pending when episodes start at onset_rate (per year not pending) and
    last mean_days on average."""
    x = onset_rate_per_year * mean_days / Y
    return x / (1 + x)


def prevalence_with_deadline(onset_rate_per_year: float, dur, ended, deadline_days: float) -> float:
    """Prevalence if every pending sector were repaired within deadline_days of its onset (episodes that end
    sooner on their own still do)."""
    return steady_prevalence(onset_rate_per_year, restricted_mean_days(dur, ended, deadline_days))


def p_rebuild_meets(prevalence, k: int) -> float:
    """Chance that at least one of k surviving drives carries a pending sector when a critical rebuild reads them.
    prevalence: one value for all, or one per drive."""
    p = np.broadcast_to(np.asarray(prevalence, float), (k,)) if np.ndim(prevalence) == 0 else np.asarray(prevalence)
    return float(1 - np.prod(1 - p))


def p_read_meets_mates(n, x, read: int, r: float = 1.0) -> np.ndarray:
    """For failures with n surviving group-mates, x of them pending: the chance a rebuild reading `read` of the
    mates meets a pending sector when each pending mate stays pending with probability r (r < 1: a repair
    deadline). The read is hypergeometric, so pending sectors clustered in a group stay clustered."""
    from scipy import stats
    n, x = np.asarray(n, int), np.asarray(x, int)
    out = np.empty(len(n))
    keys = pd.DataFrame({"n": n, "x": x})
    for (nn, xx), idx in keys.groupby(["n", "x"]).indices.items():
        h = np.arange(0, min(xx, read) + 1)
        pmf = stats.hypergeom(int(nn), int(xx), read).pmf(h)
        out[idx] = 1 - (pmf * (1 - r) ** h).sum()
    return out


def prevalence_needed(survive: float, k: int) -> float:
    """Per-drive prevalence at which a rebuild reading k drives meets no pending sector with probability survive."""
    return 1 - survive ** (1 / k)


def equivalent_ure(prevalence: float, capacity_tb: float) -> float:
    """Unrecoverable-read rate per bit at which a full read of one drive fails with probability `prevalence`."""
    return float(-np.log1p(-prevalence) / (capacity_tb * 1e12 * 8))


def datasheet_p_drive(capacity_tb: float, ure_per_bit: float = 1e-15) -> float:
    """Chance a full read of one drive meets an unrecoverable error at the datasheet rate."""
    return float(-np.expm1(-capacity_tb * 1e12 * 8 * ure_per_bit))


def deadline_for(target_prevalence: float, onset_rate_per_year: float, dur, ended, max_days: int = 365):
    """Longest whole-day repair deadline that keeps prevalence at or below the target; None if even a 1-day
    deadline does not."""
    best = None
    for d in range(1, max_days + 1):
        if prevalence_with_deadline(onset_rate_per_year, dur, ended, d) <= target_prevalence:
            best = d
        else:
            break
    return best


def by_study_year(con, drive_days, drives) -> pd.DataFrame:
    """Prevalence (drive-clustered interval) and onsets per 100 drive-years for each study year (Oct-Sep,
    labelled by the starting year). The interval treats the drive within a year as the sampling unit."""
    per = con.execute(f"""
        WITH x AS (
          SELECT d.serial_number, year(d.date + INTERVAL 92 DAY) - 1 AS study_year, d.pending_sectors > 0 AS pos,
                 lag(d.pending_sectors > 0) OVER (PARTITION BY d.serial_number ORDER BY d.date) AS prev_pos
          FROM '{drive_days}' d JOIN '{drives}' m USING (serial_number)
          WHERE d.pending_sectors IS NOT NULL AND d.date <= m.last_date)
        SELECT study_year, serial_number, count(*) AS days, sum(pos::INT) AS pos_days,
               sum((NOT pos)::INT) AS risk_days, sum((pos AND prev_pos = false)::INT) AS onsets
        FROM x GROUP BY ALL""").df()
    rows = []
    for y, g in per.groupby("study_year"):
        p, lo, hi = ratio_ci(g.pos_days, g.days)
        rows.append({"study_year": int(y), "drives": int(len(g)), "days": int(g.days.sum()), "prevalence": p,
                     "lo": lo, "hi": hi,
                     "onsets_per_100_drive_years": float(100 * g.onsets.sum() / g.risk_days.sum() * Y),
                     "drive_share_ever_pending": float((g.pos_days > 0).mean())})
    return pd.DataFrame(rows)

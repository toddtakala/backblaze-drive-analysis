"""Combined maintenance policy: scheduled (age) replacement and condition monitoring, simulated together.

Each drive slot in service at the freeze date is followed for H years under four policies:

    run to failure   replace a drive only when it fails (unplanned, cost Cf)
    age              also replace wear-out models at their cost-optimal age T* (planned, cost Cp);
                     drives already past T* are replaced in a campaign spread evenly over the first year
    monitoring       also replace a drive when a SMART alarm fires (planned, cost Cp)
    age + monitoring both, with the same T*
    later age + monitoring
                     both, with T* re-optimized for the lower expected cost of a failure under monitoring

Event-driven Monte Carlo, vectorised across slots. For the drive currently in a slot, at age a:

* its failure time comes from its model's life distribution conditional on survival to a (inverse cumulative
  hazard on a fine age grid; Weibull or constant rate from forecast.fit_life_models, extrapolated past observed
  ages); a replacement drive follows the fleet's observed hazard by age-year (a generic new drive);
* with probability `catch` the failure is preceded by an alarm `lead` days earlier (lead drawn from the
  measured warning times); under monitoring the drive is then replaced at the alarm instead of failing;
* healthy drives also alarm, at the measured false-alarm rate, and are replaced too;
* under the age policy the drive is replaced at T*.

The earliest event wins, the slot gets a new drive at age 0, and the loop repeats until the horizon. Because each
slot holds one drive at a time, a drive retired by age can't also alarm or fail: the overlap between the two levers
is counted once. Counts are per policy and year; cost = Cp x planned swaps + Cf x unplanned failures (Cp = 1).

Backblaze counts a proactive pull as a failure, so "removals" (failures + alarm swaps) is the number its AFR would
show; "unplanned failures" is what monitoring actually prevents.
"""
from __future__ import annotations

from dataclasses import dataclass

import duckdb

from . import DUCKDB_MEMORY, DUCKDB_THREADS
import numpy as np
import pandas as pd

from . import forecast as fc

Y = 365.25
GRID_STEP = 1 / 365.25
GRID_MAX = 60.0
POLICIES = ("run to failure", "age", "monitoring", "age + monitoring", "later age + monitoring")
# "later age + monitoring": T* re-optimized for monitoring. With monitoring, a failure that would have happened is a
# planned swap with probability `catch`, so its expected cost falls from Cf to catch*Cp + (1-catch)*Cf.


@dataclass
class MonitoringParams:
    catch: float            # share of failures preceded by an alarm
    lead_days: np.ndarray   # empirical warning times (days) for alarms first seen during the study
    false_alarm_rate: float  # alarms on drives that did not fail, per drive-year at risk
    prevalent_alarms: int
    failures: int
    caught: int


def first_alarms(drive_days, drives, growth: bool = True) -> pd.DataFrame:
    """One row per drive with its first alarm day: pending or offline-uncorrectable sectors > 0, reported-uncorrectable > 0
    and, with `growth`, reallocated sectors grown within 7 days (alarms.py, policy_high_medium_media). Without `growth`
    it is the rule in use, which the designed experiment (docs/alarm-doe.md) found cheaper."""
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS};")
    d = con.execute(f"""
        WITH f AS (SELECT serial_number, model, event, last_date, (first_date - DATE '1970-01-01')::INT AS fd,
                          (last_date - DATE '1970-01-01')::INT AS ld, drive_days FROM '{drives}'),
        x AS (
          SELECT d.serial_number, (d.date - DATE '1970-01-01')::INT AS day,
                 (coalesce(d.pending_sectors, 0) + coalesce(d.offline_uncorrectable, 0) > 0)
                 OR (coalesce(d.reported_uncorrectable, 0) > 0)
                 OR ({str(growth).lower()} AND coalesce(d.reallocated_sectors, 0) > min(coalesce(d.reallocated_sectors, 0)) OVER w) AS alarm
          FROM '{drive_days}' d JOIN f USING (serial_number)
          WHERE d.date <= f.last_date
          WINDOW w AS (PARTITION BY d.serial_number ORDER BY d.date
                       RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW)),
        a AS (SELECT serial_number, min(day) FILTER (WHERE alarm) AS first_alarm FROM x GROUP BY 1)
        SELECT f.* EXCLUDE (last_date), a.first_alarm FROM f LEFT JOIN a USING (serial_number)""").df()
    con.close()
    return d


def monitoring_params(drive_days, drives, follow_up_d: int | None = None, growth: bool = True) -> MonitoringParams:
    """An alarm rule's catch, lead times and false-alarm rate (first_alarms defines the rule).

    Without follow_up_d (the one-year study): catch = failures with an alarm before their failure day; lead =
    failure day minus first alarm, for alarms first seen after the drive entered the data; false-alarm rate = first
    alarms on drives that did not fail, per drive-year of drives not alarming on entry. Drives failing after the
    data end are then counted as false alarms, so the rate is overstated.

    With follow_up_d (a long history): an alarm and a failure are linked only within a fixed follow-up. catch =
    failures whose first alarm came at most follow_up_d days before; a false alarm = a first alarm not followed by
    failure within follow_up_d days, counted only for alarms raised at least follow_up_d days before the end of the
    data (the outcome is known), per drive-year at risk before that date."""
    d = first_alarms(drive_days, drives, growth)
    return params_from_alarms(d.event.astype(bool).to_numpy(), d.fd.to_numpy(), d.ld.to_numpy(),
                              d.drive_days.to_numpy(), d.first_alarm.to_numpy(dtype=float), follow_up_d)


def params_from_alarms(ev: np.ndarray, fd: np.ndarray, ld: np.ndarray, drive_days: np.ndarray,
                       fa_day: np.ndarray, follow_up_d: int | None = None) -> MonitoringParams:
    """Catch, lead times and false-alarm rate of any alarm, from each drive's first alarm day (NaN for none),
    first and last day observed (integer days), days observed and whether it failed on its last day. Definitions
    as in monitoring_params."""
    has = ~np.isnan(fa_day)
    prev = has & (fa_day <= fd)
    inc = has & (fa_day > fd)
    caught = ev & has & (fa_day < ld)
    if follow_up_d is None:
        lead = (ld - fa_day)[caught & inc]
        dy = drive_days[~prev].sum() / Y
        false = int((inc & ~ev).sum())
    else:
        caught &= (ld - fa_day) <= follow_up_d
        lead = (ld - fa_day)[caught & inc]
        end = int(ld.max()) - follow_up_d
        failed_in_fu = ev & (ld - fa_day <= follow_up_d)
        false = int((inc & ~failed_in_fu & (fa_day <= end)).sum())
        ok = ~prev & (fd <= end)
        dy = float((np.minimum(ld[ok], end) - fd[ok] + 1).sum() / Y)
    return MonitoringParams(catch=float(caught.sum() / ev.sum()), lead_days=np.sort(lead.astype(float)),
                            false_alarm_rate=float(false / dy), prevalent_alarms=int(prev.sum()),
                            failures=int(ev.sum()), caught=int(caught.sum()))


# ------------------------------------------------------------------ life distributions as cumulative hazards

_AGES = np.arange(0, GRID_MAX + GRID_STEP, GRID_STEP)


def cumhaz_weibull(beta: float, eta: float) -> np.ndarray:
    return (_AGES / eta) ** beta


def cumhaz_rate(rate: float) -> np.ndarray:
    return rate * _AGES


def cumhaz_piecewise(afr_by_age_year: np.ndarray) -> np.ndarray:
    """Hazard (per year) constant within each age-year; the last value holds beyond the table."""
    h = np.asarray(afr_by_age_year, dtype=float)
    k = np.minimum(np.floor(_AGES).astype(int), len(h) - 1)
    return np.concatenate([[0.0], np.cumsum(h[k][:-1] * GRID_STEP)])


def residual_life(H: np.ndarray, age: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Time to failure for drives at `age` with cumulative-hazard curve H: solve H(age + t) = H(age) - log u."""
    h0 = np.interp(age, _AGES, H)
    t = np.interp(h0 - np.log(u), H, _AGES, right=GRID_MAX * 10) - age
    return np.maximum(t, 0.0)


# ------------------------------------------------------------------ the simulation

def simulate(slots: pd.DataFrame, curves: dict[str, np.ndarray], new_curve: np.ndarray, t_star: dict[str, float],
             mon: MonitoringParams, policy: str, horizon_y: float = 5.0, seed: int = 0,
             replacement_curves: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Simulate one policy. slots: one row per drive in service (model, age_y). curves: model -> cumulative
    hazard. t_star: model -> replacement age (years) for the age policy. Returns one row per event
    (slot, time_y, kind) with kind in {failure, alarm_true, alarm_false, age}.

    replacement_curves (event kind -> cumulative hazard) gives the drive that replaces one removed for that reason
    its own curve, in time since it arrived: a slot that has just had a failure fails again more often
    (scripts/slot_repricing.py). Kinds not listed, and every kind without it, get new_curve; the random draws are
    the same either way."""
    rng = np.random.default_rng(seed)
    use_age, use_mon = "age" in policy, "monitoring" in policy
    n = len(slots)
    models = slots.model.to_numpy()
    codes, uniq = pd.factorize(models)
    Hs = [curves[m] for m in uniq]
    age = slots.age_y.to_numpy(dtype=float).copy()
    now = np.zeros(n)
    is_new = np.zeros(n, dtype=bool)                 # slot now holds a generic replacement drive
    kinds_all = ("failure", "alarm_true", "alarm_false", "age")
    rep = [new_curve] + [(replacement_curves or {}).get(k, new_curve) for k in kinds_all]
    rep_code = np.zeros(n, dtype=int)                # which curve the replacement in the slot follows
    ts = np.array([t_star.get(m, np.inf) for m in uniq])[codes]
    alive = np.ones(n, dtype=bool)
    out_slot, out_t, out_kind = [], [], []
    first = True
    while alive.any():
        idx = np.flatnonzero(alive)
        a = age[idx]
        u = rng.random(len(idx))
        t_fail = np.empty(len(idx))
        new = is_new[idx]
        if new.any():
            rc = rep_code[idx]
            for r in np.unique(rc[new]):
                m = new & (rc == r)
                t_fail[m] = residual_life(rep[r], a[m], u[m])
        old = ~new
        for c in np.unique(codes[idx[old]]):
            m = old & (codes[idx] == c)
            t_fail[m] = residual_life(Hs[c], a[m], u[m])
        cand = {"failure": t_fail}
        if use_mon:
            caught = rng.random(len(idx)) < mon.catch
            # an alarm that catches nothing, or never fires falsely, draws nothing for that branch
            lead = rng.choice(mon.lead_days, len(idx)) / Y if len(mon.lead_days) else np.zeros(len(idx))
            cand["alarm_true"] = np.where(caught, np.maximum(t_fail - lead, 0.0), np.inf)
            cand["alarm_false"] = (rng.exponential(1 / mon.false_alarm_rate, len(idx)) if mon.false_alarm_rate > 0
                                   else np.full(len(idx), np.inf))
        if use_age:
            t_age = np.full(len(idx), np.inf)
            # only original drives of wear-out models are age-replaced (replacements don't reach T* in the horizon)
            o = ~new & np.isfinite(ts[idx])
            due = o & (a >= ts[idx])
            later = o & ~due
            t_age[later] = ts[idx][later] - a[later]
            if first:  # overdue drives: a retirement campaign spread over the first year
                t_age[due] = rng.random(due.sum())
            cand["age"] = t_age
        kinds = list(cand)
        T = np.vstack([cand[k] for k in kinds])
        j = T.argmin(axis=0)
        dt = T[j, np.arange(len(idx))]
        t_abs = now[idx] + dt
        happen = t_abs < horizon_y
        hit = idx[happen]
        out_slot.append(hit)
        out_t.append(t_abs[happen])
        out_kind.append(np.array(kinds)[j[happen]])
        # the slot gets a new drive at age 0
        now[hit] = t_abs[happen]
        age[hit] = 0.0
        is_new[hit] = True
        rep_code[hit] = 1 + np.array([kinds_all.index(k) for k in kinds])[j[happen]]
        alive[:] = False
        alive[hit] = True
        first = False
    return pd.DataFrame({"slot": np.concatenate(out_slot), "time_y": np.concatenate(out_t),
                         "kind": np.concatenate(out_kind)})


def summarize(events: pd.DataFrame, n_slots: int, policy: str, horizon_y: float) -> pd.DataFrame:
    """Counts per year: unplanned failures, planned swaps by reason, removals as Backblaze would count them."""
    e = events.assign(year=np.floor(events.time_y).astype(int))
    tab = e.pivot_table(index="year", columns="kind", values="slot", aggfunc="size", fill_value=0)
    for k in ("failure", "alarm_true", "alarm_false", "age"):
        if k not in tab:
            tab[k] = 0
    tab = tab.reindex(range(int(np.ceil(horizon_y))), fill_value=0)
    tab = tab.rename(columns={"failure": "unplanned_failures", "alarm_true": "alarm_swaps_true",
                              "alarm_false": "alarm_swaps_false", "age": "age_swaps"})
    tab["planned_swaps"] = tab.alarm_swaps_true + tab.alarm_swaps_false + tab.age_swaps
    tab["removals_backblaze"] = tab.unplanned_failures + tab.alarm_swaps_true + tab.alarm_swaps_false
    tab["slots"] = n_slots
    return tab.reset_index().assign(policy=policy)[
        ["policy", "year", "slots", "unplanned_failures", "alarm_swaps_true", "alarm_swaps_false", "age_swaps",
         "planned_swaps", "removals_backblaze"]]


def cost(tab: pd.DataFrame, cost_ratio: float) -> pd.Series:
    """Cp x planned + Cf x unplanned, Cp = 1."""
    return tab.planned_swaps + cost_ratio * tab.unplanned_failures


def build_slots(drives: pd.DataFrame, tc: str) -> pd.DataFrame:
    """Drives in service at the freeze date with their ages. Drives without trustworthy ages get their model's
    median age (their models are constant-rate, so age doesn't change their failure time)."""
    t0 = fc.day(tc)
    hist = fc.as_of(drives, t0)
    s = hist[(hist.last_day == t0) & ~hist.event].copy()
    s["age_y"] = s.exit_age_d / Y
    med = s[s.age_ok].groupby("model").age_y.median()
    s.loc[~s.age_ok, "age_y"] = s.loc[~s.age_ok, "model"].map(med).fillna(5.0)
    # sorted so the random draws pair with the same drives on every run (read order from Parquet is not fixed)
    return s[["serial_number", "model", "age_y"]].sort_values("serial_number").reset_index(drop=True)


def curves_from_life_models(models: dict[str, fc.LifeModel]) -> dict[str, np.ndarray]:
    return {m: cumhaz_weibull(lm.beta, lm.eta) if lm.kind == "weibull" else cumhaz_rate(lm.rate)
            for m, lm in models.items()}


def t_star_table(models: dict[str, fc.LifeModel], cost_ratio: float, catch: float = 0.0,
                 t_max: float = 25.0) -> dict[str, float]:
    """Cost-optimal replacement age per wear-out (Weibull, beta > 1) model. With monitoring (catch > 0) the
    expected cost of a failure is catch*Cp + (1-catch)*Cf, so T* uses that effective ratio."""
    from .warranty import optimal_with_credit
    eff = catch + (1 - catch) * cost_ratio
    out = {}
    for m, lm in models.items():
        if lm.kind == "weibull" and lm.beta > 1:
            t = optimal_with_credit(lm.beta, lm.eta, eff, 0.0, t_max, t_max)["no_credit"]["t_star_y"]
            if np.isfinite(t):
                out[m] = t
    return out

"""How well does condition monitoring work, for which drives, and when is acting on an alarm worth it?

The alarm is the recommended rule-based policy of alarms.py (policy_high_medium_media): pending or offline-
uncorrectable sectors > 0, Seagate's reported-uncorrectable > 0, or reallocated sectors grown within 7 days. RCM
(SAE JA1011, Moubray; Rules of Thumb for Maintenance and Reliability Engineers ch. 3) keeps an on-condition task
only if it is

* applicable: a detectable potential failure exists, with a P-F interval long and consistent enough to act on, at
  an inspection interval that is practical; and
* effective (worth doing): acting on it costs less than the failures it prevents.

This module measures both, from per-drive alarm histories:

* catch_table: share of failures preceded by an alarm, by drive model, manufacturer or age at failure, with the
  share that never showed a media error at all ("silent": not applicable to that failure mode);
* poll_lead_grid: the catch rate when the alarm is only read every k days and an alarm must come at least L days
  before the failure to be acted on (the net P-F interval);
* post_alarm_hazard / post_alarm_risk: the failure rate after a drive's first alarm, by time since the alarm, and
  the probability of failing within a year. Product-limit estimates, censored at the drive's last observed day;
* break-even: replacing a drive on its alarm costs Cp now; leaving it costs Cf with probability P(fail | alarm)
  over the horizon, against a baseline P0 for the drive that replaces it. Replacing pays when
  Cf/Cp > 1 / (P - P0);
* false_alarm_scale: drives whose alarm is not followed by a failure inside the study window are counted as false
  alarms by policy_sim.monitoring_params, yet they keep failing at many times the baseline rate. Holding the late
  post-alarm hazard constant over a simulation horizon H, the share of them that would have failed within the
  remaining horizon, averaged over an alarm time uniform on [0, H], is q = 1 - (1 - exp(-hH)) / (hH); the
  false-alarm rate to simulate is (1 - q) times the measured one.

Days are integers counted from 1970-01-01, as in alarms.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ALARM = "policy_high_medium_media"
LOOKBACK_GUARD = 90   # failures in the first 90 days of the data have too little alarm history to score
ENTRY_GUARD = 7       # a first alarm within 7 days of the study start may have begun before it
AGE_BANDS = (0, 0.25, 1, 3, 5, 7, 10, 40)


def summarize_drives(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    """From alarms.build_policy's pol table: one row per drive, and the alarm days of drives that failed.

    drives: model, manufacturer, first_day, last_day, fail_day (NaN if none), first_alarm, first_high
    (pending/uncorrectable), alarm_at_entry (alarm on the drive's first observed day), media_before_fail
    (any media error, SMART 5/197/198 > 0, before the failure day or ever for drives that did not fail).
    fail_alarms: serial_number, day, fail_day for every alarm day before the failure day of a failed drive.
    """
    drives = con.execute(f"""
        SELECT serial_number, any_value(model) AS model, any_value(manufacturer) AS manufacturer,
               min(day) AS first_day, max(day) AS last_day, any_value(fail_day) AS fail_day,
               min(day) FILTER (WHERE {ALARM}) AS first_alarm,
               min(day) FILTER (WHERE pending_or_offline OR reported_uncorrectable) AS first_high,
               arg_min({ALARM}, day) AS alarm_at_entry,
               bool_or((realloc_level OR pending_or_offline) AND (fail_day IS NULL OR day < fail_day))
                 AS media_before_fail
        FROM pol GROUP BY 1""").df()
    fail_alarms = con.execute(f"""
        SELECT serial_number, day, fail_day FROM pol
        WHERE fail_day IS NOT NULL AND {ALARM} AND day < fail_day""").df()
    days = ["first_day", "last_day", "fail_day", "first_alarm", "first_high"]
    drives[days] = drives[days].astype(float)                      # NaN, not pd.NA, for "never"
    fail_alarms = fail_alarms.astype({"day": int, "fail_day": int})
    drives["alarm_at_entry"] = drives.alarm_at_entry.astype(bool)
    drives["media_before_fail"] = drives.media_before_fail.astype(bool)
    return drives, fail_alarms


def failures(drives: pd.DataFrame, d0: int | None = None) -> pd.DataFrame:
    """Scorable failures (after the look-back guard) with caught / silent / lead columns."""
    d0 = int(drives.first_day.min()) if d0 is None else d0
    f = drives[drives.fail_day.notna() & (drives.fail_day >= d0 + LOOKBACK_GUARD)].copy()
    f["caught"] = f.first_alarm.notna() & (f.first_alarm < f.fail_day)
    f["silent"] = ~f.media_before_fail
    # lead time is known only when the alarm started while the drive was observed
    f["lead_d"] = np.where(f.caught & ~f.alarm_at_entry, f.fail_day - f.first_alarm, np.nan)
    return f


def wilson(k, n, z: float = 1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def catch_table(f: pd.DataFrame, by: str, min_failures: int = 0) -> pd.DataFrame:
    """Catch rate (95 % Wilson interval), silent share and median lead per group of failures."""
    g = f.groupby(by, observed=True)
    t = pd.DataFrame({"failures": g.size(), "caught": g.caught.sum(), "silent": g.silent.sum(),
                      "silent_not_caught": (f.silent & ~f.caught).groupby(f[by], observed=True).sum(),
                      "median_lead_d": g.lead_d.median()})
    if by == "model":
        t["manufacturer"] = g.manufacturer.first()
    t = t[t.failures >= min_failures].copy()
    t["catch"] = t.caught / t.failures
    t["catch_lo"], t["catch_hi"] = wilson(t.caught, t.failures)
    t["silent_share"] = t.silent / t.failures
    # a media error was seen but never reached the alarm rule (the rest of the failures not caught)
    t["warned_not_alarmed_share"] = 1 - t["catch"] - t.silent_not_caught / t.failures
    return t.reset_index()


def poll_lead_grid(fail_alarms: pd.DataFrame, n_failures: int, fail_days: pd.Series,
                   polls=(1, 2, 3, 7, 14, 30), leads=(1, 3, 7, 14, 30)) -> pd.DataFrame:
    """Catch rate when SMART is read every k days (phase averaged over the k possible offsets) and an alarm
    counts only if read at least L days before the failure. n_failures: the scorable failures (the
    denominator); fail_alarms restricted to those failures."""
    groups = [(np.sort(g.day.to_numpy()), int(fail_days[s])) for s, g in fail_alarms.groupby("serial_number")]
    rows = []
    for k in polls:
        for L in leads:
            caught = 0.0
            for days, F in groups:
                ok = days[days <= F - L]
                if len(ok):
                    caught += len(np.unique(ok % k)) / k     # share of poll phases that read an alarm day
            rows.append({"poll_every_d": k, "min_lead_d": L, "catch": caught / n_failures})
    return pd.DataFrame(rows)


def incident_alarms(drives: pd.DataFrame, d0: int | None = None) -> pd.DataFrame:
    """Drives whose first alarm was seen during the study (not on entry): time from first alarm to failure or
    censoring (t, days) and event flag. An alarm first seen on the failure day is the failure, not a warning, and
    is left out."""
    d0 = int(drives.first_day.min()) if d0 is None else d0
    a = drives[drives.first_alarm.notna() & ~drives.alarm_at_entry & (drives.first_alarm > d0 + ENTRY_GUARD)].copy()
    a["t"] = a.fail_day.fillna(a.last_day) - a.first_alarm
    a = a[(a.t > 0) | a.fail_day.isna()].copy()
    a["event"] = a.fail_day.notna()
    a["kind"] = np.where(a.first_high == a.first_alarm, "pending / uncorrectable", "reallocation growth only")
    return a


def km_cdf(t, e, grid, ci: bool = False):
    """Product-limit F(t) = 1 - S(t) at the grid points; with ci, also a 95 % interval (Greenwood variance,
    log(-log S) transform)."""
    t, e = np.asarray(t, float), np.asarray(e, bool)
    grid = np.asarray(grid, float)
    ut = np.unique(t[e])
    if len(ut) == 0:
        z = np.zeros(len(grid))
        return (z, z, z) if ci else z
    at_risk = len(t) - np.searchsorted(np.sort(t), ut, side="left")
    deaths = np.array([((t == u) & e).sum() for u in ut])
    S = np.cumprod(1 - deaths / at_risk)
    gw = np.cumsum(deaths / (at_risk * np.maximum(at_risk - deaths, 1)))
    k = np.searchsorted(ut, grid, side="right") - 1
    Sg = np.where(k >= 0, S[np.maximum(k, 0)], 1.0)
    if not ci:
        return 1 - Sg
    v = np.where(k >= 0, gw[np.maximum(k, 0)], 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(v) / np.abs(np.log(Sg))
        lo_S = Sg ** np.exp(-1.96 * se)
        hi_S = Sg ** np.exp(1.96 * se)
    return 1 - Sg, np.nan_to_num(1 - lo_S), np.nan_to_num(1 - hi_S)


def post_alarm_hazard(inc: pd.DataFrame, bins=(0, 7, 30, 90, 180, 365)) -> pd.DataFrame:
    """Failure rate per drive-year by time since the first alarm, with exact Poisson 95 % intervals."""
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        exp_y = (inc.t.clip(upper=b) - a).clip(lower=0).sum() / 365.25
        ev = int((inc.event & (inc.t > a) & (inc.t <= b)).sum())
        lo = stats.chi2.ppf(0.025, 2 * ev) / 2 if ev else 0.0
        hi = stats.chi2.ppf(0.975, 2 * ev + 2) / 2
        rows.append({"from_d": a, "to_d": b, "failures": ev, "drive_years": exp_y, "hazard": ev / exp_y,
                     "hazard_lo": lo / exp_y, "hazard_hi": hi / exp_y})
    return pd.DataFrame(rows)


def baseline_rate(drives: pd.DataFrame) -> float:
    """Failures per drive-year among drives that never alarmed."""
    n = drives[drives.first_alarm.isna()]
    return float(n.fail_day.notna().sum() / ((n.last_day - n.first_day + 1).sum() / 365.25))


def post_alarm_risk(inc: pd.DataFrame, by: str | None, base_rate: float, horizon_d: int = 365,
                    min_alarms: int = 0) -> pd.DataFrame:
    """P(fail within horizon | first alarm) per group (product-limit, 95 % Greenwood interval), and the
    break-even Cf/Cp = 1 / (P - P0), P0 the never-alarmed risk over the same horizon."""
    groups = [("all alarms", inc)] if by is None else list(inc.groupby(by))
    p0 = 1 - np.exp(-base_rate * horizon_d / 365.25)
    rows = []
    for name, g in groups:
        if len(g) < min_alarms:
            continue
        p, lo, hi = (float(x[0]) for x in km_cdf(g.t, g.event, [horizon_d], ci=True))
        rows.append({"group": name, "alarms": len(g), "failed": int(g.event.sum()), "p_fail": p,
                     "p_lo": float(lo), "p_hi": float(hi), "p0": p0,
                     "breakeven_cf_cp": 1 / (p - p0) if p > p0 else np.inf,
                     "breakeven_lo": 1 / (hi - p0) if hi > p0 else np.inf,
                     "breakeven_hi": 1 / (lo - p0) if lo > p0 else np.inf})
    return pd.DataFrame(rows)


def false_alarm_scale(late_hazard: float, base_rate: float, horizon_y: float) -> dict:
    """Share q of simulated 'false' alarms that would have failed within the remaining horizon, with the excess
    post-alarm hazard held at its late (6-12 month) level; the false-alarm multiplier is 1 - q."""
    h = max(late_hazard - base_rate, 0.0)
    x = h * horizon_y
    q = 1 - (1 - np.exp(-x)) / x if x > 0 else 0.0
    return {"excess_hazard": h, "horizon_y": horizon_y, "q": float(q), "scale": float(1 - q)}


def age_effect(f: pd.DataFrame, min_failures: int = 50) -> dict:
    """Within-model logistic regression of caught on log age at failure: odds ratio per doubling of age."""
    import statsmodels.formula.api as smf
    d = f[f.age_ok & (f.exit_age_d > 0)].copy()
    d = d.groupby("model").filter(lambda g: len(g) >= min_failures)
    d["caught_i"] = d.caught.astype(int)
    d["log2_age"] = np.log2(d.exit_age_d / 365.25)
    m = smf.logit("caught_i ~ log2_age + C(model)", data=d).fit(disp=0)
    lo, hi = m.conf_int().loc["log2_age"]
    return {"or_per_doubling": float(np.exp(m.params["log2_age"])), "or_lo": float(np.exp(lo)),
            "or_hi": float(np.exp(hi)), "p_value": float(m.pvalues["log2_age"]), "failures": int(len(d)),
            "models": int(d.model.nunique())}


def weekday_test(f: pd.DataFrame) -> dict:
    """Are caught and silent failures recorded on the same days of the week? Backblaze counts SMART-driven pulls as
    failures; if caught failures were mostly pulls, their weekday pattern could differ from silent ones (deaths).
    Chi-square test of weekday (day 0 = 1970-01-01, a Thursday) by caught / silent."""
    g = f[f.caught | f.silent]
    g = g.assign(weekday=(g.fail_day.astype(int) + 3) % 7, cls=np.where(g.caught, "caught", "silent"))
    tab = pd.crosstab(g.cls, g.weekday)
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    share = (tab.T / tab.sum(axis=1)).T
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(p),
            "weekend_share": {k: float(share.loc[k, [5, 6]].sum()) for k in share.index}}

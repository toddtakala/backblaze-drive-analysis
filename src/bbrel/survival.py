"""Survival models with changing inputs: a Cox model on drive age with time-varying SMART covariates.

The study's life models (bbrel.weibull) give a hazard by drive model and age, so two drives of one model at one age
get the same risk. Here each drive's hazard is its model's baseline at its age times exp(x(t)·beta), where x(t) is
the drive's SMART state at the time:

    h_i(a) = h0_model(i)(a) * exp(beta · x_i(a))

Fitting uses the counting-process form, one row per stretch of a drive's life with constant covariates:
(start age, stop age, event at stop, covariates), so left truncation (drives that enter the data already old) is
handled by each drive's first start, and right censoring by its last stop. Covariates are read on a weekly grid
and a row only starts when they change. The baseline is stratified by drive model and estimated by Breslow's
method, so it needs no shape assumption.

Prediction is by landmark: for a drive alive at date L, age a, with covariates x(L) held fixed,

    P(fail in (a + skip, a + skip + H]) = 1 - exp(-(H0(a + skip + H) - H0(a + skip)) * exp(beta · x(L)))

`skip` leaves out the first days after the landmark: the days a technician would act on the warning.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prep import MIN_DATA_HDD_BYTES, connect

MEDIA = ["reallocated_sectors", "pending_sectors", "reported_uncorrectable", "offline_uncorrectable"]
COUNTS = MEDIA + ["command_timeout"]
COVARIATES = [f"log_{c}" for c in COUNTS] + ["grew_28d"]
GRID_DAYS = 7
LAG_DAYS = 28


def _snapshots_sql(daily: str, drives: str, dates_sql: str, start: str, end: str) -> str:
    """Covariates for (serial, date) pairs from `dates_sql` (columns serial_number, gdate): the latest reading on or
    before the date, and the latest on or before the date minus LAG_DAYS (for the growth flag)."""
    cols = ", ".join(COUNTS)
    lag = ", ".join(f"l.{c} AS lag_{c}" for c in MEDIA)
    return f"""
      WITH r AS (SELECT serial_number, date, {cols} FROM '{daily}'
                 WHERE capacity_bytes >= {MIN_DATA_HDD_BYTES}
                   AND date BETWEEN DATE '{start}' - INTERVAL {LAG_DAYS + 14} DAY AND DATE '{end}'),
           g AS ({dates_sql}),
           cur AS (SELECT g.serial_number, g.gdate, {", ".join(f"r.{c}" for c in COUNTS)}
                   FROM g ASOF JOIN r ON g.serial_number = r.serial_number AND r.date <= g.gdate)
      SELECT cur.*, {lag}
      FROM cur ASOF LEFT JOIN r AS l
        ON cur.serial_number = l.serial_number AND l.date <= cur.gdate - INTERVAL {LAG_DAYS} DAY"""


def covariates(df: pd.DataFrame) -> pd.DataFrame:
    """log1p of the counts (missing as 0) and whether any media counter grew over the last LAG_DAYS days."""
    out = pd.DataFrame(index=df.index)
    for c in COUNTS:
        out[f"log_{c}"] = np.log1p(df[c].fillna(0).clip(lower=0))
    grew = np.zeros(len(df), bool)
    for c in MEDIA:
        grew |= (df[c].fillna(0) > df[f"lag_{c}"].fillna(df[c]).fillna(0)).to_numpy()
    out["grew_28d"] = grew.astype(float)
    return out


def drives_in_scope(drives: str, start: str, end: str) -> pd.DataFrame:
    """Drives of 4 TB and up with a usable age, observed at some point in [start, end]."""
    con = connect()
    return con.execute(f"""
        SELECT serial_number, model, manufacturer, capacity_tb, first_date, last_date, entry_age_d, event
        FROM '{drives}'
        WHERE capacity_tb >= {MIN_DATA_HDD_BYTES / 1e12} AND age_ok
          AND last_date >= DATE '{start}' AND first_date <= DATE '{end}'""").df()


def counting_process(daily: str, drives: str, start: str, end: str) -> pd.DataFrame:
    """Rows (serial_number, model, start, stop, event, COVARIATES) for the window [start, end], ages in days.

    A drive enters at max(first_date, start) and leaves at the end of min(last_date, end); it fails at the end of
    the window only if its failure (last_date) falls inside it."""
    d = drives_in_scope(drives, start, end)
    con = connect()
    con.register("d", d)
    grid = f"""SELECT serial_number, unnest(generate_series(greatest(first_date, DATE '{start}')::TIMESTAMP,
                                                         least(last_date, DATE '{end}')::TIMESTAMP,
                                                         INTERVAL {GRID_DAYS} DAY))::DATE AS gdate FROM d"""
    snap = con.execute(_snapshots_sql(daily, drives, grid, start, end)).df()
    snap = snap.merge(d, on="serial_number")
    snap = pd.concat([snap[["serial_number", "model", "gdate", "first_date", "last_date", "entry_age_d", "event"]],
                      covariates(snap)], axis=1).sort_values(["serial_number", "gdate"], ignore_index=True)
    age = snap.entry_age_d + (pd.to_datetime(snap.gdate) - pd.to_datetime(snap.first_date)).dt.days
    x = snap[COVARIATES].to_numpy()
    first = (snap.serial_number != snap.serial_number.shift()).to_numpy()
    changed = first | (np.abs(np.diff(x, axis=0, prepend=np.nan)) > 0).any(axis=1)
    rows = snap[changed].copy()
    rows["start"] = age[changed].to_numpy()
    end_ts = pd.Timestamp(end)
    exit_date = np.minimum(pd.to_datetime(rows.last_date), end_ts)
    exit_age = rows.entry_age_d + (exit_date - pd.to_datetime(rows.first_date)).dt.days + 1
    nxt = rows.groupby("serial_number").start.shift(-1)
    last = nxt.isna()
    rows["stop"] = np.where(last, exit_age, nxt)
    rows["event"] = (last & rows.event & (pd.to_datetime(rows.last_date) <= end_ts)).astype(int)
    rows = rows[rows.stop > rows.start]
    return rows[["serial_number", "model", "start", "stop", "event"] + COVARIATES].reset_index(drop=True)


def landmarks(daily: str, drives: str, dates: list[str], end: str) -> pd.DataFrame:
    """Every in-scope drive alive on each landmark date, with its age, covariates and follow-up to `end`:
    columns serial_number, model, landmark, age, fail_date (NaT unless it failed by `end`), exit_date, COVARIATES."""
    d = drives_in_scope(drives, min(dates), end)
    con = connect()
    con.register("d", d)
    con.register("lm", pd.DataFrame({"gdate": pd.to_datetime(dates)}))
    grid = """SELECT d.serial_number, lm.gdate::DATE AS gdate FROM d JOIN lm
              ON lm.gdate::DATE >= d.first_date::DATE AND lm.gdate::DATE < d.last_date::DATE"""
    snap = con.execute(_snapshots_sql(daily, drives, grid, min(dates), end)).df().merge(d, on="serial_number")
    out = snap[["serial_number", "model"]].copy()
    out["landmark"] = pd.to_datetime(snap.gdate)
    out["age"] = snap.entry_age_d + (out.landmark - pd.to_datetime(snap.first_date)).dt.days
    last = pd.to_datetime(snap.last_date)
    out["exit_date"] = np.minimum(last, pd.Timestamp(end))
    out["fail_date"] = last.where(snap.event & (last <= pd.Timestamp(end)))
    return pd.concat([out, covariates(snap)], axis=1).reset_index(drop=True)


@dataclass
class Baseline:
    """Breslow cumulative baseline hazard per stratum: step functions at event ages (days)."""
    times: dict[str, np.ndarray]
    cumhaz: dict[str, np.ndarray]

    def __call__(self, stratum: np.ndarray, age: np.ndarray) -> np.ndarray:
        out = np.full(len(age), np.nan)
        for s in np.unique(stratum):
            m = stratum == s
            if s not in self.times:
                continue
            t, H = self.times[s], self.cumhaz[s]
            i = np.searchsorted(t, age[m], side="right")
            out[m] = np.where(i > 0, H[np.maximum(i - 1, 0)], 0.0)
        return out


def breslow(rows: pd.DataFrame, beta: np.ndarray, strata: str = "model") -> Baseline:
    """Breslow's estimator per stratum on counting-process rows: at each event age t,
    dH0(t) = events at t / sum of exp(x·beta) over rows with start < t <= stop."""
    w = np.exp(rows[COVARIATES].to_numpy() @ beta)
    times, cumhaz = {}, {}
    for s, g in rows.groupby(strata):
        idx = g.index.to_numpy()
        st, sp, wi = g.start.to_numpy(), g.stop.to_numpy(), w[idx]
        ev = np.sort(sp[g.event.to_numpy() == 1])
        if len(ev) == 0:
            continue
        t, d = np.unique(ev, return_counts=True)
        o1, o2 = np.argsort(st), np.argsort(sp)
        c1 = np.concatenate([[0], np.cumsum(wi[o1])])
        c2 = np.concatenate([[0], np.cumsum(wi[o2])])
        entered = c1[np.searchsorted(st[o1], t, side="left")]      # start < t
        left = c2[np.searchsorted(sp[o2], t, side="left")]          # stop < t
        times[s], cumhaz[s] = t, np.cumsum(d / (entered - left))
    return Baseline(times, cumhaz)


def risk(base: Baseline, lm: pd.DataFrame, beta: np.ndarray, H: int, skip: int = 0) -> np.ndarray:
    """P(failure in (age + skip, age + skip + H]) for landmark rows, covariates held at their landmark values."""
    lp = lm[COVARIATES].to_numpy() @ beta
    s, a = lm.model.to_numpy(), lm.age.to_numpy(float)
    dH = base(s, a + skip + H) - base(s, a + skip)
    return 1.0 - np.exp(-dH * np.exp(lp))


def expected(base: Baseline, lm: pd.DataFrame, beta: np.ndarray, H: int, skip: int = 0) -> np.ndarray:
    """Expected failures per landmark row over the part of (skip, skip + H] the drive was actually followed:
    the cumulative hazard up to its exit, so censored drives count for the time they were seen."""
    lp = lm[COVARIATES].to_numpy() @ beta
    s, a = lm.model.to_numpy(), lm.age.to_numpy(float)
    seen = (lm.exit_date - lm.landmark).dt.days.to_numpy() + 1
    stop = np.clip(seen, skip, skip + H)
    return (base(s, a + stop) - base(s, a + skip)) * np.exp(lp)


def outcome(lm: pd.DataFrame, H: int, skip: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(in_set, failed): rows still in service `skip` days after the landmark, and whether they failed within the
    next H days."""
    # a drive seen through the end of day L + k has left (failed or not) at age offset k + 1
    fail_off = (lm.fail_date - lm.landmark).dt.days.to_numpy() + 1
    exit_off = (lm.exit_date - lm.landmark).dt.days.to_numpy() + 1
    failed = np.nan_to_num(fail_off, nan=-1)
    return exit_off > skip, (failed > skip) & (failed <= skip + H)


def fit_weibull_baseline(rows: pd.DataFrame, beta: np.ndarray, min_events: int = 2,
                         shapes: dict[str, float] | None = None,
                         min_shape: float | None = None) -> dict[str, tuple[float, float]]:
    """Weibull baseline per stratum with the Cox coefficients held fixed as offsets: maximize, per drive model,

        sum over failures [log h0(stop) + x·beta] - sum over rows exp(x·beta) * (H0(stop) - H0(start)),
        H0(a) = (a / eta)^b,

    on the counting-process rows (left truncation and changing covariates included). Unlike Breslow's step function
    it extrapolates past the oldest age seen in training. With beta = 0 it is the study's Weibull by model.

    With `shapes` ({model: b}) only the scale is fitted, in closed form: eta^b = sum exp(x·beta) (stop^b - start^b)
    / failures. Use it when the window sees each drive model over too narrow an age range to pin the shape down
    once SMART state is in the model.

    With `min_shape`, a drive model whose fitted shape falls below it is left out, as one with too few failures
    is. A handful of failures early in a long, quiet window drives the fit toward b -> 0 and eta -> 0, which
    is a degenerate solution rather than a life curve (ST16000NM002J in 2020-23: 2 failures by day 99, none to day
    475, gave b = 0.001 and an infinite cumulative hazard).
    Returns {model: (b, eta in days)}."""
    from scipy.optimize import minimize
    w = np.exp(rows[COVARIATES].to_numpy() @ beta)
    out = {}
    for m, g in rows.groupby("model"):
        ev = g.event.to_numpy() == 1
        if ev.sum() < min_events:
            continue
        st, sp, wi = g.start.to_numpy(), g.stop.to_numpy(), w[g.index.to_numpy()]
        if shapes is not None:
            if m in shapes:
                b = shapes[m]
                out[m] = (b, float(((wi * (sp ** b - st ** b)).sum() / ev.sum()) ** (1 / b)))
            continue
        lt = np.log(sp[ev])
        lw = np.log(wi[ev])
        scale = sp.max()

        def nll(theta):
            b, eta = np.exp(theta[0]), np.exp(theta[1]) * scale
            cum = wi * ((sp / eta) ** b - (st / eta) ** b)
            logh = np.log(b) - np.log(eta) + (b - 1) * (lt - np.log(eta)) + lw
            return cum.sum() - logh.sum()

        best = min((minimize(nll, [np.log(b0), np.log(e0)], method="Nelder-Mead",
                             options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000})
                    for b0 in (0.7, 1.0, 1.5) for e0 in (10.0, 100.0)), key=lambda r: r.fun)
        b, eta = float(np.exp(best.x[0])), float(np.exp(best.x[1]) * scale)
        if min_shape is not None and b < min_shape:
            continue
        out[m] = (b, eta)
    return out


def weibull_cumhaz(params: dict, stratum: np.ndarray, age: np.ndarray) -> np.ndarray:
    b = np.array([params.get(s, (np.nan, np.nan))[0] for s in stratum])
    eta = np.array([params.get(s, (np.nan, np.nan))[1] for s in stratum])
    return (np.maximum(age, 0) / eta) ** b


def first_alarms(daily: str, drives: str, params: dict, beta: np.ndarray, start: str, end: str,
                 thresholds: list[float], horizon_d: int = 30, landmark: dict | None = None,
                 remaining=None, memory: dict | None = None) -> pd.DataFrame:
    """For every in-scope drive of a model in `params`, observed in [start, end]: the first day (integer day number)
    on which (a) the study's SMART alarm rule fires (policy_sim.monitoring_params: pending or offline-uncorrectable
    sectors, reported uncorrectable, or reallocations grown within 7 days) and (b) its predicted risk of failing
    within `horizon_d` days, from the Weibull-baseline model with SMART state, reaches each threshold.

    Covariates are computed daily as in `covariates`, except that growth over 28 days compares today's count with
    the lowest in the last 28 days (the same for counters that only rise). Returns serial_number, model, event
    (failed inside the window), fd, ld (first and last day observed in the window), drive_days, rule_first and
    risk_first_<k> for each threshold k.

    With `landmark` ({"gamma": coefficients on landmark.FEATURES, "H0": the baseline cumulative hazard at
    horizon_d days, "weibull": the age-only Weibull per drive model}), also lmk_first_<k>: the first day on which a
    landmark Cox model's risk, 1 - exp(-H0 exp(gamma . z)), with z read on that day, reaches threshold k. Drives
    of models missing from its Weibull are dropped.

    With `remaining` (a remaining_life.RemainingLife, or any model with a curve and its own sql_risk, such as a
    neural_survival.NeuralHazard), also rl_first_<k>: the first day on which its risk of failing within horizon_d
    days, with the SMART state read that day, reaches threshold k.

    With `memory` ({"days": n, "rules": {name: SQL predicate}}), also mem_first_<name>: the first day in the window
    on which the predicate holds. A predicate may use risk and past_risk (the survival model's risk today and its
    highest over the previous n days), and with `landmark`, risk_lmk and past_lmk; a past with no days is 0. The
    risks are computed from n days before the window, so the past is known on its first day. The other columns
    are unchanged."""
    d = drives_in_scope(drives, start, end)
    d = d[d.model.isin(params)]
    if landmark is not None:
        d = d[d.model.isin(landmark["weibull"])]
    p = pd.DataFrame({"model": list(params), "b": [v[0] for v in params.values()],
                      "eta": [v[1] for v in params.values()]})
    con = connect()
    con.register("d", d)
    con.register("p", p)
    cov = [f"ln(1 + greatest(coalesce({c}, 0), 0))" for c in COUNTS]
    grew = " OR ".join(f"coalesce({c}, 0) > min(coalesce({c}, 0)) OVER w28" for c in MEDIA)
    lp = " + ".join(f"{float(b)!r} * {c}" for b, c in zip(beta, cov + [f"({grew})::DOUBLE"]))
    risk_cols = ", ".join(f"min(day) FILTER (WHERE risk >= {t!r}) AS risk_first_{k}" for k, t in enumerate(thresholds))
    lmk_x, lmk_y, lmk_join = "", "", ""
    if landmark is not None:
        g = [float(v) for v in landmark["gamma"]]
        w0 = landmark["weibull"]
        con.register("p0", pd.DataFrame({"model": list(w0), "b0": [v[0] for v in w0.values()],
                                         "eta0": [v[1] for v in w0.values()]}))
        lmk_x = ", " + " + ".join(f"{b!r} * {c}" for b, c in zip(g[:len(cov) + 1], cov + [f"({grew})::DOUBLE"])) \
            + " AS lp_lmk"
        age = "(d.entry_age_d + (x.date - d.first_date::DATE))"
        lmk_y = (f""", 1 - exp(-{float(landmark['H0'])!r} * exp(x.lp_lmk + {g[-2]!r} * ln(greatest({age}, 1) / 365.25)
                   + {g[-1]!r} * ln(pow(({age} + {horizon_d}) / p0.eta0, p0.b0) - pow({age} / p0.eta0, p0.b0))))
                   AS risk_lmk""")
        lmk_join = "JOIN p0 ON d.model = p0.model"
        risk_cols += ", " + ", ".join(f"min(day) FILTER (WHERE risk_lmk >= {t!r}) AS lmk_first_{k}"
                                      for k, t in enumerate(thresholds))
    if remaining is not None:
        from .remaining_life import sql_risk
        con.register("pm", pd.DataFrame({"model": list(remaining.curve.mult),
                                         "m": [float(v) for v in remaining.curve.mult.values()]}))
        lmk_x += ", " + ", ".join(f"{c} AS rl_x{i}" for i, c in enumerate(cov + [f"({grew})::DOUBLE"]))
        age = "(d.entry_age_d + (x.date - d.first_date::DATE))"
        risk_sql = getattr(remaining, "sql_risk", None) or (lambda *a: sql_risk(remaining, *a))
        lmk_y += ", " + risk_sql(age, [f"x.rl_x{i}" for i in range(len(cov) + 1)],
                                 "coalesce(pm.m, 1.0)", horizon_d) + " AS risk_rl"
        lmk_join += " LEFT JOIN pm ON d.model = pm.model"
        risk_cols += ", " + ", ".join(f"min(day) FILTER (WHERE risk_rl >= {t!r}) AS rl_first_{k}"
                                      for k, t in enumerate(thresholds))
    back, from_y, win = 0, "y", ""
    if memory is not None:
        back = int(memory["days"])
        past = f"RANGE BETWEEN {back} PRECEDING AND 1 PRECEDING"
        past_cols = f"coalesce(max(risk) OVER (PARTITION BY serial_number ORDER BY day {past}), 0) AS past_risk"
        if landmark is not None:
            past_cols += f", coalesce(max(risk_lmk) OVER (PARTITION BY serial_number ORDER BY day {past}), 0) AS past_lmk"
        from_y = f"(SELECT y.*, {past_cols} FROM y) z"
        win = "WHERE in_win"
        risk_cols += ", " + ", ".join(f"min(day) FILTER (WHERE {pred}) AS mem_first_{name}"
                                      for name, pred in memory["rules"].items())
    q = f"""
      WITH r AS (SELECT serial_number, date, {", ".join(COUNTS)} FROM '{daily}'
                 WHERE capacity_bytes >= {MIN_DATA_HDD_BYTES}
                   AND date BETWEEN DATE '{start}' - INTERVAL {35 + back} DAY AND DATE '{end}'
                   AND serial_number IN (SELECT serial_number FROM d)),
      x AS (SELECT serial_number, date, {lp} AS lp{lmk_x},
                   (coalesce(pending_sectors, 0) + coalesce(offline_uncorrectable, 0) > 0)
                   OR (coalesce(reported_uncorrectable, 0) > 0)
                   OR (coalesce(reallocated_sectors, 0) > min(coalesce(reallocated_sectors, 0)) OVER w7) AS rule
            FROM r
            WINDOW w28 AS (PARTITION BY serial_number ORDER BY date RANGE BETWEEN INTERVAL 28 DAYS PRECEDING AND CURRENT ROW),
                   w7 AS (PARTITION BY serial_number ORDER BY date RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW)),
      y AS (SELECT x.serial_number, (x.date - DATE '1970-01-01')::INT AS day, x.rule,
                   d.entry_age_d + (x.date - d.first_date::DATE) AS age,
                   1 - exp(-(pow((d.entry_age_d + (x.date - d.first_date::DATE) + {horizon_d}) / p.eta, p.b)
                             - pow((d.entry_age_d + (x.date - d.first_date::DATE)) / p.eta, p.b)) * exp(x.lp)) AS risk
                   {lmk_y}, x.date >= greatest(d.first_date::DATE, DATE '{start}') AS in_win
            FROM x JOIN d USING (serial_number) JOIN p ON d.model = p.model {lmk_join}
            WHERE x.date BETWEEN greatest(d.first_date::DATE, DATE '{start}' - INTERVAL {back} DAY)
                             AND least(d.last_date::DATE, DATE '{end}'))
      SELECT serial_number, min(day) FILTER (WHERE rule) AS rule_first, {risk_cols}
      FROM {from_y} {win} GROUP BY serial_number"""
    a = con.execute(q).df()
    out = d[["serial_number", "model"]].copy()
    first, last = pd.to_datetime(d.first_date), pd.to_datetime(d.last_date)
    epoch = pd.Timestamp("1970-01-01")
    out["fd"] = (np.maximum(first, pd.Timestamp(start)) - epoch).dt.days.to_numpy()
    out["ld"] = (np.minimum(last, pd.Timestamp(end)) - epoch).dt.days.to_numpy()
    out["event"] = (d.event & (last <= pd.Timestamp(end))).to_numpy()
    out["drive_days"] = out.ld - out.fd + 1
    return out.merge(a, on="serial_number", how="left").reset_index(drop=True)


def fit(rows: pd.DataFrame, penalizer: float = 1e-4) -> dict:
    """The survival model on counting-process rows: Cox coefficients (stratified by drive model; drive models with no
    failure dropped), the age-only Weibull per drive model, and the Weibull baselines with the SMART terms (age-only
    shape, scale refitted). Returns beta, summary (lifelines), weibull and weibull_with_smart ({model: (b, eta_d)})."""
    from lifelines import CoxTimeVaryingFitter
    r = rows[rows.groupby("model").event.transform("sum") > 0].reset_index(drop=True)
    cph = CoxTimeVaryingFitter(penalizer=penalizer).fit(
        r[["serial_number", "model", "start", "stop", "event"] + COVARIATES], event_col="event",
        id_col="serial_number", strata=["model"])
    beta = cph.params_.loc[COVARIATES].to_numpy()
    weib = fit_weibull_baseline(r, np.zeros_like(beta))
    return {"beta": beta, "summary": cph.summary, "weibull": weib,
            "weibull_with_smart": fit_weibull_baseline(r, beta, shapes={k: v[0] for k, v in weib.items()})}

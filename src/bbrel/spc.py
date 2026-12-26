"""Statistical process control on daily fleet failures.

A u-chart tracks defects per unit with a varying sample size -- here, failures per
10,000 drive-days with the daily fleet size as the subgroup size. Limits:

    u_bar +/- 3 * sqrt(u_bar / n_i)

Daily failures are overdispersed relative to Poisson (pods fail together), which makes
classic u-chart limits too tight. The Laney u'-chart fixes this: standardize each point,
z_i = (u_i - u_bar) / sigma_i, estimate between-subgroup variation sigma_z = mean|MR(z)| / 1.128,
and widen the limits to u_bar +/- 3 * sigma_i * sigma_z.

Out-of-control signals use Western Electric rule 1 (a point beyond 3 sigma) and rule 4
(8 consecutive points on one side of the centerline). A Poisson regression of daily
failures on time (offset log fleet size) tests for a trend in the failure intensity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

PER = 10_000


def u_chart(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.groupby("date", as_index=False)[["drives", "failures"]].sum().sort_values("date")
    n = d.drives / PER
    u_bar = d.failures.sum() / n.sum()
    d["u"] = d.failures / n
    d["center"] = u_bar
    d["ucl"] = u_bar + 3 * np.sqrt(u_bar / n)
    d["lcl"] = (u_bar - 3 * np.sqrt(u_bar / n)).clip(lower=0)
    sigma_i = np.sqrt(u_bar / n)
    z = (d.u - u_bar) / sigma_i
    sigma_z = float(z.diff().abs().mean() / 1.128)
    d["sigma_z"] = sigma_z
    d["ucl_laney"] = u_bar + 3 * sigma_i * sigma_z
    d["lcl_laney"] = (u_bar - 3 * sigma_i * sigma_z).clip(lower=0)
    d["rule1"] = (d.u > d.ucl) | (d.u < d.lcl)
    d["rule1_laney"] = (d.u > d.ucl_laney) | (d.u < d.lcl_laney)
    side = np.sign(d.u - u_bar)
    run = side.groupby((side != side.shift()).cumsum()).cumcount() + 1
    d["rule4"] = (run >= 8) & (side != 0)
    return d.reset_index(drop=True)


def trend_test(daily: pd.DataFrame) -> dict:
    d = daily.groupby("date", as_index=False)[["drives", "failures"]].sum().sort_values("date")
    # numpy conversion: pd.to_datetime on parquet date32 segfaults under pandas + Python 3.15
    days = np.asarray([np.datetime64(x, "D") for x in d.date])
    t = (days - days.min()).astype(int)
    X = sm.add_constant(t.astype(float))
    # quasi-Poisson: scale the covariance by Pearson chi2/df so overdispersion widens the CI
    m = sm.GLM(d.failures, X, family=sm.families.Poisson(), offset=np.log(d.drives)).fit(scale="X2")
    slope = m.params.iloc[1]
    lo, hi = m.conf_int().iloc[1]
    return {"pct_change_per_30d": float(100 * (np.exp(30 * slope) - 1)),
            "ci_lo": float(100 * (np.exp(30 * lo) - 1)), "ci_hi": float(100 * (np.exp(30 * hi) - 1)),
            "p_value": float(m.pvalues.iloc[1]),
            "dispersion": float(m.scale)}


# ------------------------------------------------------------------ special causes
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _day_numbers(dates) -> np.ndarray:
    """Days since 1970-01-01 as int64. Kept as integers inside pandas: datetime64 columns
    segfault under pandas + Python 3.15 on this machine."""
    return np.asarray([np.datetime64(x, "D") for x in dates]).astype("int64")


def _day_number(s: str) -> int:
    return int(np.datetime64(s, "D").astype("int64"))


def _fleet_daily(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.groupby("date", as_index=False)[["drives", "failures"]].sum().sort_values("date")
    d["day"] = _day_numbers(d.date)
    # 1970-01-01 was a Thursday -> Monday = 0
    d["weekday"] = (d.day + 3) % 7
    return d.reset_index(drop=True)


def weekday_effect(daily: pd.DataFrame) -> dict:
    """Failure rate by day of week. A drive's physical failure doesn't know the weekday, so a
    weekday pattern means the recorded failure date is a maintenance-action date. Quasi-Poisson
    GLM with weekday dummies; joint F-test of 'no weekday effect' using the Pearson dispersion."""
    d = _fleet_daily(daily)
    X = pd.get_dummies(d.weekday, prefix="wd", drop_first=True).astype(float)
    off = np.log(d.drives)
    full = sm.GLM(d.failures, sm.add_constant(X), family=sm.families.Poisson(), offset=off).fit(scale="X2")
    null = sm.GLM(d.failures, np.ones((len(d), 1)), family=sm.families.Poisson(), offset=off).fit()
    from scipy import stats
    f_stat = ((null.deviance - full.deviance) / X.shape[1]) / full.scale
    p = float(stats.f.sf(f_stat, X.shape[1], full.df_resid))
    g = d.groupby("weekday")[["failures", "drives"]].sum()
    overall = d.failures.sum() / d.drives.sum()
    idx = (g.failures / g.drives) / overall
    return {"rate_index": {WEEKDAYS[i]: float(v) for i, v in idx.items()},
            "failures": {WEEKDAYS[i]: int(v) for i, v in g.failures.items()},
            "max_min_ratio": float(idx.max() / idx.min()), "f_stat": float(f_stat), "p_value": p,
            "dispersion": float(full.scale)}


def weekly_u_chart(daily: pd.DataFrame) -> pd.DataFrame:
    """u / Laney u' chart on complete Monday-Sunday weeks, which removes the weekday cycle."""
    d = _fleet_daily(daily)
    d["week"] = d.day - d.weekday
    w = d.groupby("week").agg(drives=("drives", "sum"), failures=("failures", "sum"), days=("day", "size"))
    w = w[w.days == 7].reset_index()
    w["date"] = [np.datetime64(int(x), "D").astype(object) for x in w.week]  # datetime.date objects
    return u_chart(w[["date", "drives", "failures"]])


def window_rate_ratio(daily: pd.DataFrame, start: str, end: str) -> dict:
    """Failure rate inside [start, end] vs the rest of the period: quasi-Poisson GLM on daily
    counts with a window indicator and weekday terms, so neither overdispersion nor the
    weekday cycle is mistaken for a window effect."""
    d = _fleet_daily(daily)
    inside = ((d.day >= _day_number(start)) & (d.day <= _day_number(end))).astype(float)
    X = pd.get_dummies(d.weekday, prefix="wd", drop_first=True).astype(float)
    X.insert(0, "window", inside.to_numpy())
    m = sm.GLM(d.failures, sm.add_constant(X), family=sm.families.Poisson(),
               offset=np.log(d.drives)).fit(scale="X2")
    lo, hi = m.conf_int().loc["window"]
    a = d[inside == 1]
    return {"start": start, "end": end, "days": int(len(a)), "failures": int(a.failures.sum()),
            "afr_pct": float(365 * 100 * a.failures.sum() / a.drives.sum()),
            "rate_ratio": float(np.exp(m.params["window"])), "rr_lo": float(np.exp(lo)),
            "rr_hi": float(np.exp(hi)), "p_value": float(m.pvalues["window"])}


def window_by_model(daily: pd.DataFrame, start: str, end: str, min_failures: int = 20) -> pd.DataFrame:
    """Per-model failure rate inside [start, end] vs the rest of the period (exposure-based),
    with exact conditional (binomial) intervals -- which models drive a special-cause window."""
    from scipy import stats
    day = _day_numbers(daily.date)
    inside = (day >= _day_number(start)) & (day <= _day_number(end))
    g = (daily.assign(inside=inside)
         .groupby(["model", "manufacturer", "inside"])[["drives", "failures"]].sum()
         .unstack("inside").fillna(0))
    rows = []
    for (model, mfr), r in g.iterrows():
        f_in, t_in = r[("failures", True)], r[("drives", True)]
        f_out, t_out = r[("failures", False)], r[("drives", False)]
        if f_in + f_out < min_failures or t_in == 0 or t_out == 0:
            continue
        n, k = int(f_in + f_out), int(f_in)
        ci = stats.binomtest(k, n).proportion_ci(method="exact")
        odds = lambda q: q / (1 - q) if q < 1 else np.inf  # noqa: E731
        scale = t_out / t_in
        rows.append({"model": model, "manufacturer": mfr, "failures_in": k,
                     "expected_in": float(f_out * t_in / t_out),
                     "rate_ratio": float(odds(k / n) * scale) if k < n else np.inf,
                     "rr_lo": float(odds(ci.low) * scale), "rr_hi": float(odds(ci.high) * scale),
                     "p_value": float(stats.binomtest(k, n, t_in / (t_in + t_out)).pvalue)})
    out = pd.DataFrame(rows)
    out["excess"] = out.failures_in - out.expected_in
    return out.sort_values("excess", ascending=False).reset_index(drop=True)

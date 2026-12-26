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


# ------------------------------------------------------------------ by study year (full history)
# Over many years one centre line and one Laney sigma hide everything: the fleet's rate moves from year to
# year, so a whole-history chart flags whole years and misses a month-long cluster. The charts below are
# drawn within each study year (Phase I: the year's own centre and sigma_z, as in the one-year study), and
# each year is also checked against the year before it (Phase II: last year's centre and sigma_z, the
# limits a monitor would have used on the day). Special-cause windows are tested against their own year.

def _year_of(daily: pd.DataFrame) -> np.ndarray:
    from . import timeline
    return timeline.study_year(daily.date).to_numpy()


def year_frames(daily: pd.DataFrame, years) -> dict:
    """{study year: that year's rows of daily}."""
    sy = _year_of(daily)
    return {y: daily[sy == y] for y in years}


def yearly_charts(daily: pd.DataFrame, years, weekly: bool = False) -> pd.DataFrame:
    """Phase I u'-chart within each study year, plus Phase II limits from the previous year's centre and
    sigma_z (NaN where the previous year is not in the data). `high_p2` / `low_p2` are the Phase II signals."""
    years = list(years)
    frames = year_frames(daily, [years[0] - 1] + years)
    parts, prev = [], None
    for y in [years[0] - 1] + years:
        g = frames[y]
        if g.empty:
            prev = None
            continue
        u = weekly_u_chart(g) if weekly else u_chart(g)
        if y >= years[0]:
            u.insert(0, "study_year", y)
            if prev is not None:
                c, sz = prev
                s = np.sqrt(c / (u.drives / PER))
                u["center_p2"], u["sigma_z_p2"] = c, sz
                u["ucl_p2"], u["lcl_p2"] = c + 3 * s * sz, (c - 3 * s * sz).clip(lower=0)
            else:
                u["center_p2"] = u["sigma_z_p2"] = u["ucl_p2"] = u["lcl_p2"] = np.nan
            u["high_p2"], u["low_p2"] = u.u > u.ucl_p2, u.u < u.lcl_p2
            parts.append(u)
        prev = (float(u.center.iloc[0]), float(u.sigma_z.iloc[0]))
    return pd.concat(parts, ignore_index=True)


def detect_clusters(weekly: pd.DataFrame, gap_weeks: int = 1) -> pd.DataFrame:
    """Failure clusters: runs of weeks above their own year's Laney upper limit, bridging gaps of up to
    `gap_weeks` quiet weeks, kept within one study year. Window = first signal Monday to last signal Sunday."""
    hi = weekly[weekly.u > weekly.ucl_laney].copy()
    hi["day"] = _day_numbers(hi.date)
    rows = []
    for y, g in hi.groupby("study_year"):
        run = (g.day.diff() > 7 * (gap_weeks + 1)).cumsum()
        for _, r in g.groupby(run):
            rows.append({"study_year": int(y), "start": str(np.datetime64(int(r.day.min()), "D")),
                         "end": str(np.datetime64(int(r.day.max()) + 6, "D")), "signal_weeks": int(len(r)),
                         "weeks": int((r.day.max() - r.day.min()) // 7 + 1), "peak_u": float(r.u.max())})
    return pd.DataFrame(rows, columns=["study_year", "start", "end", "signal_weeks", "weeks", "peak_u"])


def windows_in_year(daily: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """window_rate_ratio for each window (columns study_year, start, end) against the rest of its own year."""
    frames = year_frames(daily, sorted(set(windows.study_year)))
    rows = [{**r._asdict(), **window_rate_ratio(frames[r.study_year], r.start, r.end)}
            for r in windows.itertuples(index=False)]
    return pd.DataFrame(rows)


def pooled_windows(daily: pd.DataFrame, years, windows: pd.DataFrame) -> dict:
    """One rate ratio for a set of windows across study years: quasi-Poisson on daily counts with a window
    indicator, weekday and study-year terms, so each window is compared with its own year. Also an F-test of
    a window x year interaction (does the effect differ between years)."""
    from scipy import stats
    frames = year_frames(daily, years)
    d = pd.concat([_fleet_daily(frames[y]).assign(year=y) for y in years], ignore_index=True)
    d["window"] = 0.0
    for r in windows.itertuples(index=False):
        d.loc[(d.year == r.study_year) & d.day.between(_day_number(r.start), _day_number(r.end)), "window"] = 1.0
    wd = pd.get_dummies(d.weekday, prefix="wd", drop_first=True).astype(float)
    yr = pd.get_dummies(d.year, prefix="y", drop_first=True).astype(float)
    off = np.log(d.drives)
    X = sm.add_constant(pd.concat([d[["window"]], wd, yr], axis=1))
    common = sm.GLM(d.failures, X, family=sm.families.Poisson(), offset=off).fit(scale="X2")
    lo, hi = common.conf_int().loc["window"]
    out = {"years": len(list(years)), "windows": int(len(windows)), "window_days": int(d.window.sum()),
           "failures_in": int(d.failures[d.window == 1].sum()),
           "rate_ratio": float(np.exp(common.params["window"])), "rr_lo": float(np.exp(lo)),
           "rr_hi": float(np.exp(hi)), "p_value": float(common.pvalues["window"]), "dispersion": float(common.scale)}
    inter = yr.mul(d.window, axis=0).add_prefix("w_")
    inter = inter.loc[:, inter.sum() > 0]
    if inter.shape[1]:
        full = sm.GLM(d.failures, pd.concat([X, inter], axis=1), family=sm.families.Poisson(),
                      offset=off).fit(scale="X2")
        f_stat = ((common.deviance - full.deviance) / inter.shape[1]) / full.scale
        out.update(heterogeneity_f=float(f_stat),
                   heterogeneity_p=float(stats.f.sf(f_stat, inter.shape[1], full.df_resid)))
    return out


def recurring_window(daily: pd.DataFrame, years, start_md: str = "12-19", end_md: str = "01-04") -> tuple[pd.DataFrame, dict]:
    """The same calendar window in every study year (default the year-end holiday, Dec 19 - Jan 4), each
    against the rest of its own year, then pooled across years (pooled_windows)."""
    years = list(years)
    wins = pd.DataFrame({"study_year": years,
                         "start": [f"{y}-{start_md}" for y in years], "end": [f"{y + 1}-{end_md}" for y in years]})
    per = windows_in_year(daily, wins)
    pooled = pooled_windows(daily, years, wins)
    pooled.update(years_below_1=int((per.rate_ratio < 1).sum()), years_significant_low=int((per.rr_hi < 1).sum()))
    return per, pooled


def yearly_tests(daily: pd.DataFrame, years) -> pd.DataFrame:
    """Per study year: trend in the failure intensity and the weekday effect."""
    rows = []
    for y, g in year_frames(daily, years).items():
        t, w = trend_test(g), weekday_effect(g)
        rows.append({"study_year": y, "trend_pct_per_30d": t["pct_change_per_30d"], "trend_lo": t["ci_lo"],
                     "trend_hi": t["ci_hi"], "trend_p": t["p_value"], "daily_dispersion": t["dispersion"],
                     "weekday_max_min": w["max_min_ratio"], "weekday_p": w["p_value"],
                     **{f"wd_{k}": v for k, v in w["rate_index"].items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- prospective (real-time) cluster detection
def prospective_cusum(weekly: pd.DataFrame, rr: float = 1.5, h: float = 4.0, baseline_weeks: int = 52,
                      lag_weeks: int = 4, start: str | None = None) -> pd.DataFrame:
    """A one-sided Poisson CUSUM on weekly fleet failures, run as it would have been, week by week.

    Each week's expected count is its drive-days times the rate of a trailing baseline: the `baseline_weeks`
    weeks ending `lag_weeks` before it, leaving out weeks that were in alarm (so a cluster does not raise its
    own baseline). The statistic is the log-likelihood ratio of a rate rr times the baseline against the
    baseline, divided by the baseline window's overdispersion (Pearson chi^2 / df, floored at 1):
        S_t = max(0, S_{t-1} + (f_t log rr - (rr - 1) mu_t) / phi_t),   alarm when S_t > h, then S resets to 0.
    weekly needs date, drives (drive-days) and failures for complete weeks."""
    w = weekly[["date", "drives", "failures"]].copy().reset_index(drop=True)
    w["day"] = _day_numbers(w.date)
    f, n = w.failures.to_numpy(float), w.drives.to_numpy(float)
    first = baseline_weeks + lag_weeks
    if start is not None:
        first = max(first, int(np.searchsorted(w.day.to_numpy(), _day_number(start))))
    k = len(w)
    mu, phi, S, alarm, in_alarm = (np.full(k, np.nan), np.full(k, np.nan), np.zeros(k), np.zeros(k, bool),
                                   np.zeros(k, bool))
    s = 0.0
    for t in range(first, k):
        lo, hi = t - lag_weeks - baseline_weeks, t - lag_weeks
        keep = ~in_alarm[lo:hi]
        fb, nb = f[lo:hi][keep], n[lo:hi][keep]
        lam = fb.sum() / nb.sum()
        m_b = lam * nb
        ph = max(1.0, float(((fb - m_b) ** 2 / m_b).sum() / max(len(fb) - 1, 1)))
        mu[t], phi[t] = lam * n[t], ph
        s = max(0.0, s + (f[t] * np.log(rr) - (rr - 1) * mu[t]) / ph)
        in_alarm[t] = s > 0 and (S[t - 1] > 0 or s > h)  # weeks of a run that ends in (or follows) an alarm
        if s > h:
            alarm[t] = True
            s = 0.0
        S[t] = s
    w["expected"], w["phi"], w["cusum"], w["alarm"] = mu, phi, S, alarm
    w["ratio"] = w.failures / w.expected
    return w.drop(columns="day")


def score_prospective(cus: pd.DataFrame, clusters: pd.DataFrame, slack_weeks: int = 2) -> tuple[pd.DataFrame, dict]:
    """Alarms against the retrospective clusters. An alarm episode is a run of alarm weeks no more than
    `slack_weeks` apart. A cluster is caught if an alarm falls between its start and `slack_weeks` after its
    end; the delay is from the cluster's first Monday to the Sunday of the first such alarm week. Episodes
    touching no cluster (with the same slack) are false alarms."""
    a = cus[cus.alarm].copy()
    a["day"] = _day_numbers(a.date)
    cl = clusters.copy()
    cl["d0"], cl["d1"] = _day_numbers(cl.start), _day_numbers(cl.end)
    slack = 7 * slack_weeks
    rows = []
    for r in cl.itertuples():
        hit = a[(a.day >= r.d0 - 6) & (a.day <= r.d1 + slack)]
        first = int(hit.day.min()) if len(hit) else None
        rows.append({"start": r.start, "end": r.end, "study_year": r.study_year, "weeks": r.weeks,
                     "caught": first is not None,
                     "delay_days": (first + 6 - r.d0) if first is not None else np.nan,
                     "caught_before_end": first is not None and first + 6 <= r.d1})
    per = pd.DataFrame(rows)
    ep = (a.day.diff() > 7 * (slack_weeks + 1)).cumsum() if len(a) else pd.Series(dtype=int)
    false, episodes = 0, 0
    for _, g in a.groupby(ep):
        episodes += 1
        d0, d1 = g.day.min(), g.day.max()
        if not ((cl.d0 - slack <= d1) & (cl.d1 + slack >= d0)).any():
            false += 1
    scored = cus.expected.notna()
    years = scored.sum() / 52.18
    out = {"clusters": int(len(per)), "caught": int(per.caught.sum()) if len(per) else 0,
           "caught_before_end": int(per.caught_before_end.sum()) if len(per) else 0,
           "median_delay_days": float(per.delay_days.median()) if per.caught.any() else None,
           "alarm_episodes": episodes, "false_alarm_episodes": false,
           "false_alarms_per_year": float(false / years) if years else None, "years_scored": float(years)}
    return per, out


def cusum_grid(weekly: pd.DataFrame, clusters: pd.DataFrame, rrs=(1.3, 1.5, 2.0), hs=(2, 3, 4, 6, 8),
               **kw) -> pd.DataFrame:
    rows = []
    for rr in rrs:
        for h in hs:
            _, s = score_prospective(prospective_cusum(weekly, rr=rr, h=h, **kw), clusters)
            rows.append({"rr": rr, "h": h, **s})
    return pd.DataFrame(rows)

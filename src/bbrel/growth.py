"""Reliability growth: does a drive model fail less, at the same age, as time goes on?

This is growth tracking, not a growth program. Drive Stats records no design change or fix, so a trend can be measured
and not explained.

Three clocks move together for every drive: its age, the calendar and its install date (age = calendar - install). Once
age is held fixed, a year later on the calendar is also a year later in install date, so two questions, "do drives
bought later fail less?" and "do the drives in service fail less than they used to?", have the same answer in this
data: one number per model. It is the drift, the ratio of failure rates one year apart at the same age.

* cells         exposure and failures per model, install month, calendar quarter and half-year age band.
* calendar      the failure rate of the whole fleet moves from quarter to quarter. Each model is compared with the
                other models' observed / expected failures in the same quarter, so a drift is relative to them.
* drift         Poisson regression of a model's failures on its age bands and the install date. The interval uses the
                larger of two standard errors, the overdispersed one and one that leaves out an install month at a
                time, because drives bought together fail together.
* crow_amsaa    the power law process of reliability growth, N(T) = lambda T^beta: beta < 1 is improvement. T is either
                drive-years (the usual clock, which reads aging as decline) or expected failures at the model's own
                age-specific rates (which doesn't).

Install date is the first day seen minus the power-on age. It stands in for the build date, which isn't published.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

Y = 365.25
BAND_Y = 0.5
MIN_FAILURES = 20        # the study's minimum for a life model
MIN_SPREAD_Y = 0.5       # 10th to 90th percentile of the install date: with less, age and calendar can't be told apart


def cells(drives: pd.DataFrame) -> pd.DataFrame:
    """drives: model, first_day, last_day (day numbers), entry_age_d, event. Trusted ages only."""
    first, last = drives.first_day.to_numpy(), drives.last_day.to_numpy()
    install = first - drives.entry_age_d.to_numpy()
    model, names = pd.factorize(drives.model)
    im = install.astype("datetime64[D]").astype("datetime64[M]").astype(int)
    event = drives.event.to_numpy(bool)
    q0 = np.datetime64(int(first.min()), "D").astype("datetime64[M]").astype(int) // 3
    q1 = np.datetime64(int(last.max()), "D").astype("datetime64[M]").astype(int) // 3
    out = []
    start = lambda q: np.datetime64(int(q) * 3, "M").astype("datetime64[D]").astype(int)  # noqa: E731
    for q in range(q0, q1 + 1):
        lo, hi = np.maximum(first, start(q)), np.minimum(last + 1, start(q + 1))
        on = np.flatnonzero(hi > lo)
        a0, a1 = (lo[on] - install[on]) / Y, (hi[on] - install[on]) / Y
        fails = event[on] & (last[on] < start(q + 1))
        b0, b1 = np.floor(a0 / BAND_Y).astype(int), np.floor((a1 - 1e-9) / BAND_Y).astype(int)
        cut = np.minimum(a1, (b0 + 1) * BAND_Y)      # a quarter is shorter than a band, so it meets two at most
        two = b1 > b0
        for band, years, f in ((b0, cut - a0, fails & ~two), (b1[two], (a1 - cut)[two], fails[two])):
            k = on if band is b0 else on[two]
            out.append(pd.DataFrame({"model": model[k], "im": im[k], "q": q, "band": band, "years": years, "failures": f.astype(int)})
                       .groupby(["model", "im", "q", "band"], as_index=False).sum())
    c = pd.concat(out).groupby(["model", "im", "q", "band"], as_index=False).sum()
    c["model"] = names[c.model]
    c["install_y"] = (c.im + 0.5) / 12
    return c


def own_expected(c: pd.DataFrame) -> pd.Series:
    """Expected failures of each cell at its model's own rate for that age band, over the whole history."""
    g = c.groupby(["model", "band"])
    return c.years * g.failures.transform("sum") / g.years.transform("sum")


def calendar(c: pd.DataFrame) -> pd.Series:
    """For each cell, observed / expected failures of the *other* models in the quarter before, during and after."""
    c = c.assign(E=own_expected(c))
    mq = c.groupby(["model", "q"])[["failures", "E"]].sum()
    o, e = mq.failures.unstack(fill_value=0), mq.E.unstack(fill_value=0)
    roll = lambda t: t.T.rolling(3, center=True, min_periods=1).sum().T  # noqa: E731
    ratio = ((roll(o.sum() - o) + 1) / (roll(e.sum() - e) + 1)).stack()   # +1: no jump where the others barely exist
    return pd.Series(ratio.reindex(pd.MultiIndex.from_frame(c[["model", "q"]])).to_numpy(), index=c.index)


def _slope(y, w, x, band) -> tuple[float, float]:
    """Poisson regression of y on one slope and a free level per band, with exposure w. Given the slope the levels have a
    closed form, so this is Newton's method on the slope alone. Returns the slope and its information."""
    k = band.max() + 1
    Yb = np.bincount(band, y, k)
    yx, b, info = float((y * x).sum()), 0.0, 0.0
    for _ in range(50):
        e = w * np.exp(b * x)
        s0, s1, s2 = np.bincount(band, e, k), np.bincount(band, e * x, k), np.bincount(band, e * x * x, k)
        ok = s0 > 0
        m = np.where(ok, s1 / np.where(ok, s0, 1), 0)
        info = float((Yb * np.where(ok, s2 / np.where(ok, s0, 1) - m ** 2, 0)).sum())
        if info < 1e-9:
            return np.nan, 0.0
        step = float(np.clip((yx - (Yb * m).sum()) / info, -1, 1))
        b += step
        if abs(step) < 1e-9:
            break
    return b, info


def drift(c: pd.DataFrame, offset=None) -> dict:
    """One model's cells. Rate ratio per year later at the same age, with a 95% interval. The standard error is the larger
    of the overdispersed one and a jackknife that leaves out one install month at a time."""
    d = c.assign(w=c.years * (1.0 if offset is None else np.asarray(offset)))
    d = d.groupby(["im", "install_y", "band"], as_index=False)[["failures", "w"]].sum()
    d = d[d.groupby("band").failures.transform("sum") > 0]          # a band without failures says nothing about a ratio
    y, w, band = d.failures.to_numpy(float), d.w.to_numpy(), pd.factorize(d.band)[0]
    x = d.install_y.to_numpy() - np.average(d.install_y, weights=d.w) if len(d) else np.zeros(0)
    month, names = pd.factorize(d.im)
    G = len(names)
    out = {"failures": int(c.failures.sum()), "install_months": G}
    nothing = out | {"ratio": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "phi": np.nan}
    if G < 3:
        return nothing
    b, info = _slope(y, w, x, band)
    left_out = np.array([_slope(y[month != g], w[month != g], x[month != g], band[month != g])[0] for g in range(G)])
    if not np.isfinite(b) or not np.isfinite(left_out).all():
        return nothing                                             # one install month carries the whole comparison
    e = w * np.exp(b * x)
    mu = e * (np.bincount(band, y) / np.bincount(band, e))[band]
    O, E = np.bincount(month, y), np.bincount(month, mu)
    phi = max(float(((O - E) ** 2 / E).sum() / max(G - 2, 1)), 1.0)  # install months against their expected failures
    se = max(np.sqrt(phi / info), np.sqrt((G - 1) / G * ((left_out - b) ** 2).sum()))
    t = stats.t.ppf(0.975, G - 1)
    return out | {"ratio": float(np.exp(b)), "lo": float(np.exp(b - t * se)), "hi": float(np.exp(b + t * se)),
                  "p": float(2 * stats.t.sf(abs(b / se), G - 1)), "phi": phi}


def crow_amsaa(failures, clock) -> dict:
    """Grouped data: failures in each period, and the clock's increase over it. Maximum likelihood for beta with a
    likelihood interval, widened for clustered failures (Pearson dispersion). beta < 1: improving; > 1: getting worse."""
    from scipy.optimize import brentq, minimize_scalar
    n, dT = np.asarray(failures, float), np.asarray(clock, float)
    keep = dT > 0
    n, dT = n[keep], dT[keep]
    T = np.cumsum(dT)
    before = np.r_[0, T[:-1]]
    N = n.sum()

    def share(b):
        return (T / T[-1]) ** b - (before / T[-1]) ** b

    def dev(b):      # log likelihood with lambda at its best value for this beta
        return float((n * np.log(np.clip(share(b), 1e-300, None))).sum())
    best = minimize_scalar(lambda lb: -dev(np.exp(lb)), bounds=(-3, 3), method="bounded").x
    b = float(np.exp(best))
    mu = N * share(b)
    # the dispersion from periods merged until at least 5 failures are expected, so that small counts don't distort it
    group = np.minimum(np.floor((np.cumsum(mu) - mu / 2) / 5), max(np.floor(N / 5) - 1, 0))
    g = pd.DataFrame({"g": group, "n": n, "mu": mu}).groupby("g").sum()
    phi = max(float(((g.n - g.mu) ** 2 / g.mu).sum() / max(len(g) - 2, 1)), 1.0)
    drop = stats.chi2.ppf(0.95, 1) / 2 * phi
    f = lambda lb: dev(b) - dev(np.exp(lb)) - drop  # noqa: E731
    lo = np.exp(brentq(f, -4, best)) if f(-4) > 0 else 0.0
    hi = np.exp(brentq(f, best, 4)) if f(4) > 0 else np.inf
    p = float(stats.chi2.sf(max(2 * (dev(b) - dev(1.0)) / phi, 0), 1))
    return {"beta": b, "lo": float(lo), "hi": float(hi), "p": p, "phi": phi}


def benjamini_hochberg(p: pd.Series) -> pd.Series:
    """Adjusted p-values: calling those under 0.05 real is wrong for about 5% of the calls."""
    q = p.dropna().sort_values()
    m = len(q)
    adj = (q * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1)
    return adj.reindex(p.index)


def by_model(drives: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = drives[drives.age_ok]
    c = cells(d)
    c["calendar"] = calendar(c)
    c["expected"] = own_expected(c.assign(years=c.years * c.calendar))      # own age curve, the others' calendar
    install = (d.first_day - d.entry_age_d) / Y
    spread = install.groupby(d.model).quantile(0.9) - install.groupby(d.model).quantile(0.1)
    rows = []
    for m, g in c.groupby("model"):
        if g.failures.sum() < MIN_FAILURES:
            continue
        q = g.groupby("q")[["failures", "years", "expected"]].sum()
        a, b, x = drift(g, g.calendar), drift(g), crow_amsaa(q.failures, q.expected)
        u = crow_amsaa(q.failures, q.years)
        rows.append({"model": m, "drives": int((d.model == m).sum()), "failures": a["failures"], "install_spread_y": float(spread[m]),
                     "install_months": a["install_months"], "drift": a["ratio"], "drift_lo": a["lo"], "drift_hi": a["hi"], "drift_p": a["p"],
                     "drift_phi": a["phi"], "drift_without_calendar": b["ratio"], "beta_age_adjusted": x["beta"], "beta_age_adjusted_lo": x["lo"],
                     "beta_age_adjusted_hi": x["hi"], "beta_drive_years": u["beta"], "beta_drive_years_lo": u["lo"], "beta_drive_years_hi": u["hi"]})
    t = pd.DataFrame(rows)
    t["enough_spread"] = (t.install_spread_y >= MIN_SPREAD_Y) & t.drift.notna()
    t["drift_p_adjusted"] = benjamini_hochberg(t.drift_p.where(t.enough_spread))
    sure = t.enough_spread & (t.drift_p_adjusted < 0.05)
    t["verdict"] = np.select([~t.enough_spread, sure & (t.drift < 1), sure & (t.drift > 1)],
                             ["can't tell: installed too close together", "improving", "getting worse"], "no clear change")
    return t.sort_values("failures", ascending=False).reset_index(drop=True), c


def simulate(rng, models: int = 8, drives: int = 6000, shape=(0.8, 2.6), drift_per_year: float = 1.0, batch_sd: float = 0.35,
             years: float = 6.0, spread: float = 1.5, calendar_sd: float = 0.0) -> pd.DataFrame:
    """A made-up fleet. Each model has its own Weibull aging; the rate changes by drift_per_year for each later install
    year (model 0 only), varies by install month (batch_sd) and, with calendar_sd, moves for all models each half-year."""
    end = int(years * Y)
    steps = np.exp(rng.normal(0, calendar_sd, int(years * 2) + 1))
    rows = []
    for m in range(models):
        beta, eta = rng.uniform(*shape), rng.uniform(12, 25)
        inst = rng.uniform(0, spread, drives) + (0 if m == 0 else rng.uniform(0, 1))
        batch = np.exp(rng.normal(-batch_sd ** 2 / 2, batch_sd, 200))[(inst * 12).astype(int)]
        k = batch * (drift_per_year ** (inst - spread / 2) if m == 0 else 1.0)
        need = -np.log(rng.uniform(size=drives)) / k       # cumulative hazard at which the drive fails
        t, got = inst.copy(), np.zeros(drives)
        fail = np.full(drives, np.inf)
        for h, s in enumerate(steps):                      # walk through the half-years
            hi = min((h + 1) / 2, years)
            a, b = np.maximum(t - inst, 0), np.maximum(hi - inst, 0)
            H = s * ((b / eta) ** beta - (a / eta) ** beta)
            hit = np.isinf(fail) & (got + H >= need)
            fail[hit] = inst[hit] + eta * ((need[hit] - got[hit]) / s + (a[hit] / eta) ** beta) ** (1 / beta)
            got, t = got + H, np.maximum(t, hi)
        first, dead = (inst * Y).astype(int), np.where(np.isinf(fail), end + 1, fail * Y)
        event = dead <= end
        rows.append(pd.DataFrame({"model": f"M{m}", "first_day": first, "last_day": np.minimum(dead, end).astype(int),
                                  "entry_age_d": 0.0, "event": event, "age_ok": True}))
    return pd.concat(rows, ignore_index=True)

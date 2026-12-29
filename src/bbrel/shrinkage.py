"""Shrunk per-model failure rates, and a monthly early-warning screen for drive models.

1. Age-standardized, empirically shrunk model rates
---------------------------------------------------
A model's raw AFR mixes how good the model is with how old its drives are, and for a small model
it rests on a handful of failures (ST12000NM000J's 0.19 % is 2 failures). Two corrections:

* **Age standardization (indirect).** Each model's expected failures E_i is its exposure in each
  half-year age band times the fleet's failure rate in that band, the fleet *excluding the model
  itself* (otherwise a big model sets its own reference and masks itself: WUH722222ALE6L4 is most
  of the 1.5-2.5 y exposure). O_i / E_i is the model's standardized failure ratio: 1 = fails like
  fleet drives of the same ages.
* **Empirical Bayes shrinkage** (gamma-Poisson; Modarres et al., Reliability and Risk Analysis,
  sec. 5.6; DuMouchel 1999 for the empirical prior). O_i ~ Poisson(theta_i E_i) with
  theta_i ~ Gamma(a, b); a and b are fitted to all models by maximizing the negative-binomial
  marginal likelihood. The posterior is Gamma(O_i + a, E_i + b): a model with few expected failures
  is pulled toward the fleet, one with hundreds is left alone. Its posterior 5th percentile (EB05)
  is the screening statistic used for drug-safety signals.

Drives whose power-on-hour counter reset have no usable age; their models get the crude (all-ages)
shrunk AFR only.

2. Monthly early-warning screen (disproportionality)
----------------------------------------------------
Each month, for each model: are its failures out of proportion to what drives of the same ages
elsewhere in the fleet did *in the same window*? Expected counts take the age profile of failure
from the months before (what was known at the time, leave-one-model-out) and the level from the
other models' failures in the window itself, so fleet-wide recording effects (the holiday
shutdown, the April removal sweep) cancel and only model-specific excess remains. Ratios are shrunk
across models within each window, and a model is flagged when EB05 > 1. Raw exact-Poisson flags
(p < 0.05, at least 3 failures, the PRR-style rule) and Noren's closed-form IC025 are computed
alongside to show what shrinkage changes. A flag is *confirmed* when the model's own failures in
the following three months exceed expectation (exact 95 % lower bound of O/E above 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

EDGES_Y = np.r_[np.arange(0.0, 8.5, 0.5), 40.0]   # half-year bands; > 8 y pooled (sparse)
DAYS_PER_YEAR = 365.25


# ---------------------------------------------------------------- exposure by model x month x age band
def _days(x) -> np.ndarray:
    return np.array([np.datetime64(v, "D") for v in x])


def monthly_cells(drives: pd.DataFrame, edges: np.ndarray = EDGES_Y) -> pd.DataFrame:
    """Drive-years and failures by model, calendar month and age band (age at the middle of the
    drive's days in that month). Age advances with calendar time from entry_age_d; a drive's
    calendar span is scaled to its recorded drive-days so gaps in the daily records carry no
    exposure. Only drives with a usable age (age_ok)."""
    d = drives[drives.age_ok]
    fd, ld = _days(d.first_date), _days(d.last_date)
    span = (ld - fd).astype(int) + 1
    scale = d.drive_days.to_numpy() / span
    entry = d.entry_age_d.to_numpy()
    m0 = fd.min().astype("datetime64[M]")
    m1 = ld.max().astype("datetime64[M]")
    months = np.arange(m0, m1 + np.timedelta64(1, "M"))
    fail_month = ld.astype("datetime64[M]")
    fail_band = np.searchsorted(edges, (entry + span - 1) / DAYS_PER_YEAR, side="right") - 1
    rows = []
    for m in months:
        start = m.astype("datetime64[D]")
        end = (m + np.timedelta64(1, "M")).astype("datetime64[D]")                  # exclusive
        lo = np.maximum(fd, start)
        hi = np.minimum(ld + np.timedelta64(1, "D"), end)
        o = (hi - lo).astype(int)
        on = o > 0
        if not on.any():
            continue
        mid_age = entry[on] + ((lo[on] - fd[on]).astype(int) + o[on] / 2)
        band = np.searchsorted(edges, mid_age / DAYS_PER_YEAR, side="right") - 1
        part = pd.DataFrame({"model": d.model.to_numpy()[on], "band": band,
                             "drive_years": o[on] * scale[on] / DAYS_PER_YEAR})
        g = part.groupby(["model", "band"], observed=True).drive_years.sum().reset_index()
        failed = d.event.to_numpy() & (fail_month == m)
        f = (pd.DataFrame({"model": d.model.to_numpy()[failed], "band": fail_band[failed]})
               .groupby(["model", "band"]).size().rename("failures").reset_index())
        g = g.merge(f, on=["model", "band"], how="outer").fillna({"drive_years": 0.0, "failures": 0})
        g["month"] = str(m)
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out["failures"] = out.failures.astype(int)
    return out[["model", "month", "band", "drive_years", "failures"]]


# ---------------------------------------------------------------- expected counts
def _loo_band_rates(hist: pd.DataFrame) -> pd.DataFrame:
    """Per model and band: the failure rate of every *other* model in that band."""
    mb = hist.groupby(["model", "band"])[["drive_years", "failures"]].sum().reset_index()
    tot = mb.groupby("band")[["drive_years", "failures"]].sum()
    mb = mb.join(tot.add_suffix("_all"), on="band")
    oth_y = mb.drive_years_all - mb.drive_years
    oth_f = mb.failures_all - mb.failures
    mb["rate"] = np.where(oth_y > 0, oth_f / oth_y.where(oth_y > 0, 1), np.nan)
    return mb[["model", "band", "rate"]], tot


def standardized(window: pd.DataFrame, hist: pd.DataFrame | None = None, calibrate: bool = False) -> pd.DataFrame:
    """Observed and age-expected failures per model in `window`, with age-band reference rates from
    `hist` (default: the window itself), each model excluded from its own reference. A model's
    exposure in a band no other model reaches in `hist` falls back to the pooled rate of the
    oldest populated band. With calibrate=True the expected counts are rescaled so the *other*
    models' expected total in the window equals their observed total (concurrent comparator)."""
    hist = window if hist is None else hist
    rates, tot = _loo_band_rates(hist)
    # bands of window exposure the model itself never had in hist: use the all-model rate
    all_rate = (tot.failures / tot.drive_years).rename("rate_all")
    w = window.groupby(["model", "band"])[["drive_years", "failures"]].sum().reset_index()
    w = w.merge(rates, on=["model", "band"], how="left").join(all_rate, on="band")
    w["rate"] = w.rate.fillna(w.rate_all)
    top = tot.index[tot.drive_years > 0].max()
    w["rate"] = w.rate.fillna(float(all_rate.loc[top]))
    w["expected"] = w.drive_years * w.rate
    out = w.groupby("model").agg(observed=("failures", "sum"), expected=("expected", "sum"),
                                 drive_years=("drive_years", "sum")).reset_index()
    if calibrate:
        # c_i = sum_{j != i} O_j / sum_{j != i} E_j: how the other models ran in this window relative
        # to their own age-expected counts. The model under test never sets its own level.
        F, Etot = out.observed.sum(), out.expected.sum()
        c = (F - out.observed) / (Etot - out.expected)
        out["expected"] = out.expected * c
    return out


# ---------------------------------------------------------------- gamma-Poisson empirical Bayes
def fit_gamma_prior(O, E) -> tuple[float, float]:
    """MLE of Gamma(a, b) (rate b) for theta in O ~ Poisson(theta E), from the negative-binomial
    marginal. Returns (a, b); prior mean a / b, prior worth b units of expected failures."""
    O, E = np.asarray(O, float), np.asarray(E, float)
    keep = E > 0
    O, E = O[keep], E[keep]

    def nll(p):
        a, b = np.exp(p)
        return -np.sum(special.gammaln(O + a) - special.gammaln(a) + a * np.log(b) - (O + a) * np.log(b + E))

    m0 = O.sum() / E.sum()
    res = optimize.minimize(nll, [0.0, np.log(1 / max(m0, 1e-9))], method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
    a, b = np.exp(res.x)
    return float(a), float(b)


def posterior(O, E, a: float, b: float, q=(0.025, 0.05, 0.975)) -> pd.DataFrame:
    O, E = np.asarray(O, float), np.asarray(E, float)
    shape, rate = O + a, E + b
    out = {"eb_mean": shape / rate}
    for p in q:
        out[f"eb_q{int(round(p * 1000)):03d}"] = stats.gamma.ppf(p, shape, scale=1 / rate)
    out["p_above_1"] = stats.gamma.sf(1.0, shape, scale=1 / rate)
    return pd.DataFrame(out)


def ic025(O, E) -> np.ndarray:
    """Noren, Hopstadius & Bate (2013) closed-form shrunk information component, lower 95 % bound."""
    O, E = np.asarray(O, float), np.asarray(E, float)
    ic = np.log2((O + 0.5) / (E + 0.5))
    return ic - 3.3 * (O + 0.5) ** -0.5 - 2 * (O + 0.5) ** -1.5


def exact_ratio_ci(O, E, conf: float = 0.95):
    O, E = np.asarray(O, float), np.asarray(E, float)
    a = 1 - conf
    lo = np.where(O > 0, stats.chi2.ppf(a / 2, 2 * O) / 2, 0.0) / E
    hi = stats.chi2.ppf(1 - a / 2, 2 * O + 2) / 2 / E
    return lo, hi


# ---------------------------------------------------------------- 1. model table
def crude_shrunk(by_model: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Shrink raw AFR (all drives, all ages) toward the across-model distribution."""
    y = by_model.failures.to_numpy(float)
    T = by_model.drive_days.to_numpy(float) / 365.0
    a, b = fit_gamma_prior(y, T)
    p = posterior(y, T, a, b)
    out = by_model[["model"]].copy()
    out["crude_eb_afr_pct"] = 100 * p.eb_mean.to_numpy()
    out["crude_eb_lo"], out["crude_eb_hi"] = 100 * p.eb_q025.to_numpy(), 100 * p.eb_q975.to_numpy()
    return out, {"a": a, "b_drive_years": b, "prior_mean_afr_pct": 100 * a / b}


def model_table(drives: pd.DataFrame, cells: pd.DataFrame, fleet_afr_pct: float) -> tuple[pd.DataFrame, dict]:
    """Raw AFR, crude shrunk AFR and the age-standardized shrunk ratio for every model."""
    from bbrel.afr import afr_table

    raw = afr_table(drives, ["model", "manufacturer", "capacity_tb"])
    crude, crude_prior = crude_shrunk(raw)
    st = standardized(cells)
    a, b = fit_gamma_prior(st.observed, st.expected)
    st = pd.concat([st.reset_index(drop=True), posterior(st.observed, st.expected, a, b)], axis=1)
    st["smr"] = st.observed / st.expected
    st["smr_lo"], st["smr_hi"] = exact_ratio_ci(st.observed, st.expected)
    t = raw.merge(crude, on="model").merge(st.rename(columns={"observed": "age_ok_failures",
                                                               "drive_years": "age_ok_drive_years"}),
                                           on="model", how="left")
    # age-standardized AFR: the model's ratio applied to the fleet's AFR
    t["std_afr_pct"] = t.eb_mean * fleet_afr_pct
    t["verdict"] = np.select([t.eb_q025 > 1, t.eb_q975 < 1, t.eb_mean.notna()],
                             ["worse than fleet", "better than fleet", "not distinguishable"], "no usable age")
    return t, {"a": a, "b_expected_failures": b, "prior_mean_ratio": a / b,
               "prior_sd_ratio": float(np.sqrt(a) / b), "crude": crude_prior}


def half_split_check(cells: pd.DataFrame, split_month: str, small_failures: int = 20,
                     first_month: str | None = None, last_month: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Does shrinkage predict better? Estimate each model's ratio on months <= split_month (from
    first_month), then predict its failures in the later months (to last_month; expected counts from the
    first part's age profile, level calibrated to the later part). Mean absolute error for raw ratios,
    shrunk ratios and 'every model is average' (theta = 1)."""
    h1, h2 = cells[cells.month <= split_month], cells[cells.month > split_month]
    if first_month:
        h1 = h1[h1.month >= first_month]
    if last_month:
        h2 = h2[h2.month <= last_month]
    s1 = standardized(h1)
    s1 = s1[s1.expected > 0]
    a, b = fit_gamma_prior(s1.observed, s1.expected)
    s1["theta_raw"] = s1.observed / s1.expected
    s1["theta_eb"] = (s1.observed + a) / (s1.expected + b)
    s2 = standardized(h2, hist=h1, calibrate=True).rename(columns={"observed": "o2", "expected": "e2"})
    j = s1.merge(s2[["model", "o2", "e2"]], on="model")
    j = j[j.e2 > 0]
    res = {}
    for name, th in [("raw", j.theta_raw), ("shrunk", j.theta_eb), ("fleet_average", 1.0)]:
        err = (j.o2 - th * j.e2).abs()
        small = j.observed < small_failures
        res[name] = {"mae_all": float(err.mean()), "mae_small": float(err[small].mean())}
    res["n_models"], res["n_small"] = int(len(j)), int((j.observed < small_failures).sum())
    res["small_failures_threshold"] = small_failures
    return j, res


def year_ahead_check(cells: pd.DataFrame, years, lookback_years: int | None = None,
                     small_failures: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """half_split_check once per study year Y (Oct-Sep): shrink on the months before Y (the last
    `lookback_years` of them, or all), predict Y. Returns one row per year and the stacked model rows."""
    rows, models = [], []
    for y in years:
        split, end = f"{y}-09", f"{y + 1}-09"
        first = f"{y - lookback_years}-10" if lookback_years else None
        j, res = half_split_check(cells, split, small_failures, first_month=first, last_month=end)
        rows.append({"study_year": y, "n_models": res["n_models"], "n_small": res["n_small"],
                     **{f"mae_{k}_{s}": res[k][f"mae_{s}"] for k in ("raw", "shrunk", "fleet_average")
                        for s in ("all", "small")}})
        models.append(j.assign(study_year=y))
    return pd.DataFrame(rows), pd.concat(models, ignore_index=True)


# ---------------------------------------------------------------- 2. monthly screen
def screen(cells: pd.DataFrame, window: int = 3, burn_in: int = 3, min_expected: float = 0.5,
           calibrate: bool = True) -> pd.DataFrame:
    """For each month after the burn-in, each model's observed vs expected failures over the last
    `window` months, with the reference age profile from months strictly before the window's last
    month and the level from the other models in the window. Models with < min_expected expected
    failures in the window are not screened (too little exposure to say anything). calibrate=False
    keeps the level of the reference months instead (a rate screen, not a proportion screen)."""
    months = sorted(cells.month.unique())
    out = []
    for k in range(burn_in, len(months)):
        m = months[k]
        win = cells[cells.month.isin(months[max(0, k - window + 1): k + 1])]
        hist = cells[cells.month < m]
        s = standardized(win, hist=hist, calibrate=calibrate)
        s = s[s.expected >= min_expected].reset_index(drop=True)
        a, b = fit_gamma_prior(s.observed, s.expected)
        s = pd.concat([s, posterior(s.observed, s.expected, a, b)], axis=1)
        s["ratio"] = s.observed / s.expected
        s["ratio_lo"], s["ratio_hi"] = exact_ratio_ci(s.observed, s.expected)
        s["p_raw"] = stats.poisson.sf(s.observed - 1, s.expected)          # P(X >= O)
        s["ic025"] = ic025(s.observed, s.expected)
        s["flag_eb"] = s.eb_q050 > 1
        s["flag_raw"] = (s.p_raw < 0.05) & (s.observed >= 3)
        s["flag_ic"] = s.ic025 > 0
        s["month"], s["window_months"], s["prior_a"], s["prior_b"] = m, window, a, b
        out.append(s)
    return pd.concat(out, ignore_index=True)


def confirm(scr: pd.DataFrame, window: int = 3, outcome: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach the next `window` months' outcome to each screened model-month: the screen row
    `window` months later covers exactly those months. confirmed = its exact 95 % lower bound of
    O/E is above 1. `outcome` (default: scr itself) supplies those later rows, so screens built
    differently can be scored against the same outcome."""
    outcome = scr if outcome is None else outcome
    months = sorted(scr.month.unique())
    nxt = {months[i]: months[i + window] for i in range(len(months) - window)}
    later = outcome[["model", "month", "observed", "expected", "ratio_lo"]].rename(
        columns={"month": "later_month", "observed": "o_next", "expected": "e_next", "ratio_lo": "next_lo"})
    s = scr[scr.month.isin(nxt)].copy()
    s["later_month"] = s.month.map(nxt)
    s = s.merge(later, on=["model", "later_month"], how="left")
    s["confirmed"] = s.next_lo > 1
    return s


def score_flags(conf: pd.DataFrame) -> pd.DataFrame:
    """Flags, confirmation rate and how much of the confirmed excess each rule caught in advance."""
    c = conf[conf.o_next.notna()]
    rows = []
    for rule in ("flag_raw", "flag_ic", "flag_eb"):
        f = c[rule]
        rows.append({"rule": rule, "flags": int(f.sum()), "confirmed": int((f & c.confirmed).sum()),
                     "precision": float((f & c.confirmed).sum() / max(f.sum(), 1)),
                     "recall": float((f & c.confirmed).sum() / max(c.confirmed.sum(), 1)),
                     "models_flagged": int(c.loc[f, "model"].nunique()),
                     "unconfirmed_flags": int((f & ~c.confirmed).sum())})
    return pd.DataFrame(rows)

"""Prediction of the number of future field failures (Meeker, Escobar & Pascual, *Statistical Methods
for Reliability Data*, 2nd ed., ch. 15: staggered entry, multiple groups).

At a data-freeze date tc each surviving drive i has age a_i. Given a life distribution F, its chance of
failing during the next stretch of service [a_i, a_i + Δ_i] is the conditional probability

    ρ_i = 1 - R(a_i + Δ_i) / R(a_i)

and the number of failures K is a sum of independent Bernoulli(ρ_i): Poisson-binomial, which for
ρ_i this small is Poisson(Σρ_i) to within rounding. Parameter uncertainty is carried by drawing the
life-distribution parameters from their sampling distribution and mixing the predictive
distributions (a calibrated plug-in interval in Meeker's terms):

* Weibull models: (log β, log η) ~ normal with the MLE's observed-information covariance.
* Constant-rate (exponential) models: λ ~ Gamma(failures + ½, drive-years), the Jeffreys posterior.

Life model per drive model: Weibull when the LTRC fit is identified and the LR test rejects β = 1,
otherwise exponential (Weibull extrapolation from a flat likelihood is not a forecast). Drive models
whose power-on-hour counters are unreliable (age_ok False) can only use the exponential model.

Two versions of "who is in service" (Δ_i):

* ex-ante: the fleet frozen at tc, every survivor in service for the whole horizon (what a planner has);
* exposure-conditional: each drive's actual days in service after tc, including drives added later.
  Not a true forecast; it isolates life-model error from fleet-change error.
"""
from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from .weibull import fit_weibull_ltrc, regime, retruncate

Y = 365.25
MIN_WEIBULL_FAILURES = 20


def day(s: str) -> int:
    return int(np.datetime64(s, "D").astype(np.int64))


def load_drives(path) -> pd.DataFrame:
    """drives.parquet with dates as integer day numbers (pandas datetime handling segfaults on py3.15)."""
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT serial_number, model, manufacturer, capacity_tb, datacenter,
               (first_date - DATE '1970-01-01')::INT AS first_day,
               (last_date  - DATE '1970-01-01')::INT AS last_day,
               event, age_ok, entry_age_d, exit_age_d
        FROM '{path}'""").df()
    df["event"] = df.event.astype(bool)
    df["age_ok"] = df.age_ok.astype(bool)
    return df


def as_of(drives: pd.DataFrame, tc: int) -> pd.DataFrame:
    """The study as it looked at the end of day tc: censor exposure and failures after tc."""
    d = drives[drives.first_day <= tc].copy()
    after = d.last_day > tc
    d.loc[after, "exit_age_d"] = d.entry_age_d[after] + (tc - d.first_day[after] + 1)
    d.loc[after, "event"] = False
    d["last_day"] = np.minimum(d.last_day, tc)
    return d


@dataclass
class LifeModel:
    model: str
    kind: str            # "weibull" | "exponential"
    failures: int
    drive_years: float
    beta: float = np.nan
    eta: float = np.nan
    cov_log: np.ndarray | None = None
    rate: float = np.nan  # per drive-year (exponential)
    regime: str = ""

    def draws(self, n: int, rng) -> np.ndarray:
        """Parameter draws: (n, 2) of (β, η) for Weibull, (n, 1) of λ for exponential."""
        if self.kind == "weibull":
            z = rng.multivariate_normal([np.log(self.beta), np.log(self.eta)], self.cov_log, size=n)
            return np.exp(z)
        return rng.gamma(self.failures + 0.5, 1.0 / self.drive_years, size=(n, 1))


def fit_life_models(hist: pd.DataFrame, alpha: float = 0.05) -> dict[str, LifeModel]:
    """One life model per drive model from the history up to the freeze date."""
    out = {}
    for model, g in hist.groupby("model"):
        f = int(g.event.sum())
        dy = float((g.exit_age_d - g.entry_age_d).sum() / Y)
        lm = LifeModel(model, "exponential", f, dy, rate=(f + 0.5) / dy)
        ok = g[g.age_ok]
        # same rule as the main pipeline: prep already sets age_ok False for every drive of a model
        # with >1 % counter resets, so those models fall through to the exponential model here
        if ok.event.sum() >= MIN_WEIBULL_FAILURES:
            e, x, dd, *_ = retruncate(ok.entry_age_d / Y, ok.exit_age_d / Y, ok.event)
            fit = fit_weibull_ltrc(e, x, dd)
            lm.regime = regime(fit, alpha)
            if fit.identified and fit.lr_p_exponential < alpha and np.all(np.isfinite(fit.cov_log)):
                lm.kind, lm.beta, lm.eta, lm.cov_log = "weibull", fit.beta, fit.eta, fit.cov_log
        out[model] = lm
    return out


def _expected_counts(lm: LifeModel, a0, a1, params) -> np.ndarray:
    """Σ_i ρ_i for each parameter draw; a0/a1 = ages (years) at start/end of each drive's service."""
    if lm.kind == "exponential":
        return params[:, 0] * float(np.sum(a1 - a0))  # Σ(1-exp(-λΔ)) ≈ λΣΔ for λΔ ≪ 1
    beta, eta = params[:, :1], params[:, 1:]
    h0 = (a0[None, :] / eta) ** beta
    h1 = (a1[None, :] / eta) ** beta
    return (-np.expm1(-(h1 - h0))).sum(axis=1)


def dispersion(daily_counts_path, start: str, end: str) -> dict:
    """Pearson dispersion of weekly failure counts in [start, end], from data available at the freeze date.

    model: pooled over drive model x week cells, expected = the model's own rate in the window x its
    drive-days that week (clustering within a model: pods, batches). fleet: fleet weekly totals against
    a constant rate (adds fleet-wide shocks such as maintenance sweeps). Only complete Mon-Sun weeks.
    """
    con = duckdb.connect()
    df = con.execute(f"""
        SELECT model, ((date - DATE '1970-01-01')::INT + 3) // 7 AS wk, count(DISTINCT date) AS ndays,
               sum(drives) AS dd, sum(failures) AS f
        FROM '{daily_counts_path}' WHERE date BETWEEN DATE '{start}' AND DATE '{end}'
        GROUP BY 1, 2""").df()
    full = df.groupby("wk").ndays.transform("max") == 7
    df = df[full]
    rate = df.groupby("model").f.transform("sum") / df.groupby("model").dd.transform("sum")
    e = rate * df.dd
    m = e > 0
    n_models = df.loc[m, "model"].nunique()
    phi_model = float((((df.f - e) ** 2 / e)[m]).sum() / max(m.sum() - n_models, 1))
    wk = df.groupby("wk")[["f", "dd"]].sum()
    ew = wk.dd * wk.f.sum() / wk.dd.sum()
    phi_fleet = float((((wk.f - ew) ** 2) / ew).sum() / (len(wk) - 1))
    return {"phi_model": max(phi_model, 1.0), "phi_fleet": max(phi_fleet, 1.0), "weeks": int(len(wk))}


def predictive(mu_draws: np.ndarray, levels=(0.05, 0.95), rng=None, per_draw: int = 20, phi: float = 1.0) -> dict:
    """Mix Poisson(μ_s) over parameter draws -> point forecast and prediction interval for K.

    phi > 1 adds overdispersion: K = φ·Poisson(μ/φ), which has mean μ and variance φμ (quasi-Poisson).
    Both the independent-units (Meeker) interval and the dispersion-calibrated one are returned.
    """
    rng = rng or np.random.default_rng(0)
    mu = np.repeat(mu_draws, per_draw)
    lo, hi = np.quantile(rng.poisson(mu), levels)
    out = {"expected": float(mu_draws.mean()), "pi_lo": int(lo), "pi_hi": int(hi),
           "mu_lo": float(np.quantile(mu_draws, levels[0])), "mu_hi": float(np.quantile(mu_draws, levels[1]))}
    if phi > 1:
        lo, hi = np.quantile(phi * rng.poisson(mu / phi), levels)
        out.update(pi_disp_lo=int(np.floor(lo)), pi_disp_hi=int(np.ceil(hi)))
    else:
        out.update(pi_disp_lo=out["pi_lo"], pi_disp_hi=out["pi_hi"])
    return out


def forecast(drives: pd.DataFrame, tc: str, horizon_end: str, conditional: bool,
             n_draws: int = 2000, seed: int = 0, models: dict | None = None,
             phi: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Forecast failures per drive model in (tc, horizon_end].

    conditional=False: fleet frozen at tc (ex-ante). conditional=True: actual service after tc.
    Returns a per-model table and the fleet-total predictive summary (draws summed across models,
    so parameter uncertainty is independent between drive models).
    """
    rng = np.random.default_rng(seed)
    t0, t1 = day(tc), day(horizon_end)
    hist = as_of(drives, t0)
    models = models or fit_life_models(hist)
    if conditional:
        fut = drives[(drives.last_day > t0) & (drives.first_day <= t1)].copy()
        start = np.maximum(fut.first_day, t0 + 1)
        end = np.minimum(fut.last_day, t1)
        fut["a0"] = (fut.entry_age_d + (start - fut.first_day)) / Y
        fut["a1"] = (fut.entry_age_d + (end - fut.first_day + 1)) / Y
    else:
        fut = hist[hist.last_day == t0].copy()  # alive and in service at the freeze date
        fut = fut[~fut.event]
        fut["a0"] = fut.exit_age_d / Y
        fut["a1"] = fut.a0 + (t1 - t0) / Y
    rows, total = [], np.zeros(n_draws)
    for model, g in fut.groupby("model"):
        lm = models.get(model)
        if lm is None:  # model first seen after tc: no history to forecast from
            continue
        params = lm.draws(n_draws, rng)
        if lm.kind == "weibull":
            # the few drives of a Weibull model without usable ages: forecast at the model's constant rate
            noage = g[~g.age_ok]
            g = g[g.age_ok]
            lam = rng.gamma(lm.failures + 0.5, 1.0 / lm.drive_years, size=(n_draws, 1))
            mu = (_expected_counts(lm, g.a0.to_numpy(), g.a1.to_numpy(), params)
                  + lam[:, 0] * float((noage.a1 - noage.a0).sum()))
            g = pd.concat([g, noage])
        else:
            mu = _expected_counts(lm, g.a0.to_numpy(), g.a1.to_numpy(), params)
        total += mu
        p = predictive(mu, rng=rng, phi=(phi or {}).get("phi_model", 1.0))
        rows.append({"model": model, "life_model": lm.kind, "regime_at_tc": lm.regime,
                     "beta": lm.beta, "drives": len(g), "drive_years": float((g.a1 - g.a0).sum()), **p})
    tab = pd.DataFrame(rows).sort_values("expected", ascending=False).reset_index(drop=True)
    return tab, predictive(total, rng=rng, phi=(phi or {}).get("phi_fleet", 1.0))


def actual_failures(drives: pd.DataFrame, tc: str, horizon_end: str) -> pd.Series:
    t0, t1 = day(tc), day(horizon_end)
    f = drives[drives.event & (drives.last_day > t0) & (drives.last_day <= t1)]
    return f.groupby("model").size()


# ------------------------------------------------------------------ rolling-origin backtest (full history)
def horizon_end(origin: str, months: int) -> str:
    """Last day of a horizon of `months` months starting on `origin` (the day after the freeze date)."""
    return str((pd.Timestamp(origin) + pd.DateOffset(months=months) - pd.Timedelta(1, "D")).date())


def rolling_backtest(drives: pd.DataFrame, daily_counts_path, origins, horizons=(6, 12), last_date: str | None = None,
                     n_draws: int = 2000, dispersion_days: int = 365) -> tuple[pd.DataFrame, dict]:
    """Ex-ante forecasts made at each origin (the data frozen the day before it) and scored on the drives in
    service at the freeze (oos.frozen_fleet_failures), for each horizon that ends inside the data. Life models
    are fit on the history to the freeze; dispersion on the trailing `dispersion_days`. Returns one row per
    (origin, horizon) and {(origin, horizon): per-model table with actual counts}."""
    from .oos import frozen_fleet_failures, score_forecast
    last = day(last_date) if last_date else int(drives.last_day.max())
    rows, tabs = [], {}
    for o in origins:
        o = str(pd.Timestamp(o).date())
        tc = str((pd.Timestamp(o) - pd.Timedelta(1, "D")).date())
        t0 = day(tc)
        ends = [(h, horizon_end(o, h)) for h in horizons if day(horizon_end(o, h)) <= last]
        if not ends:
            continue
        life = fit_life_models(as_of(drives, t0))
        phi = dispersion(daily_counts_path, str(np.datetime64(t0 - dispersion_days + 1, "D")), tc)
        for h, end in ends:
            tab, tot = forecast(drives, tc, end, False, n_draws=n_draws, models=life, phi=phi)
            actual = frozen_fleet_failures(drives, t0, day(end))
            sc = score_forecast(tot, tab.to_dict("records"), actual)
            tab["actual"] = tab.model.map(actual).fillna(0).astype(int)
            tab["inside_pi_disp"] = tab.actual.between(tab.pi_disp_lo, tab.pi_disp_hi)
            tabs[(o, h)] = tab
            rows.append({"origin": o, "freeze": tc, "horizon_months": h, "end": end, "expected": tot["expected"],
                         "pi_lo": tot["pi_lo"], "pi_hi": tot["pi_hi"], "pi_disp_lo": tot["pi_disp_lo"],
                         "pi_disp_hi": tot["pi_disp_hi"], "actual": sc["actual"],
                         "actual_over_expected": sc["actual_over_expected"], "inside_pi_disp": sc["inside_pi"],
                         "inside_pi": bool(tot["pi_lo"] <= sc["actual"] <= tot["pi_hi"]),
                         "models": sc["models"], "model_coverage": sc["model_coverage"],
                         "failures_in_models_not_forecast": sc["failures_in_models_not_forecast"],
                         "weibull_models": int((tab.life_model == "weibull").sum()),
                         "phi_model": phi["phi_model"], "phi_fleet": phi["phi_fleet"]})
    return pd.DataFrame(rows), tabs


def summarize_backtest(bt: pd.DataFrame) -> dict:
    """Error and interval coverage across origins, per horizon."""
    out = {}
    for h, g in bt.groupby("horizon_months"):
        r = np.log(g.actual_over_expected)
        out[int(h)] = {"origins": int(len(g)), "coverage_pi_disp": float(g.inside_pi_disp.mean()),
                       "coverage_pi": float(g.inside_pi.mean()),
                       "median_actual_over_expected": float(np.exp(np.median(r))),
                       "mean_abs_pct_error": float(100 * (g.actual / g.expected - 1).abs().mean()),
                       "worst": g.loc[(g.actual / g.expected - 1).abs().idxmax(), ["origin", "expected", "actual"]].to_dict(),
                       "under_forecasts": int((g.actual > g.pi_disp_hi).sum()),
                       "over_forecasts": int((g.actual < g.pi_disp_lo).sum()),
                       "mean_model_coverage": float(g.model_coverage.mean())}
    return out


def calibrated_intervals(bt: pd.DataFrame, level: float = 0.9, min_prior: int = 3,
                         bias: bool = False, window: int | None = None) -> pd.DataFrame:
    """Widen each rolling forecast's interval by the error the forecasts made before it.

    The model's own interval (pi_disp: count noise with the trailing year's overdispersion) covers count noise
    only; the forecast's real error is mostly the year-to-year change in the hazard. For each origin and
    horizon this uses the log(actual / expected) of the earlier forecasts of the same horizon that were already
    scored at the freeze (end <= freeze), so nothing from the future is used:
        centre = log(expected) + mean of the earlier log errors (if bias; off by default: in the backtest
                 the bias does not carry from one origin to the next)
        half-width = z * sqrt(sd of the earlier log errors^2 + (model's own log half-width / z)^2)
    Rows with fewer than min_prior earlier scored forecasts get no calibrated interval. window keeps only the
    latest `window` earlier errors (None: all of them)."""
    z = float(stats.norm.ppf(0.5 + level / 2))
    out = []
    for h, g in bt.sort_values("origin").groupby("horizon_months"):
        g = g.copy()
        lr = np.log(g.actual / g.expected)
        own = np.log(g.pi_disp_hi / g.expected) / z
        lo, hi, n_prior, b_used, s_used = [], [], [], [], []
        for i, r in enumerate(g.itertuples()):
            prior = pd.to_datetime(g.end) <= pd.Timestamp(r.freeze)
            e = lr[prior.to_numpy()]
            if window is not None:
                e = e.iloc[-window:]
            n_prior.append(int(len(e)))
            if len(e) < min_prior:
                lo.append(np.nan); hi.append(np.nan); b_used.append(np.nan); s_used.append(np.nan)
                continue
            b = float(e.mean()) if bias else 0.0
            s = float(e.std(ddof=1))
            w = z * np.sqrt(s ** 2 + own.iloc[i] ** 2)
            c = np.log(r.expected) + b
            lo.append(float(np.exp(c - w))); hi.append(float(np.exp(c + w)))
            b_used.append(b); s_used.append(s)
        g["n_prior"], g["bias_log"], g["sd_log"] = n_prior, b_used, s_used
        g["pi_cal_lo"], g["pi_cal_hi"] = lo, hi
        g["inside_pi_cal"] = np.where(g.pi_cal_lo.notna(), g.actual.between(g.pi_cal_lo, g.pi_cal_hi), np.nan)
        out.append(g)
    return pd.concat(out).sort_values(["origin", "horizon_months"]).reset_index(drop=True)


def calibration_summary(cal: pd.DataFrame) -> dict:
    """Coverage of the model's own and the calibrated intervals, on the origins that have a calibrated one."""
    out = {}
    for h, g in cal[cal.pi_cal_lo.notna()].groupby("horizon_months"):
        out[int(h)] = {"origins": int(len(g)), "coverage_pi_disp": float(g.inside_pi_disp.mean()),
                       "coverage_pi_cal": float(g.inside_pi_cal.astype(bool).mean()),
                       "median_width_pi_disp_pct": float(100 * ((g.pi_disp_hi - g.pi_disp_lo) / g.expected).median()),
                       "median_width_pi_cal_pct": float(100 * ((g.pi_cal_hi - g.pi_cal_lo) / g.expected).median())}
    return out


def calibrate_forward(bt: pd.DataFrame, expected: float, pi_disp_hi: float, horizon_months: int,
                      freeze: str, level: float = 0.9, bias: bool = False, window: int | None = None) -> dict:
    """The calibrated interval for a forecast made now: every earlier scored forecast of that horizon."""
    z = float(stats.norm.ppf(0.5 + level / 2))
    g = bt[(bt.horizon_months == horizon_months) & (pd.to_datetime(bt.end) <= pd.Timestamp(freeze))]
    e = np.log(g.sort_values("origin").actual / g.sort_values("origin").expected)
    if window is not None:
        e = e.iloc[-window:]
    b = float(e.mean()) if bias else 0.0
    s = float(e.std(ddof=1))
    w = z * np.sqrt(s ** 2 + (np.log(pi_disp_hi / expected) / z) ** 2)
    c = np.log(expected) + b
    return {"expected": expected, "centre": float(np.exp(c)), "pi_cal_lo": float(np.exp(c - w)),
            "pi_cal_hi": float(np.exp(c + w)), "bias_log": b, "sd_log": s, "n_prior": int(len(e)),
            "level": level}

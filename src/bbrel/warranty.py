"""Warranty analysis: what the vendor's warranty covers, what it is worth, and what can void it.

Buyer's side (a fleet operator such as Backblaze)
    coverage     failures and exposure inside vs past each model's warranty period, with the warranty
                 clock started `lag` years before first power-on (warranties run from the vendor's ship
                 date; power-on hours start at install, so shelf and transit time is unobserved).
    next_year    the failure forecast of forecast.py split at warranty expiry: how many of next year's
                 failures the vendor pays for, and how many drives lose coverage during the year.
    age replacement with a warranty credit: a failure before expiry returns a replacement drive, so its
                 cost is Cf - credit; after expiry it is Cf. Does that move the cost-optimal retirement age?

Manufacturer's side
    claims       expected claims per drive sold over the warranty, M(W), from the renewal function
                 M(t) = F(t) + ∫ M(t-x) dF(x) (Jiang, *Introduction to Quality and Reliability Engineering*,
                 sec. 16.5.1: free-replacement warranty, non-repairable item; a replacement carries the rest of
                 the original warranty, so claims on one sold unit form a renewal process on [0, W]).
                 Compared with the claims the datasheet AFR implies.

Two-dimensional warranty (age x usage)
    workload     annualized TB transferred per drive from the change in SMART 241/242 (LBAs written/read,
                 512-byte units) over the study, against the TB/yr rating the warranty assumes.
    landmark     does failure rate rise with workload? Workload is measured in a fixed baseline (the first
                 LANDMARK_DAYS after an origin) and failures are counted only after it, so the exposure is
                 measured before the outcome and in the same way for every drive. (Measuring each drive over
                 its own observed window biases the comparison: drives that fail have shorter windows.)
                 Over the full history the landmark is stacked: one at each study-year origin, each followed
                 up for one year (to the next origin's landmark), and strata are model x age-year x origin.
                 A drive in service across several origins appears once per origin, so errors are clustered
                 by drive. With a single origin at the start of the data this is the one-year study's design.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

from . import forecast as fc
from . import specs

Y = 365.25
LAGS_Y = (0.0, 0.25, 0.5)
LBA_BYTES = 512
MAX_TB_YR = 8_800          # ~280 MB/s sustained for a year: above this a counter jumped
MIN_WINDOW_DAYS = 60
LANDMARK_DAYS = 90         # workload measured in the 90 days after an origin; failures counted after them
FOLLOW_UP_DAYS = 365       # follow-up after each landmark, so stacked origins don't overlap
MAX_P99_OVER_RATING = 2.0  # a model whose 99th percentile is > 2x its rating has unvalidated counter units
MIN_COUNTER_COVERAGE = 0.9
WORKLOAD_BANDS = (0, 0.25, 0.5, 1.0, np.inf)   # fraction of the rating


def _rate_ci(f, dy, conf=0.95):
    a = 1 - conf
    lo = stats.chi2.ppf(a / 2, 2 * f) / 2 if f > 0 else 0.0
    hi = stats.chi2.ppf(1 - a / 2, 2 * f + 2) / 2
    return 100 * f / dy, 100 * lo / dy, 100 * hi / dy


def _rr_ci(f1, dy1, f0, dy0, conf=0.95):
    """Rate ratio (1 vs 0) with the exact conditional (binomial) interval."""
    n = f1 + f0
    if n == 0 or dy1 == 0 or dy0 == 0:
        return np.nan, np.nan, np.nan, np.nan
    ci = stats.binomtest(int(f1), int(n)).proportion_ci(conf, method="exact")
    odds = dy0 / dy1
    to_rr = lambda p: p / (1 - p) * odds if p < 1 else np.inf
    p0 = dy1 / (dy1 + dy0)
    pval = stats.binomtest(int(f1), int(n), p0).pvalue
    return (f1 / dy1) / (f0 / dy0) if f0 else np.inf, to_rr(ci.low), to_rr(ci.high), pval


# ------------------------------------------------------------------ coverage (buyer)

def coverage(drives: pd.DataFrame, lag_y: float = 0.0) -> pd.DataFrame:
    """Per model: failures and drive-years inside vs past the warranty, AFR in each, and their ratio.

    drives: forecast.load_drives() frame. Only drives with trustworthy power-on ages (age_ok).
    """
    d = drives[drives.age_ok].copy()
    d["warranty_y"] = d.model.map(lambda m: specs.warranty_terms(m)[0])
    cut = (d.warranty_y - lag_y) * Y
    d["dy_in"] = (np.minimum(d.exit_age_d, cut) - d.entry_age_d).clip(lower=0) / Y
    d["dy_out"] = (d.exit_age_d - np.maximum(d.entry_age_d, cut)).clip(lower=0) / Y
    d["f_in"] = d.event & (d.exit_age_d <= cut)
    d["f_out"] = d.event & (d.exit_age_d > cut)
    g = d.groupby("model").agg(manufacturer=("manufacturer", "first"), warranty_y=("warranty_y", "first"),
                               drives=("serial_number", "size"), f_in=("f_in", "sum"), f_out=("f_out", "sum"),
                               dy_in=("dy_in", "sum"), dy_out=("dy_out", "sum")).reset_index()
    rows = []
    for _, r in g.iterrows():
        a_in = _rate_ci(r.f_in, r.dy_in) if r.dy_in > 0 else (np.nan,) * 3
        a_out = _rate_ci(r.f_out, r.dy_out) if r.dy_out > 0 else (np.nan,) * 3
        rr = _rr_ci(r.f_out, r.dy_out, r.f_in, r.dy_in)
        rows.append({**r.to_dict(), "lag_y": lag_y,
                     "share_failures_out": r.f_out / max(r.f_in + r.f_out, 1),
                     "share_exposure_out": r.dy_out / (r.dy_in + r.dy_out),
                     "afr_in": a_in[0], "afr_in_lo": a_in[1], "afr_in_hi": a_in[2],
                     "afr_out": a_out[0], "afr_out_lo": a_out[1], "afr_out_hi": a_out[2],
                     "rr_out_in": rr[0], "rr_lo": rr[1], "rr_hi": rr[2], "rr_p": rr[3]})
    return pd.DataFrame(rows)


def coverage_fleet(cov: pd.DataFrame) -> dict:
    f_in, f_out, dy_in, dy_out = cov.f_in.sum(), cov.f_out.sum(), cov.dy_in.sum(), cov.dy_out.sum()
    rr = _rr_ci(f_out, dy_out, f_in, dy_in)
    # the same comparison restricted to models observed on both sides of expiry (age mix differs by model)
    both = cov[(cov.dy_in > 50) & (cov.dy_out > 50)]
    rr_b = _rr_ci(both.f_out.sum(), both.dy_out.sum(), both.f_in.sum(), both.dy_in.sum())
    # model-standardized: expected out-of-warranty failures at each model's in-warranty rate
    e_out = float((both.f_in / both.dy_in * both.dy_out).sum())
    smr = both.f_out.sum() / e_out if e_out > 0 else np.nan
    smr_lo, smr_hi = (stats.chi2.ppf(0.025, 2 * both.f_out.sum()) / 2 / e_out,
                      stats.chi2.ppf(0.975, 2 * both.f_out.sum() + 2) / 2 / e_out)
    return {"failures_in": int(f_in), "failures_out": int(f_out),
            "share_failures_out": float(f_out / (f_in + f_out)),
            "share_exposure_out": float(dy_out / (dy_in + dy_out)),
            "afr_in": float(100 * f_in / dy_in), "afr_out": float(100 * f_out / dy_out),
            "rr_out_in_crude": float(rr[0]),
            "models_both_sides": int(len(both)),
            "rr_out_in_within_model": float(smr), "rr_within_lo": float(smr_lo), "rr_within_hi": float(smr_hi)}


# ------------------------------------------------------------------ next year (buyer)

def retirement_rates(drives: pd.DataFrame, end_day: int, grace_days: int = 7, since_day: int | None = None) -> pd.Series:
    """Per model: non-failure exits (retired, migrated, repurposed) per drive-year over the study, or from
    since_day to end_day (over a long history, the recent rate rather than an average over every era).

    Drive Stats is a daily snapshot of the drives in service, so a drive that stops appearing without a
    failure flag left for another reason; it is censored in every life analysis here. Drives last seen
    within grace_days of the study's end are still in service."""
    lo = drives.first_day if since_day is None else np.maximum(drives.first_day, since_day)
    seen = drives.last_day >= lo
    d = drives.assign(retired=(~drives.event) & (drives.last_day < end_day - grace_days) & seen,
                      dy=np.clip(drives.last_day - lo + 1, 0, None) / Y)
    g = d.groupby("model").agg(ret=("retired", "sum"), dy=("dy", "sum"))
    return g.ret / g.dy


def next_year(drives: pd.DataFrame, tc: str, horizon_end: str, lag_y: float = 0.0,
              n_draws: int = 2000, seed: int = 0, phi: float = 1.0,
              retire_rate: pd.Series | None = None, models: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Ex-ante forecast of failures in (tc, horizon_end] split at each drive's warranty expiry.

    Same life models and parameter draws as forecast.forecast(conditional=False). Drives without usable
    ages cannot be placed relative to expiry: their expected failures are reported as 'unknown'.
    retire_rate: optional per-model rate (per drive-year) at which drives leave service without failing;
    each drive's expected failures are then thinned by its expected share of the horizon still in service,
    (1 - exp(-r Δ)) / (r Δ). Without it the fleet is frozen at tc.
    """
    rng = np.random.default_rng(seed)
    t0, t1 = fc.day(tc), fc.day(horizon_end)
    hist = fc.as_of(drives, t0)
    models = models or fc.fit_life_models(hist)
    fut = hist[(hist.last_day == t0) & ~hist.event].copy()
    fut["a0"] = fut.exit_age_d / Y
    fut["a1"] = fut.a0 + (t1 - t0) / Y
    rows = []
    tot = {k: np.zeros(n_draws) for k in ("in", "out", "unknown")}
    for model, g in fut.groupby("model"):
        lm = models.get(model)
        if lm is None:
            continue
        w = specs.warranty_terms(model)[0]
        c = w - lag_y
        params = lm.draws(n_draws, rng)
        lam = rng.gamma(lm.failures + 0.5, 1.0 / lm.drive_years, size=(n_draws, 1))
        ok, no = g[g.age_ok], g[~g.age_ok]
        a0, a1 = ok.a0.to_numpy(), ok.a1.to_numpy()
        m_in, m_out = a0 < c, a1 > c
        mu_in = fc._expected_counts(lm, a0[m_in], np.minimum(a1[m_in], c), params)
        mu_out = fc._expected_counts(lm, np.maximum(a0[m_out], c), a1[m_out], params)
        mu_unk = lam[:, 0] * float((no.a1 - no.a0).sum())
        r = float(retire_rate.get(model, 0.0)) if retire_rate is not None else 0.0
        if r > 0:
            span = (t1 - t0) / Y
            keep = -np.expm1(-r * span) / (r * span)
            mu_in, mu_out, mu_unk = mu_in * keep, mu_out * keep, mu_unk * keep
        for k, v in (("in", mu_in), ("out", mu_out), ("unknown", mu_unk)):
            tot[k] += v
        rows.append({"model": model, "warranty_y": w, "life_model": lm.kind, "drives": len(g),
                     "retire_rate": r,
                     "drives_no_age": len(no),
                     "already_expired": int((a0 >= c).sum()),
                     "expiring_in_horizon": int(((a0 < c) & (a1 >= c)).sum()),
                     "expected_in": float(mu_in.mean()), "expected_out": float(mu_out.mean()),
                     "expected_unknown": float(mu_unk.mean())})
    tab = pd.DataFrame(rows).sort_values("expected_out", ascending=False).reset_index(drop=True)
    summ = {k: fc.predictive(v, rng=rng, phi=phi) for k, v in tot.items()}
    summ["lag_y"] = lag_y
    summ["drives"] = int(tab.drives.sum())
    summ["expiring_in_horizon"] = int(tab.expiring_in_horizon.sum())
    summ["already_expired"] = int(tab.already_expired.sum())
    return tab, summ


# ------------------------------------------------------------------ claims per drive (manufacturer)

def renewal_function(cdf, w: float, n: int = 1000) -> float:
    """M(w) for a renewal process with inter-renewal cdf F (vectorised cdf over years), on an n-step grid."""
    t = np.linspace(0, w, n + 1)
    F = np.clip(cdf(t), 0, 1)
    dF = np.diff(F)
    M = np.zeros(n + 1)
    for i in range(1, n + 1):
        M[i] = F[i] + np.dot(M[i - 1::-1], dF[:i])
    return float(M[-1])


def claims_per_drive(lm: fc.LifeModel, w: float, n_draws: int = 200, seed: int = 0,
                     cdf=None) -> dict:
    """Expected warranty claims per drive sold, M(W), with a 90% interval over parameter draws.

    lm: the drive model's life model (forecast.LifeModel). cdf: optional point-estimate cdf that replaces
    the life model's (e.g. a two-mode GLFP fit); its interval then comes from the life model's draws scaled
    to the point estimate.
    """
    rng = np.random.default_rng(seed)
    if lm.kind == "weibull":
        point = renewal_function(lambda t: -np.expm1(-(t / lm.eta) ** lm.beta), w)
        draws = np.array([renewal_function(lambda t, b=b, e=e: -np.expm1(-(t / e) ** b), w, n=300)
                          for b, e in lm.draws(n_draws, rng)])
    else:  # Poisson process: M(W) = λW exactly
        point = lm.rate * w
        draws = lm.draws(n_draws, rng)[:, 0] * w
    out = {"m_w": point, "m_w_lo": float(np.quantile(draws, 0.05)), "m_w_hi": float(np.quantile(draws, 0.95)),
           "source": lm.kind}
    if cdf is not None:
        m = renewal_function(cdf, w)
        scale = m / point if point > 0 else 1.0
        out.update(m_w=m, m_w_lo=out["m_w_lo"] * scale, m_w_hi=out["m_w_hi"] * scale, source="glfp")
    return out


def datasheet_claims(model: str, w: float) -> float:
    """Claims per drive over W implied by the datasheet AFR (constant rate)."""
    a = specs.datasheet_afr(model)
    return np.nan if a is None else -np.log1p(-a / 100) * w


def reserve_interval(m_w_draws_lo: float, m_w: float, m_w_hi: float, units: int, phi: float = 1.0,
                     seed: int = 0) -> tuple[int, int]:
    """90% prediction interval for claims on `units` drives sold: Poisson(units·M) mixed over a lognormal
    whose 5–95% range matches M's interval, with quasi-Poisson dispersion phi."""
    rng = np.random.default_rng(seed)
    s = (np.log(m_w_hi) - np.log(m_w_draws_lo)) / (2 * 1.645) if m_w_draws_lo > 0 else 0.0
    mu = units * m_w * np.exp(rng.normal(0, s, 20000) - s ** 2 / 2)
    k = phi * rng.poisson(mu / phi)
    return int(np.quantile(k, 0.05)), int(np.ceil(np.quantile(k, 0.95)))


# ------------------------------------------------------------------ age replacement with a warranty credit

def cost_rate_credit(R, T: float, cp: float, cf: float, credit: float, wc: float) -> float:
    """Long-run cost per year of age replacement at T when a failure before age wc earns `credit`.

    Renewal-reward with each cycle starting on a new drive with a full warranty (an approximation: a
    warranty replacement inherits the rest of the original warranty, so this slightly overstates the credit).
    """
    num = cp * R(T) + cf * (1 - R(T)) - credit * (1 - R(min(T, wc)))
    den, _ = integrate.quad(R, 0, T, limit=200)
    return float(num / den)


def optimal_with_credit(beta: float, eta: float, cost_ratio: float, credit: float, wc: float,
                        t_max: float = 25.0) -> dict:
    """T* (years) and its cost rate with and without the warranty credit (Cp = 1)."""
    R = lambda t: float(np.exp(-(t / eta) ** beta))
    res = {}
    for name, cr in (("no_credit", 0.0), ("credit", credit)):
        f = lambda T, cr=cr: cost_rate_credit(R, T, 1.0, cost_ratio, cr, wc)
        # the credit makes the cost rate kinked at wc: search each side of it
        cands = [optimize.minimize_scalar(f, bounds=b, method="bounded")
                 for b in ((0.05, wc), (wc, t_max)) if b[1] > b[0]]
        best = min(cands, key=lambda r: r.fun)
        t = float(np.inf if best.x > 0.98 * t_max else best.x)
        res[name] = {"t_star_y": t, "cost_rate": float(best.fun)}
    return res


# ------------------------------------------------------------------ workload (two-dimensional warranty)

_WINDOW_SQL = """
        p AS (
          SELECT serial_number, (max(date) - min(date)) AS span_d,
                 arg_max(w, date) - arg_min(w, date) AS dw, arg_max(r, date) - arg_min(r, date) AS dr
          FROM v GROUP BY 1)"""
_RATE_SQL = f"""
               CASE WHEN p.span_d >= {MIN_WINDOW_DAYS} AND p.dw >= 0 AND p.dr >= 0
                    THEN (p.dw + p.dr) * {LBA_BYTES} / 1e12 / (p.span_d / {Y}) END AS tb_yr,
               CASE WHEN p.dw + p.dr > 0 THEN p.dw / (p.dw + p.dr) END AS write_share"""


def workload_per_drive(con, drive_days, drives) -> pd.DataFrame:
    """Annualized TB transferred (read + write) per drive over its whole observed window (descriptive)."""
    return con.execute(f"""
        WITH m AS (SELECT serial_number, model, manufacturer, age_ok FROM '{drives}'),
        v AS (
          SELECT d.serial_number, d.date, d.lbas_written AS w, d.lbas_read AS r
          FROM '{drive_days}' d JOIN m USING (serial_number)
          WHERE d.lbas_written IS NOT NULL AND d.lbas_read IS NOT NULL),{_WINDOW_SQL}
        SELECT m.*, p.span_d,{_RATE_SQL}
        FROM m LEFT JOIN p USING (serial_number)""").df()


def workload_landmark(con, drive_days, drives, origins=None) -> pd.DataFrame:
    """Baseline workload in the LANDMARK_DAYS after each origin, and each drive's follow-up after it.

    One row per drive and origin: drives present within 30 days of the origin and still in service at the
    landmark (origin + LANDMARK_DAYS). Follow-up runs FOLLOW_UP_DAYS from the landmark, or to the drive's last
    day: dy_after (years), event (failed in follow-up), age_land_d / exit_age_d (ages at the landmark and at
    the end of follow-up, meaningful only where age_ok). origins defaults to the first day of the data.
    """
    if origins is None:
        origins = [con.execute(f"SELECT min(first_date) FROM '{drives}'").fetchone()[0]]
    o_sql = ", ".join(f"(DATE '{pd.Timestamp(o).date()}')" for o in origins)
    return con.execute(f"""
        WITH o AS (SELECT col0 AS origin, col0 + {LANDMARK_DAYS} AS land, col0 + {LANDMARK_DAYS + FOLLOW_UP_DAYS} AS fu_end
                   FROM (VALUES {o_sql})),
        m AS (
          SELECT serial_number, model, manufacturer, age_ok, o.origin, o.land,
                 event AND last_date <= o.fu_end AS event,
                 exit_age_d - (last_date - least(last_date, o.fu_end)) AS exit_age_d,
                 entry_age_d + (o.land - first_date) AS age_land_d,
                 (least(last_date, o.fu_end) - o.land) / {Y} AS dy_after
          FROM '{drives}' CROSS JOIN o
          WHERE first_date <= o.origin + 30 AND last_date > o.land),
        v AS (
          SELECT d.serial_number, m.origin, d.date, d.lbas_written AS w, d.lbas_read AS r
          FROM '{drive_days}' d JOIN m ON d.serial_number = m.serial_number
           AND d.date BETWEEN m.origin AND m.land
          WHERE d.lbas_written IS NOT NULL AND d.lbas_read IS NOT NULL),
        p AS (
          SELECT serial_number, origin, (max(date) - min(date)) AS span_d,
                 arg_max(w, date) - arg_min(w, date) AS dw, arg_max(r, date) - arg_min(r, date) AS dr
          FROM v GROUP BY 1, 2)
        SELECT m.* EXCLUDE (land), p.span_d,{_RATE_SQL}
        FROM m LEFT JOIN p USING (serial_number, origin)""").df()


def workload_models(wl: pd.DataFrame) -> pd.DataFrame:
    """Per model: counter coverage, workload distribution and share above the rating.

    usable: counters reported by >= MIN_COUNTER_COVERAGE of drives, and units plausible (99th percentile
    within MAX_P99_OVER_RATING x the rating; bimodal models above that mix units or service roles)."""
    wl = wl.copy()
    wl["valid"] = wl.tb_yr.notna() & (wl.tb_yr <= MAX_TB_YR)
    rows = []
    for model, g in wl.groupby("model"):
        rating = specs.warranty_terms(model)[1]
        v = g[g.valid]
        cov = len(v) / len(g)
        p99 = v.tb_yr.quantile(0.99) if len(v) else np.nan
        units_ok = bool(len(v) and p99 <= MAX_P99_OVER_RATING * rating)
        rows.append({"model": model, "manufacturer": g.manufacturer.iloc[0], "drives": len(g),
                     "with_counter": len(v), "coverage": cov, "units_plausible": units_ok,
                     "usable": bool(cov >= MIN_COUNTER_COVERAGE and units_ok),
                     "rating_tb_yr": rating,
                     "median_tb_yr": v.tb_yr.median() if len(v) else np.nan,
                     "p10_tb_yr": v.tb_yr.quantile(0.1) if len(v) else np.nan,
                     "p90_tb_yr": v.tb_yr.quantile(0.9) if len(v) else np.nan,
                     "p99_tb_yr": p99,
                     "share_over_rating": float((v.tb_yr > rating).mean()) if len(v) else np.nan,
                     "median_write_share": v.write_share.median() if len(v) else np.nan,
                     "dropped_counter_jumps": int((g.tb_yr > MAX_TB_YR).sum())})
    return pd.DataFrame(rows).sort_values("drives", ascending=False).reset_index(drop=True)


def _landmark_frame(lm: pd.DataFrame, usable: list[str]) -> pd.DataFrame:
    """age_ok drives of usable models with a baseline workload; expected failures after the landmark from
    each drive's model x age-year stratum (indirect standardization on the landmark cohort)."""
    d = lm[lm.model.isin(usable) & lm.age_ok & (lm.tb_yr > 0) & (lm.tb_yr <= MAX_TB_YR)].copy()
    d["dy"] = (d.exit_age_d - d.age_land_d) / Y
    d = d[d.dy > 0]
    d["age_band"] = np.floor(d.age_land_d / Y).clip(upper=9)
    if "origin" not in d:
        d["origin"] = pd.Timestamp(0)
    strat = d.groupby(["model", "age_band", "origin"]).agg(f=("event", "sum"), dy=("dy", "sum"))
    d = d.join((strat.f / strat.dy).rename("rate"), on=["model", "age_band", "origin"])
    d["e"] = d.rate * d.dy
    d["rating"] = d.model.map(lambda m: float(specs.warranty_terms(m)[1])).astype(float)
    d["frac"] = d.tb_yr / d.rating
    return d


def _oe_row(g, **kw):
    o, e = int(g.event.sum()), float(g.e.sum())
    lo = stats.chi2.ppf(0.025, 2 * o) / 2 / e if o else 0.0
    hi = stats.chi2.ppf(0.975, 2 * o + 2) / 2 / e
    return {**kw, "drives": len(g), "drive_years": float(g.dy.sum()), "median_tb_yr": float(g.tb_yr.median()),
            "observed": o, "expected": e, "o_over_e": o / e if e else np.nan, "lo": lo, "hi": hi}


def workload_failure(lm: pd.DataFrame, usable: list[str]) -> pd.DataFrame:
    """Observed / expected failures after the landmark by baseline workload: as a fraction of the rating,
    and by within-model fifth (relative workload)."""
    d = _landmark_frame(lm, usable)
    d["fifth"] = d.groupby(["model", "origin"]).tb_yr.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    d["band"] = pd.cut(d.frac, WORKLOAD_BANDS, labels=False, right=False)
    names = {0: "< 25% of rating", 1: "25–50%", 2: "50–100%", 3: "> rating"}
    out = [_oe_row(g, view="rating", band=names[int(k)]) for k, g in d.groupby("band")]
    out += [_oe_row(g, view="within_model", band=f"fifth {int(k) + 1}") for k, g in d.groupby("fifth")]
    return pd.DataFrame(out)


def workload_trend(lm: pd.DataFrame, usable: list[str]) -> dict:
    """Poisson regression of post-landmark failures on log2(baseline workload), centred within model,
    with model x age-band expected counts as the offset: the rate ratio per doubling of workload."""
    import statsmodels.api as sm
    d = _landmark_frame(lm, usable)
    d = d[d.rate > 0]
    x = np.log2(d.tb_yr) - d.groupby(["model", "origin"]).tb_yr.transform(lambda s: np.log2(s).mean())
    # a drive followed at several origins is one cluster
    groups = pd.factorize(d.serial_number)[0] if "serial_number" in d else np.arange(len(d))
    fit = sm.GLM(d.event.astype(float), sm.add_constant(x.to_numpy()), family=sm.families.Poisson(),
                 offset=np.log(d.e)).fit(cov_type="cluster", cov_kwds={"groups": groups})
    b, se = float(np.asarray(fit.params)[1]), float(np.asarray(fit.bse)[1])
    return {"rr_per_doubling": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
            "hi": float(np.exp(b + 1.96 * se)), "p": float(np.asarray(fit.pvalues)[1]),
            "drives": int(d.serial_number.nunique()) if "serial_number" in d else int(len(d)),
            "drive_origins": int(len(d)), "origins": int(d.origin.nunique()),
            "failures": int(d.event.sum()), "models": int(d.model.nunique())}


def over_rating_crude(lm: pd.DataFrame, model: str) -> dict:
    """For a model without usable ages (e.g. ST8000DM002): AFR after the landmark for drives above vs at or
    below the workload rating. Not age-adjusted; every drive of such a model is old, so the age mix of the
    two groups is similar, but this is a crude comparison."""
    d = lm[(lm.model == model) & (lm.tb_yr > 0) & (lm.tb_yr <= MAX_TB_YR) & (lm.dy_after > 0)]
    rating = specs.warranty_terms(model)[1]
    hi, lo = d[d.tb_yr > rating], d[d.tb_yr <= rating]
    rr = _rr_ci(hi.event.sum(), hi.dy_after.sum(), lo.event.sum(), lo.dy_after.sum())
    return {"model": model, "rating_tb_yr": rating, "drives_over": int(len(hi)), "drives_under": int(len(lo)),
            "failures_over": int(hi.event.sum()), "failures_under": int(lo.event.sum()),
            "afr_over": float(100 * hi.event.sum() / hi.dy_after.sum()),
            "afr_under": float(100 * lo.event.sum() / lo.dy_after.sum()),
            "rr": rr[0], "rr_lo": rr[1], "rr_hi": rr[2], "p": rr[3]}


# ------------------------------------------------------------------ claims per drive, observed (primary)

def claims_observed(d: pd.DataFrame, w: float, min_band_dy: float = 100.0) -> dict:
    """Expected claims per drive over a W-year warranty from the observed hazard in each age-year:
    H(W) = Σ_k f_k / dy_k over k = 0 .. W-1 (piecewise-constant hazard; for H this small the renewal
    function M(W) ≈ H(W)). d: age_ok drives (entry_age_d, exit_age_d, event). complete is False when some
    age-year has under min_band_dy drive-years; the missing years are then filled at the mean hazard of
    the observed ones (flagged, not hidden)."""
    e, x = d.entry_age_d.to_numpy() / Y, d.exit_age_d.to_numpy() / Y
    ev = d.event.to_numpy().astype(bool)
    h, var, obs = [], [], []
    for k in range(int(np.ceil(w))):
        top = min(k + 1, w)
        dy = float(np.clip(np.minimum(x, top) - np.maximum(e, k), 0, None).sum())
        f = int((ev & (x > k) & (x <= top)).sum())
        ok = dy >= min_band_dy
        obs.append(ok)
        h.append(f / dy * (top - k) if ok else np.nan)
        var.append(f / dy ** 2 * (top - k) ** 2 if ok else np.nan)
    h, var, obs = np.array(h), np.array(var), np.array(obs)
    if not obs.any():
        return {"h_w": np.nan, "h_w_lo": np.nan, "h_w_hi": np.nan, "years_observed": 0, "complete": False}
    fill = np.nanmean(h)
    H = float(np.where(obs, h, fill).sum())
    se = float(np.sqrt(np.nansum(var) * (len(h) / obs.sum())))
    # log-scale interval keeps the lower bound positive
    s = se / H if H > 0 else 0.0
    return {"h_w": H, "h_w_lo": H * np.exp(-1.96 * s), "h_w_hi": H * np.exp(1.96 * s),
            "years_observed": int(obs.sum()), "complete": bool(obs.all()),
            "first_year_share": float(h[0] / H) if obs[0] and H > 0 else np.nan}


def hazard_by_age_year(d: pd.DataFrame, years: int = 10) -> pd.DataFrame:
    """Observed AFR (%) in each age-year [k, k+1) with exact Poisson 95% intervals (age_ok drives)."""
    e, x = d.entry_age_d.to_numpy() / Y, d.exit_age_d.to_numpy() / Y
    ev = d.event.to_numpy().astype(bool)
    rows = []
    for k in range(years):
        dy = float(np.clip(np.minimum(x, k + 1) - np.maximum(e, k), 0, None).sum())
        f = int((ev & (x > k) & (x <= k + 1)).sum())
        if dy > 0:
            a, lo, hi = _rate_ci(f, dy)
            rows.append({"age_y": k, "drive_years": dy, "failures": f, "afr": a, "afr_lo": lo, "afr_hi": hi})
    return pd.DataFrame(rows)

"""Drive model, age and calendar year: brand comparisons at the level of drive models, and where the
year-to-year swings in the fleet's failure rate come from.

Brand. poisson_glm_split compares manufacturers with every drive-year as independent evidence. But a brand is
a handful of drive models, and drives of one model share a design, firmware and often a purchase batch, so the
effective sample for a brand comparison is closer to the number of models than the number of drives. Two
model-level checks:

* cluster_robust_brand: the same GLM (manufacturer + capacity + age + year) on cells that keep the drive
  model, with the covariance clustered by model.
* model_effects + brand_meta: a GLM with one rate per drive model (plus age band and study year), then a
  random-effects meta-regression of the model log-rates on manufacturer, with the between-model variance tau^2
  estimated by Paule-Mandel. Optionally the model's vintage (the year it first appears in the fleet) is a
  covariate: newer generations and brands are confounded when one brand's models are mostly recent.

Age, period, generation. The fleet AFR moves from 0.95 % to 1.95 % between study years. decompose_years splits
each year's observed rate into what the fleet's age mix and drive-model mix predict (the model_effects fit with
the year term held at its reference) and a calendar-year effect net of both: an age-period-"cohort" model with
the drive model as the cohort, which avoids the linear age + period = cohort non-identifiability of
install-year cohorts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize, stats

from .afr import lexis_split

AGE_EDGES_Y = (0, 1, 2, 3, 4, 5, 6, 7, 20)
REF_AGE = "[3, 4)"
MIN_MODEL_FAILURES = 10


def model_cells(drives: pd.DataFrame, cal_cuts) -> pd.DataFrame:
    """Lexis cells by drive model (with manufacturer, capacity) x study year x age band, age_ok drives of the four
    named manufacturers (an "Other" brand, in the all-models build, is one small model with no failures)."""
    d = drives[drives.age_ok & (drives.manufacturer != "Other")].copy()
    d["cap_band"] = pd.cut(d.capacity_tb, [0, 10, 14, 18, 30], right=False,
                           labels=["4-8TB", "10-12TB", "14-16TB", "18-26TB"]).astype(str)
    cells = lexis_split(d, cal_cuts, age_edges_y=AGE_EDGES_Y, by=["model", "manufacturer", "cap_band"])
    cells = cells[cells.drive_years > 0].copy()
    cells["period"] = cells.period.dt.strftime("%Y-%m-%d")
    cells["log_exposure"] = np.log(cells.drive_years)
    return cells.reset_index(drop=True)


def _ref_period(cells: pd.DataFrame) -> str:
    return cells.groupby("period").drive_years.sum().idxmax()


def cluster_robust_brand(cells: pd.DataFrame) -> pd.DataFrame:
    """Manufacturer rate ratios (vs Toshiba) with errors clustered by drive model, next to the quasi-Poisson ones."""
    ref = _ref_period(cells)
    f = ("failures ~ C(manufacturer, Treatment('Toshiba')) + C(cap_band, Treatment('14-16TB'))"
         f" + C(age_band, Treatment('{REF_AGE}')) + C(period, Treatment('{ref}'))")
    groups = pd.factorize(cells.model)[0]
    rows = []
    for name, kw in (("quasi-Poisson", {"scale": "X2"}),
                     ("clustered by model", {"cov_type": "cluster", "cov_kwds": {"groups": groups}})):
        m = smf.glm(f, cells, family=sm.families.Poisson(), offset=cells.log_exposure).fit(**kw)
        ci = m.conf_int()
        for t in m.params.index:
            if "manufacturer" in t:
                rows.append({"errors": name, "manufacturer": t.split("[T.")[1].rstrip("]"),
                             "irr": np.exp(m.params[t]), "irr_lo": np.exp(ci.loc[t, 0]),
                             "irr_hi": np.exp(ci.loc[t, 1]), "p_value": m.pvalues[t]})
    out = pd.DataFrame(rows)
    out.attrs["models"] = int(cells.model.nunique())
    return out


def model_effects(cells: pd.DataFrame, min_failures: int = MIN_MODEL_FAILURES):
    """failures ~ model + age band + study year (quasi-Poisson). Returns (per-model log-rates at the reference
    age and year with standard errors, year effects, age effects, fitted model). Models with fewer than
    min_failures failures are left out: their log-rate is too uncertain to inform anything."""
    keep = cells.groupby("model").failures.transform("sum") >= min_failures
    c = cells[keep].copy()
    ref = _ref_period(c)
    f = f"failures ~ 0 + C(model) + C(age_band, Treatment('{REF_AGE}')) + C(period, Treatment('{ref}'))"
    m = smf.glm(f, c, family=sm.families.Poisson(), offset=c.log_exposure).fit(scale="X2")
    meta = c.groupby("model").agg(manufacturer=("manufacturer", "first"), cap_band=("cap_band", "first"),
                                  drive_years=("drive_years", "sum"), failures=("failures", "sum"))
    eff = []
    for model in meta.index:
        t = f"C(model)[{model}]"
        eff.append({"model": model, "log_rate": m.params[t], "se": m.bse[t]})
    eff = pd.DataFrame(eff).merge(meta.reset_index(), on="model")

    def terms(prefix):
        rows = []
        for t in m.params.index:
            if t.startswith(prefix):
                lvl = t.split("[T.")[1].rstrip("]")
                rows.append({"level": lvl, "irr": np.exp(m.params[t]), "irr_lo": np.exp(m.params[t] - 1.96 * m.bse[t]),
                             "irr_hi": np.exp(m.params[t] + 1.96 * m.bse[t]), "p_value": m.pvalues[t]})
        return pd.DataFrame(rows)

    years = pd.concat([pd.DataFrame([{"level": ref, "irr": 1.0, "irr_lo": 1.0, "irr_hi": 1.0, "p_value": np.nan}]),
                       terms("C(period")], ignore_index=True).sort_values("level").reset_index(drop=True)
    ages = terms("C(age_band")
    return eff, years, ages, m, c


def _paule_mandel(y, v, X) -> float:
    """Between-study variance tau^2 such that the generalized Q statistic equals its degrees of freedom."""
    n, p = X.shape

    def q(t2):
        w = 1 / (v + t2)
        b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        return float((w * (y - X @ b) ** 2).sum()) - (n - p)

    if q(0.0) <= 0:
        return 0.0
    return float(optimize.brentq(q, 0.0, 100.0))


def brand_meta(eff: pd.DataFrame, vintage: pd.Series | None = None, ref: str = "Toshiba") -> tuple[pd.DataFrame, dict]:
    """Random-effects meta-regression of model log-rates on manufacturer (and vintage, the year a model first
    appears, centred). Returns rate ratios vs `ref` with 95 % intervals and the fit summary."""
    e = eff.copy()
    mfrs = [ref] + sorted(m for m in e.manufacturer.unique() if m != ref)
    X = pd.DataFrame({"const": 1.0}, index=e.index)
    for mf in mfrs[1:]:
        X[mf] = (e.manufacturer == mf).astype(float)
    if vintage is not None:
        v0 = e.model.map(vintage).astype(float)
        X["vintage_per_year"] = v0 - v0.mean()
    y, v = e.log_rate.to_numpy(), (e.se ** 2).to_numpy()
    t2 = _paule_mandel(y, v, X.to_numpy())
    w = 1 / (v + t2)
    fit = sm.WLS(y, X, weights=w).fit()
    # meta-regression standard errors come from the weights alone (scale fixed at 1)
    cov = np.linalg.inv((X.to_numpy() * w[:, None]).T @ X.to_numpy())
    se = pd.Series(np.sqrt(np.diag(cov)), index=X.columns)
    rows = []
    for c in X.columns[1:]:
        b = fit.params[c]
        rows.append({"term": c, "ratio": np.exp(b), "lo": np.exp(b - 1.96 * se[c]), "hi": np.exp(b + 1.96 * se[c]),
                     "p_value": float(2 * stats.norm.sf(abs(b / se[c]))),
                     "models": int((e.manufacturer == c).sum()) if c in mfrs else int(len(e))})
    return pd.DataFrame(rows), {"tau2": t2, "tau": float(np.sqrt(t2)), "models": int(len(e)),
                                "models_by_manufacturer": e.manufacturer.value_counts().to_dict(),
                                "reference": ref, "vintage": vintage is not None}


def decompose_years(c: pd.DataFrame, m, years: pd.DataFrame) -> pd.DataFrame:
    """Per study year: observed AFR, the AFR the fleet's age and model mix predicts with the year effect held at
    the reference year, and the year effect (observed / mix-predicted is the year's rate ratio, up to fit)."""
    ref = years.loc[years.irr == 1.0, "level"].iloc[0]
    pred_ref = m.predict(c.assign(period=ref), offset=c.log_exposure)
    d = c.assign(pred_ref=pred_ref)
    g = d.groupby("period").agg(drive_years=("drive_years", "sum"), failures=("failures", "sum"),
                                expected_at_ref_year=("pred_ref", "sum")).reset_index()
    g["afr_pct"] = 100 * g.failures / g.drive_years
    g["afr_from_age_and_model_mix_pct"] = 100 * g.expected_at_ref_year / g.drive_years
    g = g.merge(years.rename(columns={"level": "period", "irr": "year_effect", "irr_lo": "year_effect_lo",
                                      "irr_hi": "year_effect_hi"})[["period", "year_effect", "year_effect_lo",
                                                                     "year_effect_hi"]], on="period", how="left")
    return g


def variance_shares(g: pd.DataFrame) -> dict:
    """How much of the between-year spread in log AFR the age/model mix and the year effect each carry
    (exposure-weighted variances; the two need not add to 1 since they covary)."""
    w = g.drive_years / g.drive_years.sum()
    var = lambda x: float((w * (x - (w * x).sum()) ** 2).sum())  # noqa: E731
    lo, lm, ly = np.log(g.afr_pct), np.log(g.afr_from_age_and_model_mix_pct), np.log(g.year_effect)
    return {"var_log_afr": var(lo), "var_mix": var(lm), "var_year_effect": var(ly),
            "share_mix": var(lm) / var(lo), "share_year_effect": var(ly) / var(lo),
            "corr_mix_year": float(np.corrcoef(lm, ly)[0, 1])}

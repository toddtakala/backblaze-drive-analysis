"""Do the headline verdicts survive when drives are not treated as independent?

    BBREL_DATA=<full history> PYTHONPATH=src python scripts/dependence_checks.py

Drives bought together and drives in service in the same months fail together more than chance allows, so a test that
counts each drive as its own evidence is too sure of itself. Three headline results are tested again:

1. Wear-out. Each fitted model's failures by age are refitted as a power-law hazard (Poisson, age by quarter by install
   quarter), with the standard error clustered by calendar quarter and by install quarter. A model keeps its verdict if its
   exponent still differs from 1 at 5 %.
2. Brand. WDC against Toshiba again, with an interval from leaving out one drive model at a time (the jackknife), which does
   not lean on there being many models.
3. The fleet's failure rate, with an interval that takes the year, not the drive, as the unit.

Writes reports/dependence_checks.json and reports/tables/dependence_wearout.csv.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from bbrel import afr, apc

PROC = Path(os.environ.get("BBREL_DATA", "data/processed"))
TABLES, OUT = Path("reports/tables"), Path("reports/dependence_checks.json")
QUARTERS = [pd.Timestamp(x) for x in pd.date_range("2014-10-01", "2026-10-01", freq="QS")]
AGES = np.r_[0, 0.1, 0.25, 0.5, np.arange(1, 12.5, 0.5)]


def wear_out(d: pd.DataFrame, fitted: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in fitted.model:
        q = d[(d.model == m) & d.age_ok].copy()
        q["cohort"] = (q.first_date - pd.to_timedelta(q.entry_age_d, "D")).dt.to_period("Q").astype(str)
        c = afr.lexis_split(q, QUARTERS, age_edges_y=AGES, by=["cohort"])
        c = c[c.drive_years > 0]
        lo = c.age_band.astype(str).str.extract(r"\[([\d.]+), ([\d.]+)\)").astype(float)
        X = sm.add_constant(np.log(((lo[0] + lo[1]) / 2).to_numpy()))
        g = sm.GLM(c.failures.to_numpy(), X, family=sm.families.Poisson(), offset=np.log(c.drive_years.to_numpy()))
        r = {"model": m, "beta": 1 + g.fit().params[1], "p_independent": g.fit().pvalues[1], "install_quarters": c.cohort.nunique()}
        for name, key in (("p_by_quarter", c.period), ("p_by_install_quarter", c.cohort)):
            r[name] = g.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(key)[0]}).pvalues[1]
        rows.append(r)
    return pd.DataFrame(rows)


def brand(cells: pd.DataFrame) -> dict:
    ref = apc._ref_period(cells)
    f = ("failures ~ C(manufacturer, Treatment('Toshiba')) + C(cap_band, Treatment('14-16TB'))"
         f" + C(age_band, Treatment('{apc.REF_AGE}')) + C(period, Treatment('{ref}'))")
    k = "C(manufacturer, Treatment('Toshiba'))[T.WDC]"
    fit = lambda c: smf.glm(f, c, family=sm.families.Poisson(), offset=c.log_exposure).fit().params[k]  # noqa: E731
    b, models = fit(cells), sorted(cells.model.unique())
    left = np.array([fit(cells[cells.model != m]) for m in models])
    n = len(models)
    se = float(np.sqrt((n - 1) / n * ((left - left.mean()) ** 2).sum()))
    t = stats.t.ppf(0.975, n - 1)
    return {"irr": float(np.exp(b)), "lo": float(np.exp(b - t * se)), "hi": float(np.exp(b + t * se)),
            "p": float(2 * stats.t.sf(abs(b / se), n - 1)), "models": n,
            "wdc_models": int(cells[cells.manufacturer == "WDC"].model.nunique())}


def fleet() -> dict:
    y = pd.read_csv(TABLES / "afr_by_study_year.csv")
    y = y[y.study_year >= 2016]
    T, n = y.drive_days.sum(), len(y)
    r = y.failures.sum() / T
    se = np.sqrt(((y.failures - r * y.drive_days) ** 2).sum() * n / (n - 1)) / T
    t = stats.t.ppf(0.975, n - 1)
    return {"afr_pct": r * 36525, "lo": (r - t * se) * 36525, "hi": (r + t * se) * 36525, "years": n}


def main() -> None:
    d = pd.read_parquet(PROC / "drives.parquet")
    for c in ("first_date", "last_date"):
        d[c] = pd.to_datetime(d[c])
    w = wear_out(d, pd.read_csv(TABLES / "weibull_by_model.csv"))
    w.to_csv(TABLES / "dependence_wearout.csv", index=False)
    count = {k: {"wear_out": int(((w.beta > 1) & (w[k] < 0.05)).sum()), "early_failure": int(((w.beta < 1) & (w[k] < 0.05)).sum())}
             for k in ("p_independent", "p_by_quarter", "p_by_install_quarter")}
    cells = apc.model_cells(d, [pd.Timestamp(f"{y}-10-01") for y in range(2014, 2027)])
    res = {"models": len(w), "verdicts": count, "wdc_jackknife": brand(cells), "fleet_by_year": fleet()}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(w.round(4).to_string())
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

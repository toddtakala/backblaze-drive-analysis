"""Tests of competing explanations for a failure cluster, and of temperature acceleration.

April 2026 cluster (see spc.window_rate_ratio): two explanations predict different evidence.

* Proactive replacement sweep: technicians pull drives that already carry known media errors, which
  Backblaze records as failures. Swept drives should be less often *silent* (no media error before
  removal) and should carry *older* warnings than failures at other times.
* Common physical stressor, e.g. the heavy reads of a data migration: acute failures, so more silent
  failures or freshly appeared errors, and failure rates that rise where and when migrations happen.

fingerprint(): within-model logistic regressions comparing April-window failures with failures from the
rest of the study that have the same look-back (>= LOOKBACK days of history, failures from March on),
so the comparison is not biased by how much history a failure has.

migration_event_study(): datacenter x week panel, quasi-Poisson with datacenter and week fixed effects,
failures regressed on the share of the datacenter retired (silent exits) two weeks before to two weeks
after: an event study of retirement batches.

arrhenius(): failures ~ 1/(kT) + model + datacenter + age band, quasi-Poisson on drive-level exposure
cells, T = each drive's mean temperature. The coefficient on 1/(kT) is -Ea.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import beta as beta_dist

K_B = 8.617333e-5  # eV/K
LOOKBACK = 150
ASSUMED_EA = 0.7   # eV, a commonly assumed activation energy (cf. Meeker et al. 19.1.3)


def _d(s: str) -> int:
    return int(np.datetime64(s, "D").astype(np.int64))


def fingerprint(con, start: str, end: str, compare_from: str, min_window_failures: int = 10,
                compare_to: str | None = None) -> pd.DataFrame:
    """Odds ratios (window vs other failures, within drive model) for silent / RED / old-warning failures.
    The comparison failures are those from `compare_from` to `compare_to` (default: the end of the data).

    con must hold the alarms.build() temp tables (dd, limits).
    """
    f = con.execute(f"""
        SELECT serial_number, any_value(model) AS model, any_value(fail_day) AS fail_day, min(day) AS d0,
               max(crit) FILTER (WHERE day < fail_day AND day >= fail_day - {LOOKBACK}) AS max_crit,
               min(day) FILTER (WHERE crit > 0 AND day >= fail_day - {LOOKBACK}) AS first_err
        FROM dd WHERE fail_day IS NOT NULL GROUP BY 1""").df()
    lim = con.execute("SELECT model, p98 FROM limits").df()
    f = f.merge(lim, on="model", how="left")
    f = f[(f.fail_day >= _d(compare_from)) & (f.d0 <= f.fail_day - LOOKBACK)].copy()
    if compare_to is not None:
        f = f[f.fail_day <= _d(compare_to)]
    f["window"] = f.fail_day.between(_d(start), _d(end))
    f["silent"] = (f.max_crit.fillna(0) == 0).astype(int)
    f["red"] = (f.max_crit.fillna(0) > f.p98).fillna(False).astype(int)
    f["old_warning"] = ((f.fail_day - f.first_err) >= 90).fillna(False).astype(int)
    f = f[f.groupby("model").window.transform("sum") >= min_window_failures]
    rows = []
    if f.empty or f.window.all():
        return pd.DataFrame(rows)
    tests = [("silent", f, "no media error in the 150 days before failure"),
             ("red", f[f.p98.notna()], "media errors above the model's 98th percentile"),
             ("old_warning", f[f.first_err.notna()], "first media error >= 90 days before failure (warned drives)")]
    for y, g, desc in tests:
        m = smf.logit(f"{y} ~ window + C(model)", g).fit(disp=0, method="bfgs", maxiter=1000)
        b, (lo, hi) = m.params["window[T.True]"], m.conf_int().loc["window[T.True]"]
        rows.append({"measure": y, "description": desc, "share_window": g.loc[g.window, y].mean(),
                     "share_other": g.loc[~g.window, y].mean(), "odds_ratio": np.exp(b),
                     "or_lo": np.exp(lo), "or_hi": np.exp(hi), "p_value": m.pvalues["window[T.True]"],
                     "n_window": int(g.window.sum()), "n_other": int((~g.window).sum())})
    return pd.DataFrame(rows)


def migration_event_study(drive_days, drives, end: str, min_dc_days: float = 5e6) -> tuple[pd.DataFrame, dict]:
    con = duckdb.connect()
    p = con.execute(f"""
        WITH w AS (SELECT datacenter AS dc, ((date - DATE '1970-01-01')::INT + 3) // 7 AS wk,
                          count(*) AS dd, sum(failure::INT) AS f, count(DISTINCT date) AS nd
                   FROM '{drive_days}' WHERE datacenter IS NOT NULL GROUP BY 1, 2),
        x AS (SELECT datacenter AS dc, ((last_date - DATE '1970-01-01')::INT + 3) // 7 AS wk, count(*) AS exits
              FROM '{drives}' WHERE NOT event AND last_date < DATE '{end}' GROUP BY 1, 2)
        SELECT w.*, coalesce(x.exits, 0) AS exits FROM w LEFT JOIN x USING (dc, wk)
        WHERE nd = 7 ORDER BY dc, wk""").df()
    p = p[p.groupby("dc").dd.transform("sum") >= min_dc_days].copy()
    p["exit_share"] = p.exits / (p.dd / 7) * 100
    offsets = [-2, -1, 0, 1, 2]  # negative = retirements in a later week (a lead)
    names = {-2: "retirements 2 weeks later", -1: "retirements 1 week later", 0: "same week",
             1: "retirements 1 week earlier", 2: "retirements 2 weeks earlier"}
    for k in offsets:
        p[f"x_{k + 2}"] = p.groupby("dc").exit_share.shift(k)
    q = p.dropna(subset=[f"x_{k + 2}" for k in offsets])
    rhs = " + ".join(f"x_{k + 2}" for k in offsets)
    m = smf.glm(f"f ~ {rhs} + C(dc) + C(wk)", q, family=sm.families.Poisson(),
                offset=np.log(q.dd)).fit(scale="X2")
    rows = []
    for k in offsets:
        b, se = m.params[f"x_{k + 2}"], m.bse[f"x_{k + 2}"]
        rows.append({"timing": names[k], "lag_weeks": k, "rr_per_pct_retired": np.exp(b),
                     "rr_lo": np.exp(b - 1.96 * se), "rr_hi": np.exp(b + 1.96 * se), "p_value": m.pvalues[f"x_{k + 2}"]})
    big = p[p.exits >= 200].sort_values("exits", ascending=False)
    batches = [{"datacenter": r.dc, "week_start": str(np.datetime64(int(r.wk * 7 - 3), "D")), "retired": int(r.exits),
                "share_pct": round(float(r.exit_share), 2)} for r in big.itertuples()]
    return pd.DataFrame(rows), {"dispersion": float(m.scale), "dc_weeks": int(len(q)), "batches": batches}


def window_by_datacenter(drive_days, start: str, end: str, min_failures: int = 5,
                         since: str | None = None, until: str | None = None) -> pd.DataFrame:
    """Window vs rest-of-period rate ratio per datacenter, exact conditional (binomial) 95% CI. The period
    is [since, until] (default: all days with a datacenter)."""
    con = duckdb.connect()
    span = "".join([f" AND date >= DATE '{since}'" if since else "", f" AND date <= DATE '{until}'" if until else ""])
    r = con.execute(f"""
        SELECT datacenter, sum(failure::INT) FILTER (WHERE date BETWEEN DATE '{start}' AND DATE '{end}') AS f_in,
               count(*) FILTER (WHERE date BETWEEN DATE '{start}' AND DATE '{end}') AS dd_in,
               sum(failure::INT) FILTER (WHERE NOT date BETWEEN DATE '{start}' AND DATE '{end}') AS f_out,
               count(*) FILTER (WHERE NOT date BETWEEN DATE '{start}' AND DATE '{end}') AS dd_out
        FROM '{drive_days}' WHERE datacenter IS NOT NULL{span} GROUP BY 1 ORDER BY 1""").df()
    r = r[r.f_in >= min_failures].copy()
    n = r.f_in + r.f_out
    lo = beta_dist.ppf(0.025, r.f_in, n - r.f_in + 1)
    hi = beta_dist.ppf(0.975, r.f_in + 1, n - r.f_in)
    odds = lambda q: q / (1 - q) * (r.dd_out / r.dd_in)
    r["rate_ratio"] = (r.f_in / r.dd_in) / (r.f_out / r.dd_out)
    r["rr_lo"], r["rr_hi"] = odds(lo), odds(hi)
    return r


def arrhenius(drives_path, min_model_failures: int = 20) -> tuple[pd.DataFrame, dict]:
    """Within-model temperature acceleration: activation energy and adjusted rate ratios by band."""
    con = duckdb.connect()
    d = con.execute(f"""
        SELECT model, datacenter AS dc, round(mean_temp_c) AS tb, event::INT AS ev,
               (exit_age_d - entry_age_d) / 365.25 AS dy,
               least(floor((entry_age_d + exit_age_d) / 2 / 365.25), 7) AS ageb
        FROM '{drives_path}' WHERE mean_temp_c BETWEEN 10 AND 70 AND datacenter IS NOT NULL""").df()
    cells = d.groupby(["model", "dc", "ageb", "tb"], as_index=False).agg(f=("ev", "sum"), dy=("dy", "sum"))
    cells = cells[(cells.dy > 0) & (cells.groupby("model").f.transform("sum") >= min_model_failures)].copy()
    cells["x"] = 1 / (K_B * (cells.tb + 273.15))
    off = np.log(cells.dy)
    adj = smf.glm("f ~ x + C(model) + C(dc) + C(ageb)", cells, family=sm.families.Poisson(), offset=off).fit(scale="X2")
    raw = smf.glm("f ~ x", cells, family=sm.families.Poisson(), offset=off).fit(scale="X2")
    edges = [0, 25, 30, 35, 40, 45, 80]
    cells["band"] = pd.cut(cells.tb, edges, right=False).astype(str)
    ref = "[30, 35)"
    bm = smf.glm(f"f ~ C(band, Treatment('{ref}')) + C(model) + C(dc) + C(ageb)", cells,
                 family=sm.families.Poisson(), offset=off).fit(scale="X2")
    rows = []
    agg = cells.groupby("band")[["f", "dy"]].sum()
    for band in agg.index:
        term = f"C(band, Treatment('{ref}'))[T.{band}]"
        b, se = (bm.params[term], bm.bse[term]) if term in bm.params else (0.0, 0.0)
        rows.append({"band": band, "failures": int(agg.loc[band, "f"]), "drive_years": float(agg.loc[band, "dy"]),
                     "raw_afr_pct": 100 * agg.loc[band, "f"] / agg.loc[band, "dy"],
                     "adj_rate_ratio": np.exp(b), "rr_lo": np.exp(b - 1.96 * se), "rr_hi": np.exp(b + 1.96 * se),
                     "p_value": float(bm.pvalues[term]) if term in bm.params else np.nan})
    bands = pd.DataFrame(rows)
    bands["lo_edge"] = bands.band.str.extract(r"\[(\d+)").astype(float)
    bands = bands.sort_values("lo_edge").drop(columns="lo_edge").reset_index(drop=True)

    def af(ea, t1=30.0, t2=40.0):
        return float(np.exp(ea / K_B * (1 / (t1 + 273.15) - 1 / (t2 + 273.15))))

    ea, se = -adj.params["x"], adj.bse["x"]
    info = {"ea_ev": float(ea), "ea_lo": float(ea - 1.96 * se), "ea_hi": float(ea + 1.96 * se),
            "p_value": float(adj.pvalues["x"]), "dispersion": float(adj.scale),
            "ea_unadjusted": float(-raw.params["x"]),
            "ea_unadjusted_lo": float(-raw.params["x"] - 1.96 * raw.bse["x"]),
            "ea_unadjusted_hi": float(-raw.params["x"] + 1.96 * raw.bse["x"]),
            "af_30_to_40": af(ea), "af_30_to_40_upper": af(ea + 1.96 * se),
            "assumed_ea": ASSUMED_EA, "af_30_to_40_assumed": af(ASSUMED_EA),
            "temp_p01": float(d.tb.quantile(0.01)), "temp_p99": float(d.tb.quantile(0.99)), "cells": int(len(cells)),
            # datacenter is an adjustment term, so only drives with one are used: in the full history, drives
            # still in service when the column starts (2023-07), each with its whole-life exposure
            "sample": "drives with a datacenter", "drives": int(len(d)), "failures": int(d.ev.sum())}
    # U-shape check: field studies report that both cold and hot drives fail more. Add a quadratic term
    # in temperature (centered at 35 C) under the same adjustment; curvature > 0 with p < 0.05 = U-shape.
    cells["tc"] = cells.tb - 35.0
    quad = smf.glm("f ~ tc + I(tc ** 2) + C(model) + C(dc) + C(ageb)", cells,
                   family=sm.families.Poisson(), offset=off).fit(scale="X2")
    c2, s2 = quad.params["I(tc ** 2)"], quad.bse["I(tc ** 2)"]
    c1 = quad.params["tc"]
    cold = bands[bands.band == "[0, 25)"].iloc[0]
    info.update({"quad_coef": float(c2), "quad_lo": float(c2 - 1.96 * s2), "quad_hi": float(c2 + 1.96 * s2),
                 "quad_p": float(quad.pvalues["I(tc ** 2)"]),
                 "quad_vertex_c": float(35 - c1 / (2 * c2)) if c2 != 0 else np.nan,
                 # implied rate ratio at 22 C and 45 C (the fleet's p1-p99) relative to 35 C
                 "quad_rr_22": float(np.exp(c1 * -13 + c2 * 169)), "quad_rr_45": float(np.exp(c1 * 10 + c2 * 100)),
                 "cold_band_rr": float(cold.adj_rate_ratio), "cold_band_lo": float(cold.rr_lo),
                 "cold_band_hi": float(cold.rr_hi), "cold_band_p": float(cold.p_value),
                 "cold_band_failures": int(cold.failures)})
    return bands, info

"""Does one life model shared by all drive models forecast better than today's separate ones? (method: bbrel.hierarchical)

    PYTHONPATH=src python scripts/hierarchical_study.py --recover    # made-up fleets: does it find known answers? (1 min)
    PYTHONPATH=src python scripts/hierarchical_study.py              # the rolling backtest and today's life models (2 min)
    PYTHONPATH=src python scripts/hierarchical_study.py --figure

The test was fixed before any result was seen. It is the one the current forecast has already been through: at every
half-year from April 2018 the data are frozen, failures are forecast 6 and 12 months ahead, and each method is scored by
its weighted absolute error across drive models (live.wape). The 17 six-month horizons don't overlap, so:

  * the shared model should replace the current life models if its error is lower at 13 or more of the 17 (a sign test's
    5% level);
  * it beats "last quarter's rate", the simple rule the current forecast loses to, by the same count.

12-month results, interval coverage, and the error on models with few failures are reported and don't decide anything.
Nothing here changes a frozen forecast in predictions/.

Writes <reports>/hierarchical.json, <reports>/tables/hierarchical_{backtest,by_model,life_models,recovery}.csv, figure 81.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from bbrel import forecast, hierarchical as h, live, oos
from bbrel.paths import DATA, REPORTS, TABLES

ORIGINS = [str(d.date()) for d in pd.date_range("2018-04-01", "2026-04-01", freq="6MS")]
HORIZONS = (6, 12)
NEED = 13
FEW = 20                  # failures below which today's method uses a constant rate
JOBS = int(os.environ.get("BBREL_JOBS", 6))


def one_origin(origin: str) -> tuple[list[dict], dict]:
    drives = forecast.load_drives(DATA / "drives.parquet")
    tc = str((pd.Timestamp(origin) - pd.Timedelta(1, "D")).date())
    t0, last = forecast.day(tc), int(drives.last_day.max())
    hist = forecast.as_of(drives, t0)
    draws = 1500
    while True:                                      # longer chains until they agree, whatever the forecasts say
        shared, post = h.life_models(hist, seed=1, draws=draws, warmup=draws)
        checks = [h.diagnose(q) for q in (post.a, post.c, post.fleet)]
        rhat, ess = max(r.max() for r, _ in checks), min(e.min() for _, e in checks)
        if (rhat < 1.02 and ess > 400) or draws >= 48000:
            break
        draws *= 2
    phi = forecast.dispersion(DATA / "daily_counts.parquet", str(np.datetime64(t0 - 364, "D")), tc)
    rows = []
    for months in HORIZONS:
        end = forecast.horizon_end(origin, months)
        if forecast.day(end) > last:
            continue
        actual = oos.frozen_fleet_failures(drives, t0, forecast.day(end))
        for method, life in (("current", forecast.fit_life_models(hist)), ("shared", shared)):
            tab, total = forecast.forecast(drives, tc, end, False, models=life, phi=phi)
            tab["actual"] = tab.model.map(actual).fillna(0).astype(int)
            tab["failures_so_far"] = tab.model.map({m: v.failures for m, v in life.items()})
            tab = tab.assign(origin=origin, horizon_months=months, method=method, fleet_expected=total["expected"],
                             fleet_lo=total["pi_disp_lo"], fleet_hi=total["pi_disp_hi"])
            rows += tab.to_dict("records")
    return rows, {"origin": origin, "models": len(post.models), "max_rhat": float(rhat), "min_ess": float(ess), "draws": draws, "accept": post.accept}


def backtest() -> None:
    with ProcessPoolExecutor(JOBS) as ex:
        got = list(ex.map(one_origin, ORIGINS))
    t = pd.DataFrame([r for rows, _ in got for r in rows])
    diag = pd.DataFrame([d for _, d in got])
    drives = forecast.load_drives(DATA / "drives.parquet")
    keep = ["origin", "horizon_months", "method", "model", "drives", "failures_so_far", "life_model", "beta", "expected", "pi_disp_lo", "pi_disp_hi", "actual"]
    t[keep].to_csv(TABLES / "hierarchical_by_model.csv", index=False)
    rows = []
    for (o, months), g in t.groupby(["origin", "horizon_months"]):
        w = g.pivot(index="model", columns="method", values="expected")
        w["actual"] = g.groupby("model").actual.first()
        tc = str((pd.Timestamp(o) - pd.Timedelta(1, "D")).date())
        b = live.baselines(drives, tc, forecast.horizon_end(o, months), models=w.index).set_index("model")
        w["last_quarter"], w["last_year"] = b.last_quarter, b.last_year
        so_far = g.groupby("model").failures_so_far.first()
        few = w[so_far.reindex(w.index) < FEW]
        row = {"origin": o, "horizon_months": months, "models": len(w), "actual": int(w.actual.sum())}
        for m in ("shared", "current", "last_quarter", "last_year"):
            x = w[w[m].notna()]
            row |= {f"{m}_wape": live.wape(x.actual, x[m]), f"{m}_expected": float(x[m].sum()),
                    f"{m}_few_abs_error": float((few.actual - few[m]).abs().sum())}
        row |= {"few_models": len(few), "few_actual": int(few.actual.sum())}
        for m, x in g.groupby("method"):
            row |= {f"{m}_fleet_inside": bool(x.fleet_lo.iloc[0] <= x.actual.sum() <= x.fleet_hi.iloc[0]),
                    f"{m}_model_coverage": float(x.actual.between(x.pi_disp_lo, x.pi_disp_hi).mean())}
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(TABLES / "hierarchical_backtest.csv", index=False)
    res = {"rule": f"replace the current life models if better at {NEED} or more of {len(ORIGINS)} six-month origins",
           "sampler": {"max_rhat": float(diag.max_rhat.max()), "min_ess": float(diag.min_ess.min()), "longest_run": int(diag.draws.max())}}
    for months, g in s.groupby("horizon_months"):
        r = {"origins": len(g)}
        for other in ("current", "last_quarter", "last_year"):
            wins = int((g.shared_wape < g[f"{other}_wape"]).sum())
            r[f"better_than_{other}"] = wins
            r[f"sign_test_p_vs_{other}"] = float(stats.binomtest(wins, len(g)).pvalue)
        r |= {f"median_wape_{m}": float(g[f"{m}_wape"].median()) for m in ("shared", "current", "last_quarter", "last_year")}
        r |= {f"pooled_wape_{m}": float((g[f"{m}_wape"] * g.actual).sum() / g.actual.sum()) for m in ("shared", "current", "last_quarter", "last_year")}
        r |= {f"fleet_coverage_{m}": float(g[f"{m}_fleet_inside"].mean()) for m in ("shared", "current")}
        r |= {f"model_coverage_{m}": float(g[f"{m}_model_coverage"].mean()) for m in ("shared", "current")}
        r |= {f"few_failure_models_error_{m}": float(g[f"{m}_few_abs_error"].sum() / g.few_actual.sum()) for m in ("shared", "current", "last_quarter", "last_year")}
        r["few_failure_models_failures"] = int(g.few_actual.sum())
        res[f"{months}_months"] = r
    six = res["6_months"]
    res["replaces_current"] = six["better_than_current"] >= NEED
    res["beats_last_quarter"] = six["better_than_last_quarter"] >= NEED
    # today's fleet
    life, post = h.life_models(drives, seed=1, draws=3000)
    own = forecast.fit_life_models(drives)
    rows = []
    for m in post.models:
        p = post.flat(m)
        q = np.quantile(p, [0.05, 0.5, 0.95], axis=0)
        rows.append({"model": m, "failures": life[m].failures, "drive_years": life[m].drive_years, "today": own[m].kind, "own_shape": own[m].beta,
                     "shape": q[1, 0], "shape_lo": q[0, 0], "shape_hi": q[2, 0], "p_wears_out": float((p[:, 0] > 1).mean()),
                     "fail_by_5y_pct": float(100 * np.median(-np.expm1(-(5 / p[:, 1]) ** p[:, 0]))),
                     "fail_by_5y_lo": float(100 * np.quantile(-np.expm1(-(5 / p[:, 1]) ** p[:, 0]), 0.05)),
                     "fail_by_5y_hi": float(100 * np.quantile(-np.expm1(-(5 / p[:, 1]) ** p[:, 0]), 0.95))})
    lm = pd.DataFrame(rows).sort_values("failures", ascending=False)
    lm.to_csv(TABLES / "hierarchical_life_models.csv", index=False)
    f = post.fleet.reshape(-1, 4)
    res["fleet"] = {"typical_shape": [float(v) for v in np.quantile(np.exp(f[:, 0]), [0.5, 0.05, 0.95])],
                    "sd_log_shape": float(np.median(f[:, 2])), "sd_log_level": float(np.median(f[:, 3])),
                    "models": len(lm), "models_with_own_weibull_today": int((lm.today == "weibull").sum()),
                    "surely_wear_out": int((lm.p_wears_out > 0.95).sum()), "surely_early_failures": int((lm.p_wears_out < 0.05).sum()),
                    "max_rhat": float(max(h.diagnose(q)[0].max() for q in (post.a, post.c, post.fleet)))}
    (REPORTS / "hierarchical.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    print(s[["origin", "horizon_months", "actual", "shared_wape", "current_wape", "last_quarter_wape", "last_year_wape"]].round(3).to_string())
    figure()


def one_recovery(seed: int) -> dict:
    sys.path.insert(0, "tests")
    from test_hierarchical import fleet
    rng = np.random.default_rng(1000 + seed)
    sizes = np.r_[np.full(8, 8000), np.full(8, 1000), np.full(14, 60)]
    e, x, d, m, truth = fleet(rng, sizes)
    p = h.fit(e, x, d, m, draws=700, warmup=900, seed=seed)
    out = {"seed": seed, "rhat": float(max(h.diagnose(q)[0].max() for q in (p.a, p.c, p.fleet)))}
    for name, ks in (("large", range(8)), ("medium", range(8, 16)), ("small", range(16, 30))):
        got = []
        for k in ks:
            v = p.flat(f"M{k:02d}")
            sh, eta = truth[f"M{k:02d}"]
            by5 = 1 - np.exp(-(5 / v[:, 1]) ** v[:, 0])
            true5 = 1 - np.exp(-(5 / eta) ** sh)
            got.append((np.quantile(v[:, 0], 0.05) < sh < np.quantile(v[:, 0], 0.95), np.quantile(by5, 0.05) < true5 < np.quantile(by5, 0.95)))
        out[f"{name}_shape"], out[f"{name}_fail_by_5y"] = np.mean(got, 0)
    return out


def recover(n: int) -> None:
    with ProcessPoolExecutor(JOBS) as ex:
        r = pd.DataFrame(ex.map(one_recovery, range(n)))
    r.to_csv(TABLES / "hierarchical_recovery.csv", index=False)
    print(f"{n} made-up fleets; share of true values inside the 90% interval:")
    print(r.drop(columns=["seed", "rhat"]).mean().round(3).to_string(), f"\nworst R-hat {r.rhat.max():.3f}, median {r.rhat.median():.3f}")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    s, lm = pd.read_csv(TABLES / "hierarchical_backtest.csv"), pd.read_csv(TABLES / "hierarchical_life_models.csv")
    g = s[s.horizon_months == 6]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.4), width_ratios=[1.1, 1])
    x = pd.to_datetime(g.origin)
    for m, color, label in (("last_quarter", NEUTRAL, "last quarter's rate"), ("current", SERIES[1], "current life models"), ("shared", SERIES[0], "shared life model")):
        a.plot(x, 100 * g[f"{m}_wape"], "o-", ms=4, color=color, label=label)
    a.set(ylabel="Error across drive models (%), six months ahead", ylim=(0, None))
    n = int((g.shared_wape < g.current_wape).sum())
    q = int((g.shared_wape < g.last_quarter_wape).sum())
    a.set_title(f"The shared model beats the current one at {n} of {len(g)}\nhalf-years, and last quarter's rate at {q}")
    a.legend()
    lm = lm.sort_values("shape").reset_index(drop=True)
    few = lm.failures < FEW
    for k, color, label in ((~few, SERIES[0], f"{FEW} failures or more"), (few, SERIES[1], f"under {FEW} failures")):
        b.hlines(lm.index[k], lm.shape_lo[k], lm.shape_hi[k], color=color, lw=1.6)
        b.scatter(lm["shape"][k], lm.index[k], color=color, s=16, zorder=3, label=label)
    b.axvline(1, color=TEXT_2, lw=1, ls="--")
    b.set_yticks(lm.index, lm.model, fontsize=6)
    b.set_xscale("log")
    plain_log_ticks(b, [0.5, 1, 2, 4])
    b.set_xlabel("Weibull shape: above 1 the drives wear out (90% interval)")
    b.set_title(f"All {len(lm)} models now have a life model")
    b.legend(fontsize=9, loc="lower right")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "81_shared_life_model")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recover", type=int, nargs="?", const=40)
    ap.add_argument("--figure", action="store_true")
    a_ = ap.parse_args()
    recover(a_.recover) if a_.recover else figure() if a_.figure else backtest()

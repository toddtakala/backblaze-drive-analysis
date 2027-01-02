"""Is the SMART alarm's catch drifting? The FMEA's monitoring ratings, year by year.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/alarm_drift.py
    PYTHONPATH=src python scripts/alarm_drift.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/alarm_drift.py --figure

The FMEA rates monitoring from the share of failures the alarm policy (pending or offline-uncorrectable sectors,
Seagate's reported-uncorrectable, or reallocation growing within 7 days; bbrel.alarms) flags at least 7 days
before the failure, pooled over 2015-26. A pooled rate can hide drift. This scores the same rule on the failures
of each study year (failures in the first 90 days of the data are left out, as in bbrel.cm_efficacy), overall,
for failures with a media-error precursor and without one, and by model, and asks:

* whether the catch is falling within models (a logistic regression of caught on study year, as a linear trend,
  and the model, from 2019-20 on), or only because the mix of models and failure modes moved;
* how the change splits between the share of failures with no precursor (which no SMART rule can catch) and the
  catch of those with one: catch = (1 - silent) x catch_with_precursor + silent x catch_without;
* what FMEA monitoring rating each year's catch would give, for the fleet and for the rows D1, D2 and D5
  (ST24000NM002H).

Writes reports/alarm_drift.json and reports/tables/alarm_drift_*.csv; figure 75.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from bbrel import alarms, cm_efficacy, fmea, timeline
from bbrel.paths import DATA as PROC

TABLES = Path("reports/tables")
OUT = Path("reports/alarm_drift.json")
LEAD = 7
FIRST_YEAR = 2017
TREND_FROM = 2019
MIN_MODEL_YEAR = 40
WATCH = "ST24000NM002H"


def load() -> pd.DataFrame:
    con = alarms.connect()
    alarms.build_policy(con, PROC / "drive_days.parquet", PROC / "drives.parquet")
    drv, _ = cm_efficacy.summarize_drives(con)
    con.close()
    d0 = int(drv.first_day.min())
    f = cm_efficacy.failures(drv, d0)
    meta = pd.read_parquet(PROC / "drives.parquet", columns=["serial_number", "exit_age_d", "age_ok"])
    f = f.merge(meta, on="serial_number")
    f["caught_ftti"] = f.first_alarm.notna() & (f.first_alarm <= f.fail_day - LEAD)
    f["sy"] = timeline.study_year(pd.Series(f.fail_day.astype("int64").to_numpy().astype("datetime64[D]"))).to_numpy()
    return f


def rate(s: pd.DataFrame) -> dict:
    k, n = int(s.caught_ftti.sum()), int(len(s))
    lo, hi = cm_efficacy.wilson(k, n) if n else (np.nan, np.nan)
    return {"failures": n, "caught": k, "catch": k / n if n else np.nan, "lo": float(lo), "hi": float(hi)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    f = load()
    f = f[f.sy >= FIRST_YEAR]
    print(f"{len(f):,} scorable failures", flush=True)
    rows = []
    for y, s in f.groupby("sy"):
        r = {"sy": int(y), "label": timeline.label(int(y)), **rate(s), "silent_share": float(s.silent.mean())}
        for tag, m in (("precursor", ~s.silent), ("no_precursor", s.silent), ("watch", s.model == WATCH)):
            q = rate(s[m])
            r.update({f"{tag}_failures": q["failures"], f"{tag}_catch": q["catch"], f"{tag}_lo": q["lo"],
                      f"{tag}_hi": q["hi"]})
        r["M_fleet"] = fmea.monitoring_rating(r["catch"])
        r["M_D1"] = fmea.monitoring_rating(r["precursor_catch"])
        r["M_D2"] = fmea.monitoring_rating(r["no_precursor_catch"])
        r["M_D5"] = fmea.monitoring_rating(r["watch_catch"]) if r["watch_failures"] >= 20 else None
        rows.append(r)
    yt = pd.DataFrame(rows)
    print(yt.round(3).to_string(), flush=True)

    # by model and year
    bm = (f.groupby(["model", "sy"]).apply(lambda s: pd.Series(rate(s)), include_groups=False).reset_index())
    bm = bm[bm.failures >= MIN_MODEL_YEAR]
    keep = bm.groupby("model").sy.nunique()
    bm = bm[bm.model.isin(keep[keep >= 3].index)]

    # within-model trend, and with the failure mode held too
    g = f[f.sy >= TREND_FROM].copy()
    size = g.model.value_counts()
    g["level"] = np.where(g.model.map(size) >= 100, g.model, "other")
    trend = {}
    for name, extra in (("within_model", []), ("within_model_and_mode", ["silent"])):
        X = pd.get_dummies(g[["level"]], drop_first=True, dtype=float)
        X["year"] = g.sy - TREND_FROM
        for c in extra:
            X[c] = g[c].astype(float)
        X = sm.add_constant(X)
        res = sm.GLM(g.caught_ftti.astype(float), X, family=sm.families.Binomial()).fit()
        ci = res.conf_int().loc["year"]
        trend[name] = {"or_per_year": float(np.exp(res.params["year"])), "lo": float(np.exp(ci.iloc[0])),
                       "hi": float(np.exp(ci.iloc[1])), "p": float(res.pvalues["year"])}
    raw = sm.GLM(g.caught_ftti.astype(float), sm.add_constant((g.sy - TREND_FROM).rename("year")),
                 family=sm.families.Binomial()).fit()
    ci = raw.conf_int().loc["year"]
    trend["raw"] = {"or_per_year": float(np.exp(raw.params["year"])), "lo": float(np.exp(ci.iloc[0])),
                    "hi": float(np.exp(ci.iloc[1])), "p": float(raw.pvalues["year"])}
    print(trend, flush=True)

    # split of the change between the first full year of the trend and the last
    a, b = yt[yt.sy == TREND_FROM].iloc[0], yt.iloc[-1]
    mix = (b.silent_share - a.silent_share) * (a.no_precursor_catch - a.precursor_catch)
    within = (1 - b.silent_share) * (b.precursor_catch - a.precursor_catch) + \
        b.silent_share * (b.no_precursor_catch - a.no_precursor_catch)
    split = {"from": a.label, "to": b.label, "change": float(b["catch"] - a["catch"]), "from_silent_share": float(mix),
             "from_catch_within_mode": float(within)}
    print(split, flush=True)

    TABLES.mkdir(exist_ok=True)
    yt.to_csv(TABLES / "alarm_drift_by_year.csv", index=False)
    bm.to_csv(TABLES / "alarm_drift_by_model_year.csv", index=False)
    res = {"lead_d": LEAD, "failures": int(len(f)), "by_year": yt.replace({np.nan: None}).to_dict(orient="records"),
           "by_model_year": bm.to_dict(orient="records"), "trend_from": timeline.label(TREND_FROM), "trend": trend,
           "split": split, "watch": WATCH}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    r = json.loads(OUT.read_text())
    yt = pd.DataFrame(r["by_year"])
    bm = pd.DataFrame(r["by_model_year"])
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    x = yt.sy.to_numpy()
    lab = [timeline.label(int(v)) for v in x]

    a = ax[0]
    for key, name, col in (("precursor", "with a media-error precursor (D1)", SERIES[0]), ("", "all failures", NEUTRAL),
                           ("no_precursor", "with no precursor (D2)", SERIES[7])):
        c = yt[f"{key}_catch" if key else "catch"]
        lo, hi = yt[f"{key}_lo" if key else "lo"], yt[f"{key}_hi" if key else "hi"]
        a.plot(x, 100 * c, color=col, lw=2, marker="o", label=name)
        a.fill_between(x, 100 * lo, 100 * hi, color=col, alpha=0.15, lw=0)
    a.bar(x, 100 * yt.silent_share, color=SERIES[7], alpha=0.25, width=0.6, label="share with no precursor")
    a.set_xticks(x, lab, rotation=35, fontsize=8)
    a.set(ylabel="% of the year's failures alarmed ≥ 7 days ahead", ylim=(0, 100),
          title="Catch in time, by the year of the failure")
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    a = ax[1]
    top = bm.groupby("model").failures.sum().sort_values(ascending=False).head(7).index
    for i, m in enumerate(top):
        s = bm[bm.model == m].sort_values("sy")
        col = SERIES[3] if m == r["watch"] else SERIES[[0, 1, 2, 4, 5, 6, 7][i % 7]]
        a.plot(s.sy, 100 * s["catch"], marker="o", ms=4, lw=2.4 if m == r["watch"] else 1.4, color=col, label=m)
    a.set_xticks(x, lab, rotation=35, fontsize=8)
    a.set(ylabel="%", ylim=(0, 100), title=f"By model, years with {MIN_MODEL_YEAR}+ failures\nthe seven models with the most failures")
    a.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

    a = ax[2]
    t = r["trend"]
    names = [("raw", "all failures"), ("within_model", "within model"), ("within_model_and_mode", "within model\nand mode")]
    for i, (k, n) in enumerate(names):
        v = t[k]
        a.errorbar(v["or_per_year"], i, xerr=[[v["or_per_year"] - v["lo"]], [v["hi"] - v["or_per_year"]]], fmt="o",
                   color=SERIES[0], capsize=4)
        a.text(v["hi"] + 0.01, i, f"{v['or_per_year']:.2f}", va="center", fontsize=9)
    a.axvline(1, color=TEXT_2, lw=1, ls="--")
    a.set_yticks(range(len(names)), [n for _, n in names])
    a.invert_yaxis()
    a.set(xlabel="odds ratio of catch in time, per year", title=f"Trend since {r['trend_from']}")
    fig.tight_layout()
    save(fig, "75_alarm_drift")


if __name__ == "__main__":
    main()

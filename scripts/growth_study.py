"""Reliability growth: does a drive model fail less, at the same age, as time goes on? (method and limits: bbrel.growth)

    PYTHONPATH=src python scripts/growth_study.py             # about a minute
    PYTHONPATH=src python scripts/growth_study.py --figure

Writes <reports>/growth.json, <reports>/tables/growth_by_model.csv, growth_curves.csv and figure 80.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bbrel import forecast, growth
from bbrel.paths import DATA, REPORTS, TABLES


def pooled(t: pd.DataFrame) -> dict:
    """The usual drift across the models that allow one (random effects, DerSimonian-Laird on the log ratio)."""
    x = t[t.enough_spread]
    y = np.log(x.drift).to_numpy()
    se = ((np.log(x.drift_hi) - np.log(x.drift_lo)) / 2 / np.array([growth.stats.t.ppf(0.975, n - 1) for n in x.install_months])).to_numpy()
    w = 1 / se ** 2
    q = float((w * (y - (w * y).sum() / w.sum()) ** 2).sum())
    tau2 = max(0.0, (q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (se ** 2 + tau2)
    m, s = (w * y).sum() / w.sum(), w.sum() ** -0.5 * growth.stats.t.ppf(0.975, len(y) - 1)
    return {"models": int(len(y)), "ratio": float(np.exp(m)), "lo": float(np.exp(m - s)), "hi": float(np.exp(m + s)), "tau2": float(tau2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    d = forecast.load_drives(DATA / "drives.parquet")
    t, c = growth.by_model(d)
    t.to_csv(TABLES / "growth_by_model.csv", index=False)
    q = c[c.model.isin(t.model)].groupby(["model", "q"])[["failures", "years", "expected"]].sum().reset_index()
    q.to_csv(TABLES / "growth_curves.csv", index=False)
    s = t[t.enough_spread]
    res = {"models_with_failures": int(len(t)), "min_failures": growth.MIN_FAILURES, "min_install_spread_y": growth.MIN_SPREAD_Y,
           "models_with_a_verdict": int(len(s)), "verdicts": t.verdict.value_counts().to_dict(),
           "median_interval_factor": float((s.drift_hi / s.drift_lo).pow(0.5).median()),
           "pooled": pooled(t), "pooled_without_calendar_direction": int((s.drift_without_calendar > 1).sum()),
           "crow_amsaa_drive_years_says_worse": int((t.beta_drive_years_lo > 1).sum()),
           "crow_amsaa_drive_years_says_better": int((t.beta_drive_years_hi < 1).sum()),
           "crow_amsaa_age_adjusted_says_worse": int((t.beta_age_adjusted_lo > 1).sum()),
           "crow_amsaa_age_adjusted_says_better": int((t.beta_age_adjusted_hi < 1).sum())}
    (REPORTS / "growth.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    print(t.round(3).to_string())
    figure()


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    t, q = pd.read_csv(TABLES / "growth_by_model.csv"), pd.read_csv(TABLES / "growth_curves.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.6), width_ratios=[1, 1.15])
    # left: one model on both clocks
    m = t.failures.idxmax()
    name = t.model[m]
    g = q[q.model == name]
    for col, color, label, beta in (("years", SERIES[1], "drive-years", t.beta_drive_years[m]), ("expected", SERIES[0], "failures expected at that age", t.beta_age_adjusted[m])):
        x = np.r_[0, g[col].cumsum() / g[col].sum()]
        a.plot(x, np.r_[0, g.failures.cumsum()], "o-", ms=3, color=color, label=f"clock: {label} (β = {beta:.2f})")
    a.plot([0, 1], [0, g.failures.sum()], "--", lw=1, color=NEUTRAL, label="no change (β = 1)")
    a.set(xlabel="Share of the clock elapsed", ylabel="Failures so far")
    a.set_title(f"{name}: aging looks like decline\nuntil the clock allows for it")
    a.legend(fontsize=9)
    # right: drift per model
    s = t[t.enough_spread].sort_values("drift", ascending=False).reset_index(drop=True)
    colors = s.verdict.map({"improving": SERIES[2], "getting worse": SERIES[7]}).fillna(NEUTRAL)
    b.hlines(s.index, s.drift_lo, s.drift_hi, color=colors, lw=2)
    b.scatter(s.drift, s.index, color=colors, s=28, zorder=3)
    b.axvline(1, color=TEXT_2, lw=1, ls="--")
    b.set_yticks(s.index, s.model, fontsize=8)
    b.set_xscale("log")
    b.set_xlim(0.2, 8)
    plain_log_ticks(b, [0.25, 0.5, 1, 2, 4])
    b.set_xlabel("Failure rate one year later, at the same age (95% interval; cut at the edges)")
    k = int((s.verdict != "no clear change").sum())
    b.set_title(f"{k} of {len(s)} models clearly changed" if k else f"None of {len(s)} models clearly changed")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "80_reliability_growth")


if __name__ == "__main__":
    main()

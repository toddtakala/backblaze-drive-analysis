"""Sequence models against the one-day model at exactly matched alarm rates.

    conda activate bbrel
    PYTHONPATH=src python scripts/sequence_matched.py              # tables and json
    PYTHONPATH=src python scripts/sequence_matched.py --figure     # figure 58 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/sequence_matched.py --figure

The sequence study sets each model's alarm threshold from its own training data, so on the test year the models
flag slightly different shares of drive-days (0.59-0.76%). Here every model's threshold is instead set on the test
year to flag the same weighted share of drive-days, and the failing drives each catches before its failure day are
compared at that share. Reads the saved test scores (data/sequences/y<year>/test_scores*.parquet), so nothing is
retrained. Setting the threshold on the test year is fine for the comparison, since every model gets the same
rate, but it is not an operating rule. Intervals resample failing drives with the thresholds held fixed.
Writes reports/tables/sequence_matched_{curve,rates}.csv and reports/sequence_matched.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bbrel.paths import REPORTS, TABLES

RUNS = [(2022, ""), (2023, ""), (2024, ""), (2025, ""), (2025, "e16")]
RATES = [0.0025, 0.005, 0.0065, 0.01, 0.02]      # matched flag rates; 0.65% is about where the study's rule lands
CURVE = np.geomspace(0.0005, 0.05, 61)
REPS = 2000


def load(year: int, tag: str) -> tuple[pd.DataFrame, list[str]]:
    d = Path(f"data/sequences/y{year}")
    s = pd.read_parquet(d / "samples.parquet", columns=["serial_number", "date", "label", "fail_date"])
    t = pd.read_parquet(d / (f"test_scores_{tag}.parquet" if tag else "test_scores.parquet"))
    te = s[pd.to_datetime(s.date) >= pd.Timestamp(f"{year}-10-01")].reset_index(drop=True)
    assert len(te) == len(t) and (te.serial_number.to_numpy() == t.serial_number.to_numpy()).all()
    t["lead"] = (pd.to_datetime(te.fail_date) - pd.to_datetime(te.date)).dt.days.to_numpy()
    models = [c for c in t.columns if c == "logistic" or c.startswith(("gru", "transformer"))]
    return t, models


def thresholds(score: np.ndarray, w: np.ndarray, rates) -> np.ndarray:
    """Score above which the given weighted share of test drive-days lies."""
    o = np.argsort(-score)
    cw = np.cumsum(w[o]) / w.sum()
    return score[o][np.minimum(np.searchsorted(cw, rates), len(o) - 1)]


def run(year: int, tag: str, rng) -> tuple[list[dict], list[dict], dict]:
    t, models = load(year, tag)
    y, w = t.label.to_numpy(bool), t.weight.to_numpy(float)
    pre = y & (t.lead.to_numpy() > 0)
    future = ~(y & (t.lead.to_numpy() == 0))
    # each failing drive's highest score before its failure day: it is caught at a threshold below that
    best = t[pre].groupby("serial_number")[models].max()
    n = len(best)
    curve, rows, diffs = [], [], {}
    th = {m: thresholds(t[m].to_numpy(), w, CURVE) for m in models}
    for m in models:
        caught = (best[m].to_numpy()[:, None] >= th[m][None, :]).mean(0)
        curve += [{"year": year, "tag": tag, "model": m, "flag_rate": r, "caught": c} for r, c in zip(CURVE, caught)]
    thr = {m: thresholds(t[m].to_numpy(), w, RATES) for m in models}
    idx = rng.integers(0, n, (REPS, n))
    for j, r in enumerate(RATES):
        hit = {m: best[m].to_numpy() >= thr[m][j] for m in models}
        for m in models:
            sc = t[m].to_numpy()
            f = (sc >= thr[m][j])[future]
            yf, wf = y[future], w[future]
            row = {"year": year, "tag": tag, "model": m, "flag_rate": r, "drives": n,
                   "caught": float(hit[m].mean()), "caught_n": int(hit[m].sum()),
                   "alarm_recall_without_failure_day": float(f[yf].mean()),
                   "alarm_precision_without_failure_day": float(wf[f & yf].sum() / wf[f].sum())}
            if m != "logistic":
                d = hit[m].astype(float) - hit["logistic"]
                b = d[idx].mean(1)
                row |= {"minus_logistic": float(d.mean()), "lo": float(np.percentile(b, 2.5)),
                        "hi": float(np.percentile(b, 97.5)), "network_only": int((hit[m] & ~hit["logistic"]).sum()),
                        "logistic_only": int((~hit[m] & hit["logistic"]).sum())}
            rows.append(row)
    return curve, rows, {"test_rows": len(t), "failing_drives": n}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--figure", action="store_true")
    a = p.parse_args()
    if a.figure:
        return figure()
    rng = np.random.default_rng(0)
    curve, rows, meta = [], [], {}
    for year, tag in RUNS:
        c, r, m = run(year, tag, rng)
        curve += c
        rows += r
        meta[f"{year}{'_' + tag if tag else ''}"] = m
        print(year, tag, m, flush=True)
    rates = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve).to_csv(TABLES / "sequence_matched_curve.csv", index=False)
    rates.to_csv(TABLES / "sequence_matched_rates.csv", index=False)
    (REPORTS / "sequence_matched.json").write_text(json.dumps({"runs": meta, "rates": RATES, "reps": REPS,
                                                               "results": rows}, indent=1) + "\n")
    show = rates[rates.flag_rate.isin([0.005, 0.0065, 0.01])]
    print(show[["year", "tag", "model", "flag_rate", "caught", "minus_logistic", "lo", "hi",
                "alarm_precision_without_failure_day"]].round(4).to_string(index=False))


def figure() -> None:
    """58: failing drives caught against the share of drive-days flagged, each test year."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    cu = pd.read_csv(TABLES / "sequence_matched_curve.csv").fillna({"tag": ""})
    ra = pd.read_csv(TABLES / "sequence_matched_rates.csv").fillna({"tag": ""})
    cu, ra = cu[cu.tag == ""], ra[ra.tag == ""]
    style = {"logistic": (NEUTRAL, "-", "Logistic (one day)"), "gru_30d": (SERIES[0], "-", "GRU, 30 days"),
             "transformer_30d": (SERIES[1], "-", "Transformer, 30 days")}
    years = sorted(cu.year.unique())
    fig, axs = plt.subplots(1, len(years) + 1, figsize=(17, 4.6),
                            gridspec_kw={"width_ratios": [1] * len(years) + [1.15]})
    for ax, yr in zip(axs, years):
        for m, (col, ls, name) in style.items():
            g = cu[(cu.year == yr) & (cu.model == m)]
            ax.plot(100 * g.flag_rate, 100 * g.caught, ls, color=col, lw=2, label=name)
        ax.axvline(0.65, color=TEXT_2, lw=0.8, ls=":")
        ax.set_xscale("log")
        plain_log_ticks(ax, [0.1, 0.3, 1, 3])
        ax.set_xlim(0.05, 5)
        ax.set_ylim(0, 100)
        n = int(ra[(ra.year == yr)].drives.iloc[0])
        ax.set_title(f"{yr}–{str(yr + 1)[2:]}: {n:,} failing drives")
        ax.set_xlabel("drive-days flagged (%)")
    axs[0].set_ylabel("failing drives caught before failure (%)")
    axs[0].legend(loc="upper left", fontsize=9, frameon=False)

    # last panel: network minus logistic at matched rates, with intervals resampling failing drives
    a = axs[-1]
    for k, m in enumerate(("gru_30d", "transformer_30d")):
        g = ra[(ra.model == m) & (ra.flag_rate == 0.0065)].sort_values("year")
        x = g.year + (k - 0.5) * 0.18
        a.errorbar(x, 100 * g.minus_logistic, yerr=[100 * (g.minus_logistic - g.lo), 100 * (g.hi - g.minus_logistic)],
                   fmt="o", ms=6, capsize=3, color=style[m][0], label=style[m][2])
    a.axhline(0, color=TEXT_2, lw=0.8)
    a.set_xticks(years, [f"{y}–{str(y + 1)[2:]}" for y in years])
    a.set_ylim(bottom=0)
    a.set_ylabel("points more drives caught than logistic")
    a.set_title("At 0.65% of drive-days flagged")
    a.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, "58_sequence_matched")


if __name__ == "__main__":
    main()

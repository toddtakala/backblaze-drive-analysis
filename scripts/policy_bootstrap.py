"""Are the differences between replacement triggers bigger than the noise? A paired bootstrap of the simulation.

    PYTHONPATH=src python scripts/policy_bootstrap.py                 # after wait_memory_study.py
    PYTHONPATH=src python scripts/policy_bootstrap.py --figure        # redraw figure 62 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/policy_bootstrap.py --figure

The policy studies compare triggers by their simulated five-year cost, a mean over three seeds. Many of the
differences they report are a point or two. Two things could move them:

    measurement   each trigger enters the simulation through three numbers measured on the test drives (the share
                  of failures it catches in time, its warning times, its false-alarm rate). Other drives would
                  have given other numbers.
    simulation    the Monte Carlo itself.

Each replicate resamples the test drives and recomputes every trigger's numbers from the same resample, then
simulates every trigger with the same seed, so a difference between two triggers is paired: what the two share
cancels. Two resampling units:

    drive     drives with replacement (the usual bootstrap; treats drives as independent)
    model     drive models with replacement, all of a model's drives together: failures cluster by model (a bad
              batch, a firmware bug), so this is the honest one when the question is "on another fleet"

The thresholds stay as the studies chose them; only the measurement and the simulation vary. The triggers and
their alarm days come from wait_memory_study.py (reports/tables/wait_memory_picks.csv and its cached alarm days).
At a given alarm and seed the simulated events don't depend on the cost ratio, so each alarm is simulated once per
replicate and priced at every ratio.

Writes reports/tables/policy_bootstrap_*.csv and reports/policy_bootstrap.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import risk_policy_study as rp  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402

TABLES = rp.TABLES
B = 200
SCHEMES = ("drive", "model")
PROCS = 20
RAW = rp.CACHE / "policy_bootstrap_replicates.parquet"
PAIRS = [   # (policy, against): the comparisons the write-ups make
    ("landmark: option to wait", "landmark: life rule"),
    ("landmark: option to wait, memory", "landmark: life rule"),
    ("landmark: option to wait, memory", "landmark: option to wait"),
    ("landmark: life rule", "landmark: best in hindsight"),
    ("recal: life rule", "landmark: life rule"),
    ("recal: option to wait", "recal: life rule"),
    ("recal: option to wait, memory", "recal: life rule"),
    ("recal: life rule", "SMART rule"),
    ("landmark: life rule", "SMART rule"),
    ("recal: option to wait", "landmark: life rule"),
    ("recal: option to wait", "landmark: option to wait"),
    ("recal: option to wait", "recal: best in hindsight"),
]

G: dict = {}   # shared with the workers by fork


def setup() -> None:
    fd = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
    G["slots"] = ps.build_slots(fd, rp.FREEZE)
    G["curves"] = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    G["new_curve"] = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    G["picks"] = pd.read_csv(TABLES / "wait_memory_picks.csv")
    G["alarms"] = {}
    for (design, L), g in G["picks"].groupby(["design", "link_d"]):
        window = rp.DESIGNS[design][1]
        cols = sorted(set(g.column))
        a = pd.read_parquet(rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_memory.parquet",
                            columns=["model", "event", "fd", "ld", "drive_days"] + cols)
        G["alarms"][(design, L)] = a


def replicate(task: tuple) -> list[dict]:
    design, L, scheme, b = task
    a = G["alarms"][(design, L)]
    rng = np.random.default_rng(10_000 + b)
    if scheme == "drive":
        idx = rng.integers(0, len(a), len(a))
    else:
        groups = a.groupby("model").indices
        names = list(groups)
        idx = np.concatenate([groups[names[k]] for k in rng.integers(0, len(names), len(names))])
    s = a.iloc[idx]
    args = (s.event.to_numpy(bool), s.fd.to_numpy(), s.ld.to_numpy(), s.drive_days.to_numpy())
    picks = G["picks"][(G["picks"].design == design) & (G["picks"].link_d == L)]
    n = len(G["slots"])
    events = {}
    for col, pol in {(c, "run to failure" if p == "run to failure" else "monitoring")
                     for c, p in zip(picks.column, picks.policy)}:
        mon = ps.params_from_alarms(*args, s[col].to_numpy(float), L)
        ev = ps.simulate(G["slots"], G["curves"], G["new_curve"], {}, mon, pol, rp.HORIZON_Y, seed=b)
        events[(col, pol)] = ps.summarize(ev, n, pol, rp.HORIZON_Y)
    out = []
    for c, g in picks.groupby("cost_ratio"):
        rtf = ps.cost(events[("rule_first", "run to failure")], c).sum()
        for col, pol in zip(g.column, g.policy):
            key = (col, "run to failure" if pol == "run to failure" else "monitoring")
            out.append({"design": design, "link_d": L, "scheme": scheme, "b": b, "cost_ratio": c, "policy": pol,
                        "cost_vs_rtf": ps.cost(events[key], c).sum() / rtf})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 62")
    ap.add_argument("--summarize", action="store_true", help="only summarize the saved replicates")
    ap.add_argument("-B", type=int, default=B)
    a_ = ap.parse_args()
    if a_.figure:
        return figure()
    if not a_.summarize:
        setup()
        tasks = [(d, L, s, b) for (d, L) in G["alarms"] for s in SCHEMES for b in range(a_.B)]
        rows = []
        with Pool(PROCS) as pool:
            for k, r in enumerate(pool.imap_unordered(replicate, tasks, chunksize=4)):
                rows += r
                if (k + 1) % 200 == 0:
                    print(f"{k + 1:,} of {len(tasks):,} replicates", flush=True)
        pd.DataFrame(rows).to_parquet(RAW)
        Path("reports/policy_bootstrap.json").write_text(json.dumps(
            {"replicates": a_.B, "schemes": list(SCHEMES), "pairs": [list(p) for p in PAIRS],
             "runs": [list(k) for k in G["alarms"]], "horizon_y": rp.HORIZON_Y, "slots": int(len(G["slots"]))},
            indent=1) + "\n")
    summarize()


def summarize() -> None:
    boot = pd.read_parquet(RAW)
    point = pd.read_csv(TABLES / "wait_memory_summary.csv")
    pt = point.set_index(["design", "link_d", "cost_ratio", "policy"]).cost_vs_rtf
    w = boot.pivot_table(index=["design", "link_d", "scheme", "b", "cost_ratio"], columns="policy",
                         values="cost_vs_rtf")
    pairs = []
    for pol, ref in PAIRS:
        if pol not in w or ref not in w:
            continue
        d = 100 * (w[pol] - w[ref])
        for (design, L, scheme, c), x in d.groupby(level=["design", "link_d", "scheme", "cost_ratio"]):
            x = x.dropna()
            pairs.append({"design": design, "link_d": L, "scheme": scheme, "cost_ratio": c, "policy": pol,
                          "against": ref, "point_pts": 100 * (pt.get((design, L, c, pol), np.nan)
                                                              - pt.get((design, L, c, ref), np.nan)),
                          "boot_mean_pts": x.mean(), "lo_pts": x.quantile(0.025), "hi_pts": x.quantile(0.975),
                          "sd_pts": x.std(), "share_below_0": float((x < 0).mean()), "replicates": len(x)})
    pairs = pd.DataFrame(pairs)
    pairs["clear"] = (pairs.hi_pts < 0) | (pairs.lo_pts > 0)
    single = boot.groupby(["design", "link_d", "scheme", "cost_ratio", "policy"]).cost_vs_rtf.agg(
        sd=lambda x: 100 * x.std(), lo=lambda x: 100 * x.quantile(0.025), hi=lambda x: 100 * x.quantile(0.975)
    ).reset_index()
    TABLES.mkdir(exist_ok=True)
    pairs.to_csv(TABLES / "policy_bootstrap_pairs.csv", index=False)
    single.to_csv(TABLES / "policy_bootstrap_single.csv", index=False)
    print(pairs.round(2).to_string(index=False))
    figure()


SHOW = [   # (policy, against, label) for figure 62
    ("landmark: option to wait", "landmark: life rule", "landmark Cox: option to wait − life rule"),
    ("landmark: option to wait, memory", "landmark: option to wait", "landmark Cox: memory − no memory"),
    ("landmark: life rule", "landmark: best in hindsight", "landmark Cox: life rule − best in hindsight"),
    ("recal: life rule", "landmark: life rule", "life rule: recalibrated − landmark Cox"),
    ("recal: option to wait", "recal: life rule", "recalibrated: option to wait − life rule"),
]


def figure() -> None:
    """62: paired differences in simulated cost with 95% bootstrap intervals, each design at its own link."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    pr = pd.read_csv(TABLES / "policy_bootstrap_pairs.csv")
    designs = [(d, L) for d, (_, _, L) in rp.DESIGNS.items()]
    cr = list(rp.COST_RATIOS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 9.4), sharey=True)
    ylab, y0 = [], 0
    ys = {}
    for k, (pol, ref, label) in enumerate(SHOW):
        for j, c in enumerate(cr):
            ys[(pol, ref, c)] = -(k * (len(cr) + 1.2) + j)
        ylab.append((-(k * (len(cr) + 1.2) + (len(cr) - 1) / 2), label))
    for ax, (design, L) in zip(axes, designs):
        for scheme, off, color, mk in (("drive", 0.18, SERIES[0], "o"), ("model", -0.18, SERIES[1], "s")):
            g = pr[(pr.design == design) & (pr.link_d == L) & (pr.scheme == scheme)]
            for (pol, ref, c), y in ys.items():
                r = g[(g.policy == pol) & (g.against == ref) & (g.cost_ratio == c)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.plot([r.lo_pts, r.hi_pts], [y + off] * 2, "-", color=color, lw=2.2, alpha=0.85)
                ax.plot(r.point_pts, y + off, mk, color=color, ms=4.5,
                        label=(f"resampling {'drives' if scheme == 'drive' else 'drive models'}"
                               if (pol, ref, c) == (SHOW[0][0], SHOW[0][1], cr[0]) else None))
        ax.axvline(0, color=TEXT_2, lw=1, ls=":")
        ax.set_title(f"{design}", fontsize=10)
        ax.grid(False, axis="y")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.set_xlim(-22, 27)
    axes[0].set_yticks([y for (_, _, c), y in ys.items()], [f"{c}:1" for (_, _, c), y in ys.items()], fontsize=7)
    for y, label in ylab:
        axes[0].text(-0.16, y, label, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=8.5)
    fig.suptitle("Which differences are real? Paired bootstrap, 200 replicates, 95% intervals", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.supxlabel("Difference in 5-year cost, points of run-to-failure cost (negative: the first policy is cheaper)",
                  fontsize=10, color=TEXT_2)
    fig.tight_layout()
    save(fig, "62_policy_bootstrap")


if __name__ == "__main__":
    main()

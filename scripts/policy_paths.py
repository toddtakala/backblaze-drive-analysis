"""The triggers scored on the drives' own histories, without the policy simulation.

    PYTHONPATH=src python scripts/policy_paths.py                 # after wait_memory_study.py (and yearly_policy_study.py)
    PYTHONPATH=src python scripts/policy_paths.py --figure        # redraw figure 63 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/policy_paths.py --figure

Every policy result so far goes through policy_sim, which reduces an alarm to three fleet-wide numbers (the share of
failures it catches within the link, its warning times, its false-alarm rate) and applies them to the 2026 fleet
for five years. This scores the same alarm days directly on the test window's drives, as they happened:

    a drive swapped on its first alarm day (before it fails) costs 1; whatever failure it had later in the window
    is averted, and its replacement adds c * H_new(days to the slot's end), H_new being the fleet's cumulative
    hazard for a new drive
    a drive that fails with no alarm before it costs c, and its replacement adds c * H_new(days to the window's end)
    the slot ends at the window's end, or when a drive that never failed left the data (it would have been retired
    either way)

Cost is the sum over drives, against the same sum with no swaps (running to failure). There is no link: a swap is
credited with every failure it averts within the window, however late, which is what would really happen. Nor is
there a fleet-wide catch or false-alarm rate: the timing is each drive's own. What it lacks is the simulation's
five-year horizon, and failures after the window's end aren't seen.

Intervals: 1,000 replicates resampling drive models (whole models with replacement), paired across policies.

Reads the alarm days cached by wait_memory_study.py (data/survival/alarms_*_memory.parquet) and its policy picks,
the full-renewal thresholds of wait_option_study.py, and yearly_policy_study.py's runs if present. Writes
reports/tables/policy_paths_*.csv and reports/policy_paths.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import risk_policy_study as rp  # noqa: E402

from bbrel import policy_sim as ps  # noqa: E402

TABLES = rp.TABLES
B = 1000
PAIRS = [   # (policy, against) for the intervals
    ("landmark: option to wait", "landmark: life rule"),
    ("landmark: life rule", "landmark: best in hindsight"),
    ("landmark: life rule", "SMART rule"),
    ("recal: life rule", "landmark: life rule"),
    ("recal: option to wait", "recal: life rule"),
    ("landmark: full renewal", "landmark: life rule"),
    ("landmark: life rule", "landmark: best on the paths"),
    ("recal: life rule", "recal: best on the paths"),
    ("recal: life rule", "SMART rule"),
    ("landmark: recent recalibration", "landmark: life rule"),
    ("recal: recent recalibration", "recal: life rule"),
    ("recal: recent recalibration", "SMART rule"),
]


def new_curve() -> np.ndarray:
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    return ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)


def parts(a: pd.DataFrame, H: np.ndarray) -> dict:
    """Per-drive pieces shared by every policy on one alarm table."""
    ev = a.event.to_numpy(bool)
    ld = a.ld.to_numpy(float)
    W = float(ld.max())
    end = np.where(ev, W, ld)
    h = lambda days: np.interp(np.maximum(days, 0) / 365.25, ps._AGES, H)
    return {"ev": ev, "ld": ld, "end": end, "h": h, "h_after_fail": np.where(ev, h(W - ld), 0.0),
            "model": a.model.to_numpy()}


def drive_cost(p: dict, fa: np.ndarray, c: float) -> np.ndarray:
    """Each drive's cost under a policy with first alarm days fa (NaN: none)."""
    has = ~np.isnan(fa)
    swap = has & ((fa < p["ld"]) | ~p["ev"])
    rtf = c * p["ev"] * (1 + p["h_after_fail"])
    return np.where(swap, 1 + c * p["h"](p["end"] - np.where(has, fa, 0)), rtf)


def score(a: pd.DataFrame, cols: dict, c: float, H: np.ndarray, grid: dict | None = None) -> tuple[dict, dict]:
    """Cost per policy (label: column) as a share of running to failure, and the per-model sums for the bootstrap.
    grid ({name: [columns]}) adds 'name: best on the paths', the lowest-cost column of the grid on these paths."""
    p = parts(a, H)
    codes, uniq = pd.factorize(p["model"])
    rtf = c * p["ev"] * (1 + p["h_after_fail"])
    sums = {"run to failure": np.bincount(codes, rtf, len(uniq))}
    for label, col in cols.items():
        sums[label] = np.bincount(codes, drive_cost(p, a[col].to_numpy(float), c), len(uniq))
    for name, gcols in (grid or {}).items():
        tot = [drive_cost(p, a[g].to_numpy(float), c).sum() for g in gcols]
        k = int(np.argmin(tot))
        sums[f"{name}: best on the paths"] = np.bincount(codes, drive_cost(p, a[gcols[k]].to_numpy(float), c),
                                                       len(uniq))
        sums[f"{name}: best on the paths column"] = gcols[k]
    out = {k: float(v.sum() / sums["run to failure"].sum()) for k, v in sums.items() if not k.endswith("column")}
    return out, sums


def pair_intervals(sums: dict, rng: np.random.Generator) -> dict:
    """Paired model-resampling intervals for PAIRS, in points of running-to-failure cost."""
    n = len(sums["run to failure"])
    idx = rng.integers(0, n, (B, n))
    w = np.zeros((B, n))
    np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1)
    base = w @ sums["run to failure"]
    out = {}
    for pol, ref in PAIRS:
        if pol in sums and ref in sums and not isinstance(sums[pol], str) and not isinstance(sums[ref], str):
            d = 100 * (w @ sums[pol] - w @ sums[ref]) / base
            out[(pol, ref)] = (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))
    return out


def runs() -> list[dict]:
    """Every (alarm table, policies) to score: wait_memory_study's runs, plus yearly_policy_study's if present."""
    out = []
    for f, tag in ((TABLES / "wait_memory_picks.csv", "wait_memory"), (TABLES / "yearly_policy_picks.csv", "yearly")):
        if not f.exists():
            continue
        picks = pd.read_csv(f)
        for (design, L), g in picks.groupby(["design", "link_d"]):
            window = picks_window(design, tag)
            p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_{'memory' if tag == 'wait_memory' else 'yearly'}.parquet"
            spec = json.loads(Path(str(p) + ".json").read_text())
            out.append({"source": tag, "design": design, "link_d": int(L), "path": p, "picks": g,
                        "grid_n": len(spec["thresholds"])})
    return out


def picks_window(design: str, tag: str) -> tuple[str, str]:
    if tag == "wait_memory":
        return tuple(rp.DESIGNS[design][1])
    y = json.loads(Path("reports/yearly_policy.json").read_text())
    return tuple(y["windows"][design])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 63")
    if ap.parse_args().figure:
        return figure()
    H = new_curve()
    rng = np.random.default_rng(0)
    rows, pairs, sim = [], [], []
    for r in runs():
        g = r["picks"]
        cols_needed = set(g.column)
        grid = {"landmark": [f"lmk_first_{k}" for k in range(r["grid_n"])],
                "recal": [f"risk_first_{k}" for k in range(r["grid_n"])]}
        a = pd.read_parquet(r["path"])
        # wait_option_study's full-renewal thresholds, from its own alarm days (the two designs at their own links)
        extra = None
        if r["source"] == "wait_memory" and r["link_d"] == rp.DESIGNS[r["design"]][2]:
            window = rp.DESIGNS[r["design"]][1]
            pw = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{r['link_d']}d_wait.parquet"
            ts = json.loads(Path(str(pw) + ".json").read_text())
            th = pd.read_csv(TABLES / "wait_option_thresholds.csv")
            th = th[th.design == r["design"]].set_index("cost_ratio").dp
            w = pd.read_parquet(pw)
            w = w.set_index("serial_number").reindex(a.serial_number)
            extra = {c: w[f"lmk_first_{ts.index(t)}"].to_numpy(float) for c, t in th.items() if np.isfinite(t)}
        for c, gc in g.groupby("cost_ratio"):
            cols = {pol: col for pol, col in zip(gc.policy, gc.column) if pol != "run to failure"}
            if extra is not None and c in extra:
                a["_dp"] = extra[c]
                cols["landmark: full renewal"] = "_dp"
            res, sums = score(a, cols, c, H, grid)
            for pol, v in res.items():
                rows.append({"source": r["source"], "design": r["design"], "link_d": r["link_d"], "cost_ratio": c,
                             "policy": pol, "path_cost_vs_rtf": v})
            for (pol, ref), (lo, hi) in pair_intervals(sums, rng).items():
                pairs.append({"source": r["source"], "design": r["design"], "link_d": r["link_d"], "cost_ratio": c,
                              "policy": pol, "against": ref, "point_pts": 100 * (res[pol] - res[ref]),
                              "lo_pts": lo, "hi_pts": hi})
            print(f"{r['design']}, {r['link_d']}-day link, {c}:1: " + "  ".join(
                f"{k} {100 * v:.1f}" for k, v in res.items() if k != "run to failure"), flush=True)
    res = pd.DataFrame(rows)
    pr = pd.DataFrame(pairs)
    pr["clear"] = (pr.hi_pts < 0) | (pr.lo_pts > 0)
    # against the simulation, where it has the same policy
    simt = pd.concat([pd.read_csv(f) for f in (TABLES / "wait_memory_summary.csv", TABLES / "yearly_policy_summary.csv")
                      if f.exists()])
    simt = simt[["design", "link_d", "cost_ratio", "policy", "cost_vs_rtf"]].rename(columns={"cost_vs_rtf": "sim_cost_vs_rtf"})
    res = res.merge(simt, on=["design", "link_d", "cost_ratio", "policy"], how="left")
    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / "policy_paths_summary.csv", index=False)
    pr.to_csv(TABLES / "policy_paths_pairs.csv", index=False)
    Path("reports/policy_paths.json").write_text(json.dumps(
        {"replicates": B, "pairs": [list(p) for p in PAIRS], "new_drive_max_age": rp.NEW_DRIVE_MAX_AGE}, indent=1) + "\n")
    print(res[res.source == "wait_memory"].pivot_table(index=["design", "link_d", "policy"], columns="cost_ratio",
                                                       values="path_cost_vs_rtf").mul(100).round(1).to_string())
    figure()


def figure() -> None:
    """63: the triggers on the drives' own histories against the simulation."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    res = pd.read_csv(TABLES / "policy_paths_summary.csv")
    cr = list(rp.COST_RATIOS)
    main_d, alt_d = list(rp.DESIGNS)[:2]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a: option to wait minus life rule, simulation against paths
    ax = axes[0, 0]
    own = res[((res.design == main_d) & (res.link_d == 365)) | ((res.design == alt_d) & (res.link_d == 90))
              | (res.source == "yearly")]
    own = own[~((own.source == "yearly") & (own.design == "Oct 2025 - Sep 2026"))]   # the 1-year design again
    w = own.pivot_table(index=["source", "design", "link_d", "cost_ratio"], columns="policy",
                        values=["path_cost_vs_rtf", "sim_cost_vs_rtf"])
    for name, color in (("landmark", SERIES[2]), ("recal", SERIES[0])):
        for src, mk, filled in (("wait_memory", "o", True), ("yearly", "s", False)):
            x = 100 * (w["sim_cost_vs_rtf"][f"{name}: option to wait"] - w["sim_cost_vs_rtf"][f"{name}: life rule"])
            y = 100 * (w["path_cost_vs_rtf"][f"{name}: option to wait"] - w["path_cost_vs_rtf"][f"{name}: life rule"])
            sel = x.index.get_level_values("source") == src
            ax.plot(x[sel], y[sel], mk, ms=6, color=color, mfc=color if filled else "none", ls="none",
                    label=f"{'landmark Cox' if name == 'landmark' else 'recalibrated'}, "
                          f"{'the two designs' if src == 'wait_memory' else 'single test years 2022-25'}")
    lim, top = [-13, 13], 24   # the recalibrated risk's waits reach +22 on the drives
    ax.plot(lim, lim, ":", color=TEXT_2, lw=1)
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim[0], top)
    ax.set_xlabel("In the simulation: option to wait − life rule (points)")
    ax.set_ylabel("On the drives' histories: option to wait − life rule (points)")
    ax.set_title("The simulation's gains from waiting mostly don't appear on the drives", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")

    # b, c: cost on the paths against the cost ratio, each design at its own link
    lines = [("SMART rule", "SMART rule", SERIES[1], "-", "s"),
             ("landmark: life rule", "landmark Cox, life rule", TEXT_2, "-", None),
             ("landmark: option to wait", "landmark Cox, option to wait", SERIES[2], "-", "D"),
             ("recal: life rule", "recalibrated, life rule", SERIES[0], "--", "^"),
             ("recal: option to wait", "recalibrated, option to wait", SERIES[0], "-", "D"),
             ("landmark: full renewal", "landmark Cox, full renewal", SERIES[4], "-", "v"),
             ("recal: best on the paths", "recalibrated, best threshold on the paths", NEUTRAL, ":", None)]
    for ax, d, L in ((axes[0, 1], main_d, 365), (axes[1, 0], alt_d, 90)):
        g = res[(res.design == d) & (res.link_d == L) & (res.source == "wait_memory")]
        for pol, label, color, ls, mk in lines:
            h = g[g.policy == pol].sort_values("cost_ratio")
            ax.plot(h.cost_ratio, 100 * h.path_cost_vs_rtf, ls, color=color, marker=mk, ms=5, lw=2, label=label)
        ax.axhline(100, color=TEXT_2, lw=1, ls=":")
        ax.set_xscale("log")
        plain_log_ticks(ax, cr)
        ax.set_ylim(30, 130)
        ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
        ax.set_ylabel("Cost over the test window, % of run to failure")
        ax.set_title(f"On the drives' histories: {d}", fontsize=10)
        off = g[(g.policy == "SMART rule") & (g.path_cost_vs_rtf > 1.3)]
        if len(off):
            low = ax is axes[1, 0]  # the 1-year SMART line crosses the top right
            ax.text(0.03 if low else 0.97, 0.04 if low else 0.97, "SMART rule off the scale: " + ", ".join(
                f"{100 * v:.0f}% at {c}:1" for c, v in zip(off.cost_ratio, off.path_cost_vs_rtf)),
                transform=ax.transAxes, ha="left" if low else "right", va="bottom" if low else "top",
                fontsize=7.5, color=TEXT_2)
    axes[0, 1].legend(fontsize=7, loc="lower left")

    # d: the best threshold on the paths by link, 3-year test, against the SMART rule
    ax = axes[1, 1]
    g = res[(res.design == main_d) & (res.source == "wait_memory")]
    for c, color in ((5, SERIES[3]), (10, SERIES[1]), (20, SERIES[4])):
        for name, ls in (("landmark", "-"), ("recal", "--")):
            h = g[(g.policy == f"{name}: best on the paths") & (g.cost_ratio == c)].sort_values("link_d")
            ax.plot(h.link_d, 100 * h.path_cost_vs_rtf, ls, marker="o", ms=5, color=color,
                    label=f"best on the paths, {'landmark Cox' if name == 'landmark' else 'recalibrated'}, {c}:1")
        sm = g[(g.policy == "SMART rule") & (g.cost_ratio == c)].path_cost_vs_rtf.iloc[0]
        ax.axhline(100 * sm, color=color, lw=1.2, ls=":")
        below = c == 10  # the 10:1 lines sit just above their SMART line
        ax.text(130, 100 * sm + (-0.4 if below else 0.4), f"SMART rule, {c}:1", fontsize=7, color=color,
                va="top" if below else "bottom", ha="center")
    ax.set_xscale("log")
    plain_log_ticks(ax, [30, 90, 180, 365])
    ax.set_xlim(26, 520)
    ax.set_ylim(33, 80)
    ax.set_xlabel("Horizon of the risk the threshold is set on (days)")
    ax.set_ylabel("Cost over the test window, % of run to failure")
    ax.set_title("3-year test: shorter horizons do better; the SMART rule is best from 10:1", fontsize=10)
    ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(0.0, 0.62), ncol=2)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "63_policy_paths")


if __name__ == "__main__":
    main()

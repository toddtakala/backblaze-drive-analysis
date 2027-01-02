"""The study's models as probabilistic graphical models: the shrinkage model drawn as one, and the fault tree as a Bayesian network.

    PYTHONPATH=src python scripts/graphical_models.py            # reports/graphical_models.json, tables, figures 90 and 91
    PYTHONPATH=src python scripts/graphical_models.py --figure   # redraw the figures from the results

Neither part needs the drive data: both read the published results (reports/metrics.json and reports/tables/).

    shrinkage   the gamma-Poisson model behind the model ranking (bbrel.shrinkage) is a three-level graph: one prior, a
                ratio for each drive model, and each model's failures. The script recomputes every model's shrunk ratio from
                the graph's update rule and checks it against the published table.
    network     the data-loss fault tree as a Bayesian network (bbrel.pgm), by direct enumeration and, when pgmpy is
                installed, by the library's exact inference, which must agree.

The hidden Markov model of drive health is in scripts/health_hmm.py.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from bbrel import pgm  # noqa: E402
from bbrel.paths import FIGURES, METRICS, REPORTS, TABLES  # noqa: E402

OUT = REPORTS / "graphical_models.json"


def shrinkage(metrics: dict) -> tuple[dict, pd.DataFrame]:
    prior = metrics["shrinkage"]["prior"]
    a, b = prior["a"], prior["b_expected_failures"]
    t = pd.read_csv(TABLES / "model_ratios_shrunk.csv")
    t = t[t.expected.notna() & (t.expected > 0)].copy()
    t["raw_ratio"] = t.age_ok_failures / t.expected
    t["by_graph"] = (t.age_ok_failures + a) / (t.expected + b)          # the posterior mean of Gamma(O + a, E + b)
    t["weight_on_own_data"] = t.expected / (t.expected + b)
    worst = float((t.by_graph - t.eb_mean).abs().max())
    small = t[t.age_ok_failures > 0].sort_values("expected").iloc[0]
    big = t.sort_values("expected").iloc[-1]
    pick = lambda r: {"model": r.model, "failures": int(r.age_ok_failures), "expected": float(r.expected), "raw_ratio": float(r.raw_ratio),  # noqa: E731
                      "shrunk_ratio": float(r.eb_mean), "weight_on_own_data": float(r.weight_on_own_data)}
    out = {"models": len(t), "prior": {"a": a, "b": b, "mean_ratio": a / b}, "largest_gap_from_published": worst,
           "small_model": pick(small), "big_model": pick(big), "models_moved_toward_prior": int(((t.by_graph - t.raw_ratio) * (a / b - t.raw_ratio) > 0).sum())}
    return out, t[["model", "age_ok_failures", "expected", "raw_ratio", "eb_mean", "by_graph", "weight_on_own_data"]]


def loss_network(metrics: dict) -> dict:
    x = pgm.inputs(metrics)
    out = {"inputs": x, "frailty_levels": 12, "exact": pgm.exact(x), "tree": {"top_probability_independent": metrics["fault_tree"]["top_probability"]["rare_event"]}}
    try:
        model, z = pgm.network(x)
        out["library"] = pgm.ask(model, z)
        out["largest_relative_gap"] = max(abs(out["library"][k] / out["exact"][k] - 1) for k in out["library"] if k in out["exact"])
    except ImportError:
        out["library"] = None
    return out


def figures(result: dict, table: pd.DataFrame) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    from bbrel import plots
    plt = plots.plt
    plots.setup()

    def node(ax, x, y, label, shaded=False, r=0.36):
        ax.add_patch(Circle((x, y), r, facecolor=plots.GRID if shaded else plots.SURFACE, edgecolor=plots.TEXT, linewidth=1.4, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=10, zorder=4)

    def arrow(ax, a, b, r=0.36):
        d = np.subtract(b, a)
        u = d / np.hypot(*d)
        ax.add_patch(FancyArrowPatch(np.add(a, u * r), np.subtract(b, u * r), arrowstyle="-|>", mutation_scale=13, color=plots.TEXT_2, linewidth=1.3, zorder=2))

    # figure 90: the shrinkage model as a graph, and what it does to every model's ratio
    s = result["shrinkage"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    left.set_xlim(0, 7.8)
    left.set_ylim(0, 5)
    left.set_aspect("equal")
    left.axis("off")
    left.set_title("The model ranking as a graph")
    node(left, 2.9, 4.3, "a, b")
    node(left, 2.9, 2.7, "θ")
    node(left, 2.9, 1.1, "O", shaded=True)
    node(left, 1.2, 1.1, "E", shaded=True)
    for a_, b_ in (((2.9, 4.3), (2.9, 2.7)), ((2.9, 2.7), (2.9, 1.1)), ((1.2, 1.1), (2.9, 1.1))):
        arrow(left, a_, b_)
    left.add_patch(Rectangle((0.5, 0.25), 3.2, 3.1, fill=False, edgecolor=plots.TEXT_2, linewidth=1.1, linestyle="--"))
    left.text(3.6, 0.38, f"× {s['models']} drive models", ha="right", fontsize=8.5, color=plots.TEXT_2)
    for y, words in ((4.3, "what drive models are\nusually like: one prior,\nfitted to all of them"), (2.7, "this model's failure\nratio, never seen directly"),
                     (1.1, "its failures (O) and the\nnumber expected for its\nages (E); shaded: observed")):
        left.text(4.1, y, words, fontsize=9, va="center", color=plots.TEXT_2)

    floor = 0.02
    for r in table.itertuples():
        if abs(np.log(r.eb_mean / max(r.raw_ratio, floor))) < 0.12:   # shorter than an arrowhead
            continue
        right.annotate("", xy=(r.expected, r.eb_mean), xytext=(r.expected, max(r.raw_ratio, floor)),
                       arrowprops={"arrowstyle": "-|>", "color": plots.SERIES[0], "lw": 1.2, "shrinkA": 0, "shrinkB": 0})
    right.scatter(table.expected, table.raw_ratio.clip(lower=floor), s=14, color=plots.NEUTRAL, zorder=3, label="raw ratio: failures ÷ expected\n(no failures yet: drawn at the bottom)")
    right.axhline(s["prior"]["mean_ratio"], color=plots.SERIES[1], linestyle="--", linewidth=1.2)
    right.text(table.expected.min(), s["prior"]["mean_ratio"] * 1.12, "the prior's mean", color=plots.SERIES[1], ha="left", fontsize=9)
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlabel("failures expected for the model's ages (more data to the right)")
    right.set_ylabel("failure ratio (1 = as its age peers)")
    right.set_title("Arrows: where the graph moves each model (none: under 12%)")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5, frameon=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "90_shrinkage_graph.png")
    plt.close(fig)

    # figure 91: the network, and what evidence does to its beliefs
    e = result["loss_network"]["exact"]
    fig = plt.figure(figsize=(12.5, 4.8))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 0.75], hspace=0.75)
    left, top, bottom = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    left.set_xlim(0, 10)
    left.set_ylim(0, 5.4)
    left.set_aspect("equal")
    left.axis("off")
    left.set_title("The fault tree as a Bayesian network")
    spots = {"tome\nfrailty": (1.0, 4.4), "cluster\nweek": (1.0, 2.6), "drive\ndown": (3.3, 3.5), "drives\ndown": (5.4, 3.5), "pending\nsector": (5.4, 1.2),
             "whole\ngroup": (7.5, 4.4), "stripe": (7.5, 2.2), "data\nlost": (9.3, 3.3)}
    shared = ("tome\nfrailty", "cluster\nweek")
    for name, (x, y) in spots.items():
        left.add_patch(Circle((x, y), 0.58, facecolor=plots.SURFACE, edgecolor=plots.SERIES[0] if name in shared else plots.TEXT, linewidth=1.5, zorder=3))
        left.text(x, y, name, ha="center", va="center", fontsize=8.5, zorder=4)
    for a_, b_ in (("tome\nfrailty", "drive\ndown"), ("cluster\nweek", "drive\ndown"), ("drive\ndown", "drives\ndown"), ("drives\ndown", "whole\ngroup"),
                   ("drives\ndown", "stripe"), ("pending\nsector", "stripe"), ("whole\ngroup", "data\nlost"), ("stripe", "data\nlost")):
        arrow(left, spots[a_], spots[b_], r=0.58)
    left.add_patch(Rectangle((2.5, 2.6), 1.6, 1.8, fill=False, edgecolor=plots.TEXT_2, linewidth=1.1, linestyle="--"))
    left.text(3.3, 2.05, "× 20 drives, each a little likelier\nonce another is down", ha="center", fontsize=8.5, color=plots.TEXT_2)
    left.text(0.3, 0.35, "blue: the shared causes, which the tree brings in from outside", fontsize=8.5, color=plots.TEXT_2)

    labels, colors = ["before any\nevidence", "one drive\nis down", "data\nwas lost"], [plots.NEUTRAL, plots.SERIES[0], plots.SERIES[1]]
    for ax, vals, title, fmt in ((top, [100 * e["p_cluster"], 100 * e["p_cluster_given_one_down"], 100 * e["p_cluster_given_lost"]], "Chance that a cluster week is on", "{:.0f} %"),
                                 (bottom, [e["frailty_mean"], e["frailty_mean_given_one_down"], e["frailty_mean_given_lost"]], "The tome's failure rate, against an average tome", "{:.1f}×")):
        ax.bar(range(3), vals, color=colors, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.04, fmt.format(v), ha="center", fontsize=9)
        ax.set_xticks(range(3), labels, fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.set_yticks([])
        ax.set_title(title, fontsize=10.5)
        ax.grid(visible=False)
    fig.savefig(FIGURES / "91_loss_network.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    a = ap.parse_args()
    metrics = json.loads(METRICS.read_text())
    shrunk, table = shrinkage(metrics)
    if a.figure:
        result = json.loads(OUT.read_text())
    else:
        result = {"shrinkage": shrunk, "loss_network": loss_network(metrics)}
        prior = json.loads(OUT.read_text()) if OUT.exists() else {}
        if result["loss_network"]["library"] is None and prior.get("loss_network", {}).get("library"):
            sys.exit("pgmpy is not installed here, and the published result has the library's check: run this where pgmpy is")
        OUT.write_text(json.dumps({**prior, **result}, indent=1) + "\n")
        table.to_csv(TABLES / "shrinkage_by_graph.csv", index=False)
        print(json.dumps(result, indent=1)[:2600])
    figures(result, table)


if __name__ == "__main__":
    main()

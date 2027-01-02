"""Charts of the two checks that changed a recommendation: the alarm rule with and without growth, and the training weights.

    PYTHONPATH=src python scripts/check_figures.py      # from the saved tables; figures 96 and 97
"""
from __future__ import annotations

import json
import sys

import pandas as pd

sys.path.insert(0, "src")
from bbrel import plots  # noqa: E402
from bbrel.paths import FIGURES, REPORTS, TABLES  # noqa: E402

plt = plots.plt


def rules() -> None:
    d = json.loads((REPORTS / "rule_in_use.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.28})
    for name, label, color in (("rule in use", "the alarm rule", plots.SERIES[0]), ("plus reallocated growth", "the alarm rule plus growth", plots.SERIES[1])):
        c = d["rules"][name]["cost_vs_rtf"]
        y = [100 * v for v in c.values()]
        left.plot(range(len(c)), y, marker="o", color=color, label=label)
        for i, v in enumerate(y):
            left.annotate(f"{v:.0f}%", (i, v), textcoords="offset points", xytext=(4, 9) if name != "rule in use" else (0, -16), ha="left" if name != "rule in use" else "center", fontsize=9, color=plots.TEXT)
    left.axhline(100, color=plots.NEUTRAL, linestyle="--", linewidth=1.2)
    left.text(len(c) - 0.9, 102, "run to failure", ha="right", fontsize=9, color=plots.TEXT_2)
    left.set_xticks(range(len(c)), [f"{k}:1" for k in c])
    left.set_ylim(35, 155)
    left.set_xlim(-0.25, len(c) - 0.6)
    left.set_xlabel("what an unplanned failure costs, in planned swaps")
    left.set_ylabel("five-year cost, % of running to failure")
    left.set_title("Growth in the rule costs more at every ratio")
    left.legend(fontsize=9)
    b = d["backlog"]["by_year"]
    years = list(b)
    right.bar(range(len(b)), [100 * v for v in b.values()], width=0.62, color=plots.SERIES[0])
    for i, v in enumerate(b.values()):
        right.text(i, 100 * v + 0.6, f"{100 * v:.0f}%", ha="center", fontsize=9)
    right.set_xticks(range(len(b)), years)
    right.set_xlabel("drives with a standing alarm on 30 September of")
    right.set_ylabel("failed within a year, %")
    right.set_title("12–30% of alarmed drives fail within a year")
    right.grid(axis="x", visible=False)
    right.set_axisbelow(True)
    fig.savefig(FIGURES / "96_rule_in_use.png")
    plt.close(fig)


def weights() -> None:
    t = pd.read_csv(TABLES / "training_weights.csv")
    label = [f"{y}–{(y + 1) % 100:02d}" for y in t.study_year]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.24})
    lines = (("logistic_weighted", "logistic, with weights (published)", plots.SERIES[0], "-"), ("boosting_weighted", "boosting, with weights (published)", plots.SERIES[1], "--"),
             ("boosting_unweighted", "boosting, without weights", plots.SERIES[1], "-"))
    for ax, col, k, title, ylabel in ((axes[0], "pr_auc", 1, "Ranking drive-days, by test year", "PR-AUC (higher is better)"),
                                      (axes[1], "caught", 100, "Failing drives caught at the same number of flags", "failing drives caught, %")):
        for name, text, color, style in lines:
            ax.plot(label, k * t[f"{name}_{col}"], marker="o", markersize=5, color=color, linestyle=style, label=text)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelsize=9)
    axes[0].set_ylim(0, 0.16)
    axes[1].set_ylim(40, 75)
    axes[0].legend(fontsize=9, loc="upper left", handlelength=3.5)
    fig.savefig(FIGURES / "97_training_weights.png")
    plt.close(fig)


if __name__ == "__main__":
    plots.setup()
    FIGURES.mkdir(parents=True, exist_ok=True)
    rules()
    weights()

"""Charts of the daily alert budget and of the order in which to replace drives whose alarm is already on.

    PYTHONPATH=src python scripts/triage_figures.py      # from the saved tables; figures 98 and 99
"""
from __future__ import annotations

import sys

import pandas as pd

sys.path.insert(0, "src")
from bbrel import plots  # noqa: E402
from bbrel.paths import FIGURES, TABLES  # noqa: E402

plt = plots.plt
BOOST, RANDOM = "boosting, no weights", "alarm rule, random order"


def budget() -> None:
    t = pd.read_csv(TABLES / "alarm_triage_budget.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.24})
    for name, label, color in ((BOOST, "ranked by the model", plots.SERIES[0]), (RANDOM, "alarmed drives in random order", plots.SERIES[1])):
        d = t[t.model == name]
        g = d.groupby("per_day").new_failures_caught.agg(["median", "min", "max"]) * 100
        x = range(len(g))
        left.fill_between(x, g["min"], g["max"], color=color, alpha=0.18, linewidth=0)
        left.plot(x, g["median"], marker="o", color=color, label=label)
        for i, v in enumerate(g["median"]):
            left.annotate(f"{v:.0f}%", (i, v), textcoords="offset points", xytext=(0, 9 if name == BOOST else -17), ha="center", fontsize=9, color=plots.TEXT)
        y = d[d.per_day == 20]
        right.plot([f"{k}–{(k + 1) % 100:02d}" for k in y.study_year], 100 * y.new_failures_caught, marker="o", color=color, label=label)
    left.set_xticks(range(5), sorted(t.per_day.unique()))
    left.set_xlabel("new drives listed a day (line: median year, band: lowest to highest of 7)")
    left.set_title("A longer list catches more, by less each time")
    left.legend(fontsize=9, loc="lower right")
    right.set_title("20 new drives a day, by test year")
    right.set_xlabel("year from 1 October")
    right.tick_params(axis="x", labelsize=9)
    for ax in (left, right):
        ax.set_ylim(0, 90)
        ax.set_ylabel("the year's failures listed beforehand, %")
    fig.savefig(FIGURES / "98_alert_budget.png")
    plt.close(fig)


def order() -> None:
    c = pd.read_csv(TABLES / "alarm_triage_curve.csv")
    m = pd.read_csv(TABLES / "alarm_triage_money.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.24})
    for name, label, color, style in (("boosting", "riskiest first, by the model", plots.SERIES[0], "-"), ("newest alarm first", "newest alarm first", plots.SERIES[1], "-"),
                                      ("largest pending count first", "most unreadable sectors first", plots.SERIES[2], "--")):
        g = c[c.ranking == name].groupby("share_swapped").share_of_failures.mean() * 100
        left.plot(100 * g.index, g, color=color, linestyle=style, label=label)
    left.plot([0, 100], [0, 100], color=plots.NEUTRAL, linestyle=":", label="random order")
    q = 100 * c[(c.ranking == "boosting") & (c.share_swapped == 0.25)].share_of_failures.mean()
    left.plot([25], [q], "o", color=plots.SERIES[0])
    left.annotate(f"first quarter:\n{q:.0f}% of failures", (25, q), textcoords="offset points", xytext=(-6, 14), ha="right", fontsize=9, color=plots.TEXT)
    left.set_xlabel("alarmed drives replaced, %")
    left.set_ylabel("failures of the next year avoided, %")
    left.set_title("Which alarmed drives to replace first")
    left.legend(fontsize=9, loc="lower right")
    b = m[m.ranking == "boosting"].groupby("ratio")[["saving", "saving_swap_all", "drives"]].sum()
    for k, (col, label, color) in enumerate((("saving", "only those worth it, by the model", plots.SERIES[0]), ("saving_swap_all", "every alarmed drive", plots.SERIES[1]))):
        v = 1000 * b[col] / b.drives
        side = "right" if k == 0 else "left"
        x = [i + (k - 0.5) * 0.38 for i in range(len(v))]
        right.bar(x, v, width=0.36, color=color, label=label)
        for i, w in zip(x, v):
            right.text(i + (0.17 if k == 0 else -0.17), w + (45 if w >= 0 else -60), f"{w:+,.0f}".replace("-", "−"), ha=side, va="bottom" if w >= 0 else "top", fontsize=9)
    right.axhline(0, color=plots.NEUTRAL, linewidth=1.2)
    right.set_xticks(range(len(b)), [f"{r}:1" for r in b.index])
    right.set_ylim(-700, 3300)
    right.set_xlabel("what an unplanned failure costs, in planned swaps")
    right.set_ylabel("planned swaps saved per 1,000 alarmed drives")
    right.set_title("Replacing only the drives worth it")
    right.legend(fontsize=9, loc="upper left")
    right.grid(axis="x", visible=False)
    right.set_axisbelow(True)
    fig.savefig(FIGURES / "99_alarm_order.png")
    plt.close(fig)


if __name__ == "__main__":
    plots.setup()
    FIGURES.mkdir(parents=True, exist_ok=True)
    budget()
    order()

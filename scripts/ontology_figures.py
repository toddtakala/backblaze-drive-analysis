"""Figures 83-87: each draws what one query in ontology/queries returned, and nothing else. Run through scripts/ontology.py."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from bbrel import plots
from bbrel.plots import MFR_COLOR, NEUTRAL, SERIES, SURFACE, TEXT, TEXT_2

BLUE, ORANGE, GREEN, RED = SERIES[0], SERIES[1], SERIES[2], SERIES[7]


def canvas(w: float, h: float, title: str, subtitle: str):
    """A blank drawing measured in inches from the bottom left, with a title."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    ax.text(0.15, h - 0.3, title, fontsize=15, fontweight="bold", va="center")
    ax.text(0.15, h - 0.62, subtitle, fontsize=10, color=TEXT_2, va="center")
    return fig, ax


def box(ax, x, y, w, h, label, color=NEUTRAL, size=9.5, bold=False, dashed=False, small=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", facecolor=SURFACE,
                                edgecolor=color, linewidth=1.8, linestyle="--" if dashed else "-", zorder=3))
    ax.text(x, y + (0.1 if small else 0), label, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", zorder=4)
    if small:
        ax.text(x, y - 0.12, small, ha="center", va="center", fontsize=size - 2, color=TEXT_2, zorder=4)


# Where each concept is drawn: the answer says what is linked, a person decides what sits where.
PLACE = {
    "Fleet": (0.95, 6.6), "Datacenter": (0.95, 5.75), "Cluster": (0.95, 4.9), "Vault": (0.95, 4.05), "Pod": (0.95, 3.2), "Slot": (0.95, 2.35),
    "Equipment": (3.25, 4.45), "Stay": (3.25, 2.35), "Replacement": (3.25, 1.2),
    "Drive": (5.55, 2.35), "Physical asset": (5.55, 1.2), "Drive model": (5.55, 3.6), "Yearly failure rate": (5.55, 4.75), "Maker": (7.85, 3.6),
    "Reading coverage": (7.85, 2.35), "SMART reading": (10.15, 2.35),
    "Warning sign": (10.15, 3.6), "Action": (12.45, 3.6), "Failure chain": (10.15, 4.9),
    "Failure cause": (7.85, 6.1), "Failure mode": (10.15, 6.1), "Failure effect": (12.45, 6.1),
}
KIND = {**dict.fromkeys(["Equipment", "Fleet", "Datacenter", "Cluster", "Vault", "Pod", "Slot"], BLUE),
        **dict.fromkeys(["Physical asset", "Drive", "Drive model", "Maker", "Stay", "Replacement"], GREEN),
        **dict.fromkeys(["Failure chain", "Failure cause", "Failure mode", "Failure effect", "Warning sign", "Action"], ORANGE)}


def concepts(t: pd.DataFrame) -> None:
    named = set(t["from"]) | set(t["to"])
    if named != set(PLACE):
        raise SystemExit(f"figure 83 has no place for {named - set(PLACE)}, or draws {set(PLACE) - named}, which the query didn't return")
    fig, ax = canvas(13.4, 7.9, "What the ontology says exists, and how it is linked",
                     "Every concept and link comes from the ontology itself. Each arrow reads from its start to its point.")
    w, h = 1.5, 0.5
    loops = t[t["from"] == t["to"]]
    for (a, b), g in t[t["from"] != t["to"]].groupby(["from", "to"]):
        (x0, y0), (x1, y1) = PLACE[a], PLACE[b]
        kind = set(g.link) == {"is a kind of"}
        # leave and enter at the middle of the side that faces the other box
        if abs(x1 - x0) > 1.2:
            s = 1 if x1 > x0 else -1
            p, q = (x0 + s * w / 2, y0), (x1 - s * w / 2, y1)
        else:
            s = 1 if y1 > y0 else -1
            p, q = (x0, y0 + s * h / 2), (x1, y1 - s * h / 2)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, linewidth=1.1, color=NEUTRAL if kind else TEXT,
                                     linestyle=(0, (2, 2)) if kind else "-", zorder=2, shrinkA=0, shrinkB=1))
        if not kind:
            level = y0 == y1          # a level arrow is short: its label goes above it, not on it
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + (0.13 if level else 0), "\n".join(g.link), fontsize=8, color=TEXT, ha="center",
                    va="center", zorder=5, bbox=None if level else {"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8})
    for name, (x, y) in PLACE.items():
        own = loops[loops["from"] == name].link.tolist()
        box(ax, x, y, w, h, name, KIND.get(name, NEUTRAL), bold=True, small=f"{own[0]} another" if own else None)
    for i, (label, c) in enumerate([("Where: places a drive can be", BLUE), ("What: the drives", GREEN), ("Why: failure causes", ORANGE),
                                    ("Measured numbers", NEUTRAL)]):
        ax.add_patch(FancyBboxPatch((0.35 + i * 2.75, 0.28), 0.24, 0.2, boxstyle="round,pad=0,rounding_size=0.04", facecolor=SURFACE, edgecolor=c, linewidth=1.8))
        ax.text(0.7 + i * 2.75, 0.38, label, fontsize=9, va="center")
    ax.plot([11.35, 11.7], [0.38, 0.38], color=NEUTRAL, lw=1.4, linestyle=(0, (2, 2)))
    ax.text(11.8, 0.38, "is a kind of", fontsize=9, va="center")
    plots.save(fig, "83_ontology_concepts")


def causes(t: pd.DataFrame) -> None:
    t = t.assign(caught=t.caught.astype(float))
    drive, group = t[t.group == ""], t[t.group != ""]
    fig, ax = canvas(13.1, 7.6, "Which failure causes give a warning, and what is done about it",
                     "The nine rows of the study's FMEA. The percentage is the share caught in time to act: 7 days ahead for a drive, "
                     "before more data is lost for a group.")
    X, W = {"cause": 2.35, "sign": 7.75, "action": 11.2}, {"cause": 4.3, "sign": 2.3, "action": 3.3}
    for k, label in (("cause", "Cause → effect"), ("sign", "Warning sign"), ("action", "Action")):
        ax.text(X[k], 6.6, label, ha="center", fontsize=11, fontweight="bold")
    y, rows = 6.05, []
    for part in (drive, group):
        for r in part.itertuples():
            rows.append((r, y))
            y -= 0.62
        y -= 0.22
    sign_at = {s: sum(q for r, q in rows if r.sign == s) / (t.sign == s).sum() for s in t.sign.unique() if s}
    none_y = next(yy for r, yy in rows if not r.sign)
    for r, yy in rows:
        weak = r.caught < 0.25
        color = RED if weak else GREEN if r.caught >= 0.75 else SERIES[3]
        box(ax, X["cause"], yy, W["cause"], 0.52, r.cause, color, size=9, small=" · ".join(x for x in (r.group, r.effect) if x))
        end = (X["cause"] + W["cause"] / 2, yy)
        target = (X["sign"] - W["sign"] / 2, sign_at[r.sign]) if r.sign else (X["sign"] - W["sign"] / 2, yy)
        ax.add_patch(FancyArrowPatch((end[0] + 0.62, yy), target, arrowstyle="-|>", mutation_scale=11, color=color, linewidth=1.3 + 1.6 * r.caught,
                                     linestyle="-" if r.sign else (0, (3, 3)), zorder=2, shrinkA=0, shrinkB=1))
        ax.text(end[0] + 0.33, yy, f"{100 * r.caught:.{0 if r.caught < 0.99 else 1}f}%", ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT)
    for s, yy in sign_at.items():
        action = t[t.sign == s].action.iloc[0]
        box(ax, X["sign"], yy, W["sign"], 0.56, s, BLUE, bold=True)
        box(ax, X["action"], yy, W["action"], 0.56, action, BLUE)
        ax.add_patch(FancyArrowPatch((X["sign"] + W["sign"] / 2, yy), (X["action"] - W["action"] / 2, yy), arrowstyle="-|>", mutation_scale=11,
                                     color=BLUE, linewidth=1.6, shrinkA=0, shrinkB=1))
    box(ax, X["sign"], none_y, W["sign"], 0.5, "No warning sign", RED, bold=True, dashed=True)
    why = next(r.why for r, _ in rows if not r.sign)
    ax.text(X["sign"] + W["sign"] / 2 + 0.15, none_y, textwrap.fill(why, 46), fontsize=8.5, color=TEXT_2, va="center")
    for i, (label, c) in enumerate([("caught 75% of the time or more", GREEN), ("25% to 75%", SERIES[3]), ("under 25%", RED)]):
        ax.plot([0.25 + i * 3.1, 0.6 + i * 3.1], [0.3, 0.3], color=c, lw=3)
        ax.text(0.7 + i * 3.1, 0.3, label, fontsize=9, va="center")
    plots.save(fig, "84_ontology_causes")


def levels(t: pd.DataFrame) -> None:
    fig, ax = canvas(12.2, 6.6, "Where a drive sits, in Backblaze's words and in ISA-95's",
                     "Aligned with ISA-95, not certified against it: each match was checked against two free public sources, and three are judgment calls.")
    ax.text(2.4, 5.5, "Backblaze", ha="center", fontsize=11, fontweight="bold")
    ax.text(5.6, 5.5, "ISA-95", ha="center", fontsize=11, fontweight="bold")
    ax.text(7.0, 5.5, "How sure is the match?", fontsize=11, fontweight="bold")
    y = 4.95
    for i, r in enumerate(t.itertuples()):
        sure = r.note.startswith("Clear")
        color = GREEN if sure else RED if r.note.startswith("No level") else SERIES[3]
        box(ax, 2.4, y, 3.9, 0.56, r.level, BLUE, bold=True, small=r.example)
        box(ax, 5.6, y, 1.7, 0.56, r.isa95, color, bold=True, dashed=not sure)
        ax.plot([4.35, 4.75], [y, y], color=color, lw=1.8, linestyle="-" if sure else (0, (3, 2)))
        ax.text(7.0, y, r.note, fontsize=9.5, va="center", color=TEXT)
        if i:
            ax.add_patch(FancyArrowPatch((2.4, y + 0.48), (2.4, y + 0.28), arrowstyle="-", color=TEXT_2, linewidth=1.2))
        y -= 0.78
    ax.text(0.15, 0.3, "The example is the slot with the most failures. Slots are known only from July 2023.", fontsize=9, color=TEXT_2, va="center")
    plots.save(fig, "85_ontology_levels")


def models(t: pd.DataFrame) -> None:
    num = ["drives", "failures", "afr", "low", "high", "alarmed"]
    t = t.assign(**{c: t[c].astype(float) for c in num}).iloc[::-1].reset_index(drop=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 8.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.05})
    colors = [MFR_COLOR[m] for m in t.maker]
    a.hlines(t.index, t.low, t.high, color=colors, lw=2.2, alpha=0.55)
    a.scatter(t.afr, t.index, color=colors, s=42, zorder=3)
    a.set_yticks(t.index, t.model)
    a.set(xlabel="failures a year per 100 drives, with 95% interval", xlim=(0, None), title="How often it fails")
    b.barh(t.index, 100 * t.alarmed, color=colors, height=0.62)
    for i, r in t.iterrows():
        b.text(100 * r.alarmed + 1.2, i, f"{100 * r.alarmed:.0f}%  of {r.failures:,.0f}", va="center", fontsize=8.5, color=TEXT)
    b.set(xlabel="% of failures with an alarm first", xlim=(0, 122), title="How often it warned first", xticks=range(0, 101, 25))
    a.grid(axis="y", alpha=0.35)
    b.grid(axis="y", visible=False)
    a.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=MFR_COLOR[m], label=m) for m in sorted(t.maker.unique())], loc="lower right")
    fig.suptitle("Models that fail most, and whether they warned", x=0.125, y=0.955, ha="left", fontsize=15, fontweight="bold")
    plots.save(fig, "86_ontology_models")


def slot_history(t: pd.DataFrame) -> None:
    t = t.assign(start=pd.to_datetime(t["from"]), end=pd.to_datetime(t.to))
    n, failed = len(t), int((t.failed == "true").sum())
    fig, ax = plt.subplots(figsize=(12.5, 0.52 * n + 1.9))
    tones = dict(zip(t.model.unique(), [BLUE, ORANGE, GREEN, SERIES[6]]))
    for i, r in t.iterrows():
        y, days = n - 1 - i, (r.end - r.start).days + 1
        ax.barh(y, days, left=r.start, height=0.55, color=tones[r.model])
        dead = r.failed == "true"
        if dead:
            ax.scatter([r.end], [y], marker="X", s=90, color=RED, edgecolor=SURFACE, linewidth=0.8, zorder=4)
        long = f"{days:,} days" if r.startKnown == "true" else f"{days:,} days or more"
        note = f"{long}, then failed" if dead else f"{long}, still running"
        after = r.start > pd.Timestamp("2025-06-01") and not dead
        side = {"ha": "right", "x": r.start - pd.Timedelta(9, "D")} if after else {"ha": "left", "x": r.end + pd.Timedelta(14, "D")}
        ax.text(side["x"], y, note, ha=side["ha"], va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(n - 1, -1, -1), [f"{i + 1}.  {m}" for i, m in enumerate(t.model)])
    ax.set_xlim(pd.Timestamp("2023-06-15"), pd.Timestamp("2026-10-20"))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"One slot, {n} drives, {failed} failures", fontsize=15, pad=26)
    ax.text(0, 1.03, f"{t.place.iloc[0]}. The first drive was already there when locations began to be recorded, in July 2023.",
            transform=ax.transAxes, fontsize=10, color=TEXT_2)
    plots.save(fig, "87_ontology_slot_history")


def draw(results: dict[str, pd.DataFrame]) -> None:
    plots.setup()
    plt.rcParams["axes.axisbelow"] = True
    for name, make in (("1_concepts", concepts), ("2_causes", causes), ("3_levels", levels), ("4_models", models), ("5_slot_history", slot_history)):
        make(results[name])

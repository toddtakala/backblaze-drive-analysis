"""Why does a slot's next drive fail so often? An Ishikawa (fishbone) diagram, with the evidence for each possible cause.

    python scripts/cause_diagram.py          # figure 82 and reports/tables/repeat_failure_causes.csv

A fishbone lists what could cause a problem, so it may hold causes the data can't test, as long as each says so. The causes and their
statuses are judgments, made from the location study and written down here; every number is read from that study's results, and the
checks in STILL_TRUE stop the script if new results no longer support a status. docs/repeat-failures.md explains the reading.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbrel.paths import REPORTS, TABLES  # noqa: E402

STATUS = {"supported": "Supported by the data", "hint": "A hint, not proof", "not supported": "Doesn't explain it",
          "open": "Tested, but can't tell", "not recorded": "Not recorded in this data"}
PROBLEM = "after a failure"
TESTED = {"heat": "not supported", "connection": "not supported", "batch": "open", "writing": "open"}      # repeat_failure_tests.py's verdicts


def numbers() -> dict:
    """The study's results that the diagram quotes."""
    loc, split, price = (json.loads((REPORTS / f"{n}.json").read_text()) for n in ("location", "slot_pull_split", "slot_repricing"))
    tests = json.loads((REPORTS / "repeat_failure_tests_7.json").read_text())
    later = json.loads((REPORTS / "repeat_failure_tests_30.json").read_text())
    bad = pd.read_csv(TABLES / "location_bad_slots.csv")
    worst = bad[bad.O >= 4]
    memory = loc["slot_memory"]
    two = split["two_way"]["all follow-up"]
    return {
        "all": memory["rate_ratio_vs_refresh"][PROBLEM], "no_pod_term": memory["rate_ratio_vs_refresh_without_pod_term"][PROBLEM],
        "left": memory["rate_ratio_vs_refresh"]["after a drive left"], "left_failures": memory["failures"]["after a drive left"],
        "without_bad": loc["slot_memory_without_bad_slots"]["rate_ratio_vs_refresh"][PROBLEM],
        "bad": loc["bad_slots"]["slots"], "bad_expected": loc["bad_slots"]["slots_ge_threshold_expected"],
        "worst": len(worst), "worst_mixed": int((worst.models >= 2).sum()), "position": loc["slot_position"]["row3_over_row0"],
        "pulled": two["after a failure: pulled"], "not_pulled": two["after a failure: not pulled"],
        "first_month": price["excess"][PROBLEM]["0-29 d"], "tests": {k: tests[k] for k in TESTED}, "verdicts_from_day_30": {k: later[k]["verdict"] for k in TESTED},
    }


def causes(n: dict) -> list[dict]:
    """One row per possible cause: branch, cause, status, evidence (one short line for the picture), and what would settle it."""
    r = lambda k: f"{n[k]['rr']:.1f}×"  # noqa: E731
    t, new = n["tests"], "refresh or new pod"
    left_of = lambda k: f"{t[k]['ratio_without']:.1f}×, or {t[k]['ratio_with']:.1f}× with it held equal"  # noqa: E731
    fill, link = t["writing"]["median_share_of_capacity_written"], t["connection"]["share_with_new_errors"]
    rows = [
        ("Machine", "A fault that stays in the slot", "supported", f"{n['bad']} slots failed 3+ times; {n['bad_expected']:.0f} by chance",
         f"Move the drives of the {n['bad']} worst slots to other slots, and see whether the failures follow the drive or stay"),
        ("Machine", "Something the whole pod shares", "supported", f"{r('no_pod_term')} before allowing for the pod",
         "Inspect the pods with the most failures for their drives' age"),
        ("Machine", "Power, backplane or contacts", "not recorded", "No reading shows these",
         "Test the connector and power at each repeat slot, and record the result"),
        ("Machine", "Errors on the data link", TESTED["connection"], f"New errors on only {link[PROBLEM]:.1%} of drives",
         f"Little: it can matter in a few slots, since new pods show it on {link[new]:.2%} of drives"),
        ("Machine", "The slot's place in the pod", "not supported", f"Last quarter of slots: only {n['position']['est']:.2f}×", "Nothing: too small to matter here"),
        ("Material", "The drive model", "not supported", "Same model compared throughout", "Nothing: already allowed for"),
        ("Material", "A bad production batch", TESTED["batch"], left_of("batch"), "Build dates or lot numbers of the drives, which aren't published"),
        ("Material", "Refurbished replacement drives", "not recorded", "Can't be told from new ones", "Record whether each replacement was new or refurbished"),
        ("Method", "Swapped, but the fault stayed", "hint", f"{r('pulled')} after an early pull, {r('not_pulled')} after others",
         "Test returned drives: a good drive points to the slot"),
        ("Method", "Handling during the swap", "hint", f"{r('first_month')} in the first 30 days", "Record who swapped the drive, when and how"),
        ("Method", "Filling the new drive at once", TESTED["writing"], f"First week: {fill[PROBLEM]:.0%} of it written, against {fill[new]:.0%}",
         "Refill some replacements slowly, and compare"),
        ("Method", "Being swapped in alone", "open", f"{r('left')} after a healthy drive ({n['left_failures']} failures)", "Wait for more swaps of healthy drives"),
        ("Measurement", "A removal counted as a failure", "not recorded", "The data has one mark for both", "Record why each drive was removed"),
        ("Measurement", "A closer watch on that slot", "not recorded", "Would find more failures there", "Record what started each removal"),
        ("Environment", "Heat", TESTED["heat"], left_of("heat"), "Nothing: these drives run no hotter than their neighbors"),
        ("Environment", "Vibration", "not recorded", "No reading in this data", "Measure it at the repeat slots"),
        ("People", "Training or experience", "not recorded", "No technician in this data", "Record who did the swap"),
        ("People", "Work order or slot mix-up", "not recorded", "No work orders in this data", "Check the slot on the work order against the slot that changed"),
    ]
    return [dict(zip(("branch", "cause", "status", "evidence", "what_would_settle_it"), x)) for x in rows]


# What each judged status rests on. If new results break one, the diagram must be thought through again, not just redrawn.
STILL_TRUE = {
    "replacements after a failure fail more often": lambda n: n["all"]["lo"] > 1,
    "more slots fail repeatedly than chance gives": lambda n: n["bad"] > 1.5 * n["bad_expected"],
    "different models failed in most of the worst slots": lambda n: n["worst_mixed"] > n["worst"] / 2,
    "the pod explains a little": lambda n: n["no_pod_term"]["rr"] > n["all"]["rr"],
    "the place in the pod matters little": lambda n: n["position"]["est"] < 1.3,
    "early pulls leave less behind than other failures": lambda n: n["pulled"]["rr"] < n["not_pulled"]["rr"],
    "the first month is the worst": lambda n: n["first_month"]["rr"] > n["all"]["rr"],
    "healthy drives' replacements are not clearly worse": lambda n: n["left"]["lo"] < 1 < n["left"]["hi"],
    "the four tests still give the same verdicts": lambda n: {k: v["verdict"] for k, v in n["tests"].items()} == TESTED == n["verdicts_from_day_30"],
    "these drives run no hotter than their neighbors": lambda n: n["tests"]["heat"]["above_pod"][PROBLEM] < 0.5,
}


def check(n: dict) -> None:
    broken = [k for k, ok in STILL_TRUE.items() if not ok(n)]
    if broken:
        raise SystemExit("the results no longer support the diagram; rethink these: " + "; ".join(broken))


def draw(rows: list[dict], n: dict):
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, SURFACE, TEXT, TEXT_2, save, setup

    setup()
    look = {"supported": (SERIES[5], "o", True), "hint": (SERIES[3], "D", True), "not supported": (SERIES[7], "X", True),
            "open": (SERIES[0], "s", False), "not recorded": (NEUTRAL, "o", False)}
    fig, ax = plt.subplots(figsize=(17.5, 9.8))
    ax.set(xlim=(0, 178), ylim=(-38, 61))
    ax.axis("off")
    bone = dict(color=TEXT_2, solid_capstyle="round", zorder=1)
    ax.annotate("", xy=(148.5, 0), xytext=(3, 0), arrowprops=dict(arrowstyle="-|>,head_width=.5,head_length=.9", color=TEXT_2, lw=3.5, shrinkA=0, shrinkB=0))
    ax.text(162.5, 0, f"A new drive put in a\nfailed drive's slot\nfails {n['all']['rr']:.1f}× as often\nas one in a new pod\n\n({n['all']['lo']:.1f} to {n['all']['hi']:.1f}×)", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=TEXT, linespacing=1.35, bbox=dict(boxstyle="round,pad=.8", fc=SURFACE, ec=SERIES[7], lw=2.2))
    top, bottom = ["Machine", "Method", "Material"], ["Measurement", "Environment", "People"]
    for side, names in ((1, top), (-1, bottom)):
        for k, name in enumerate(names):
            foot, lean, reach = 51 + 47 * k, 9 if side > 0 else 6, 48 if side > 0 else 25
            tip = foot - lean
            ax.plot([tip, foot], [side * reach, 0], lw=2.4, **bone)
            ax.text(tip, side * (reach + 2.6), name, ha="center", va="center", fontsize=14, fontweight="bold", color=TEXT)
            mine = [r for r in rows if r["branch"] == name]
            for i, r in enumerate(mine):
                y = side * (reach - 6.5 - i * 8.6)
                x = tip + lean * (1 - abs(y) / reach)
                left = x - 40.5
                color, marker, filled = look[r["status"]]
                ax.plot([left + 1.0], [y + 1.0], marker=marker, ms=9.5, mfc=color if filled else SURFACE, mec=color, mew=2, ls="", zorder=3)
                ax.text(left + 3.2, y + 1.0, r["cause"], ha="left", va="center", fontsize=10.8, fontweight="bold", color=TEXT)
                ax.text(left + 3.2, y - 1.5, r["evidence"], ha="left", va="center", fontsize=9.3, color=TEXT_2)
                yy = y - 3.3
                ax.plot([left, tip + lean * (1 - abs(yy) / reach)], [yy, yy], lw=1.1, **bone)
    for i, (s, words) in enumerate(STATUS.items()):
        color, marker, filled = look[s]
        ax.plot([3 + 35 * i], [-36.5], marker=marker, ms=9.5, mfc=color if filled else SURFACE, mec=color, mew=2, ls="")
        ax.text(5 + 35 * i, -36.5, words, va="center", fontsize=10.8, color=TEXT)
    ax.text(0, 59, "Why does the next drive in the same slot fail so often?", fontsize=17, fontweight="bold", color=TEXT, va="center")
    ax.text(0, 55.4, "Possible causes, marked by what the drive data says about each. None is proven: that takes maintenance records.", fontsize=11.5, color=TEXT_2, va="center")
    return save(fig, "82_repeat_failure_causes")


def main() -> None:
    n = numbers()
    check(n)
    rows = causes(n)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / "repeat_failure_causes.csv", index=False)
    print(draw(rows, n))
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()

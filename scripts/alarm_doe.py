"""A designed experiment on the SMART alarm rule's settings: six two-level factors, every combination, in every past year.

    PYTHONPATH=src python scripts/alarm_doe.py            # effects, the rule they pick, its check on held-out quarters; figure 89
    PYTHONPATH=src python scripts/alarm_doe.py --tables   # the write-up's tables, as Markdown

This is a computer experiment: the factors are settings of the rule, which this study controls, not anything done to a
drive. Each run is one rule, scored on the same drives as scripts/ab_test.py: those in service on 30 September
with no signal in the 30 days before. The response is cost per 1,000 drives over the following year, a swap on the
first alarm costing 1 and a failure with no earlier alarm costing 10. The year is the block. A run's result is exact
given its year, so run order is not randomized and the only error term is the year-to-year spread.

Six years screen the factors (Oct 2017 - Sep 2023). The rule they pick is then compared with the rule in use on the
three years after, which played no part in picking it. scripts/ab_test.py takes its arm B from here: the pick, or, if
the pick is the rule already in use, the rule this study recommended earlier.

Writes reports/alarm_doe.json, reports/tables/alarm_doe_{runs,effects,horizon,check}.csv and reports/figures/89_alarm_doe.png.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
import ab_test  # noqa: E402
from bbrel import abtest, doe  # noqa: E402
from bbrel.paths import FIGURES, REPORTS, TABLES  # noqa: E402

# name, the rule's key, the low (-1) and high (+1) setting and what each means
FACTORS = [
    ("pending", "pending_min", 1, 8, "any pending sector", "8 or more"),
    ("uncorrectable", "uncorrectable", False, True, "ignored", "listened to"),
    ("reallocated", "realloc", False, True, "ignored", "listened to"),
    ("timeouts", "timeout", False, True, "ignored", "listened to"),
    ("CRC", "crc", False, True, "ignored", "listened to"),
    ("two days", "two_days", False, True, "alarm on the first day", "only if it holds two days"),
]
NAMES = [f[0] for f in FACTORS]
SCREEN = 6                                                 # the first six years pick the rule; the last three check it
GENERATORS = {"CRC": ("pending", "uncorrectable", "reallocated"), "two days": ("uncorrectable", "reallocated", "timeouts")}   # a 16-run fraction
EARLIER_PICK = {**abtest.RULE_A, "realloc": True}          # the rule this study recommended before, on catch rate


def rule_of(levels) -> dict:
    return {key: (hi if level > 0 else lo) for (_, key, lo, hi, _, _), level in zip(FACTORS, levels)}


def levels_of(rule: dict) -> list[int]:
    return [1 if rule[key] == hi else -1 for _, key, _, hi, _, _ in FACTORS]


def pick(y: np.ndarray, design: np.ndarray, current: list[int]) -> tuple[int, pd.DataFrame, np.ndarray]:
    """The run the active terms predict cheapest, leaving every factor without an active term at the level in use."""
    table = doe.effects(y, design, NAMES)
    predicted = doe.predict(design, NAMES, table, y.mean())
    used = {f for t in table[table.active].term for f in t.split(" × ")}
    allowed = np.array([all(row[j] == current[j] for j, n in enumerate(NAMES) if n not in used) for row in design])
    return int(np.flatnonzero(allowed)[np.argmin(predicted[allowed])]), table, predicted


def run() -> None:
    design = doe.full_factorial(len(FACTORS))
    rules = [rule_of(row) for row in design]
    current = levels_of(abtest.RULE_A)
    in_use, earlier = rules.index(abtest.RULE_A), rules.index(EARLIER_PICK)
    labels = [f"{a} to {b}" for a, b in ab_test.YEARS]
    y, by_horizon, by_ratio, kept = [], [], {5: [], 20: []}, []
    for freeze, end in ab_test.YEARS:
        o = ab_test.window(freeze, end)
        fail = ab_test.day(o.fail)
        alarms = [abtest.alarm_day(o, r) for r in rules]
        y.append([1000 * abtest.cost(a, fail).mean() for a in alarms])
        by_horizon.append([[1000 * abtest.cost(a, fail, t).mean() for a in alarms] for t in ab_test.look_days(freeze)])
        for ratio in by_ratio:
            by_ratio[ratio].append([1000 * abtest.cost(a, fail, cost_ratio=ratio).mean() for a in alarms])
        kept.append((o, fail, alarms))
        print(freeze, end, f"{len(o):,} drives", flush=True)
    y, by_horizon = np.array(y), np.array(by_horizon)                       # years x runs; years x looks x runs
    runs = pd.DataFrame(design, columns=NAMES)
    for label, col in zip(labels, y):
        runs[label] = col
    runs["screen_mean"], runs["check_mean"] = y[:SCREEN].mean(axis=0), y[SCREEN:].mean(axis=0)

    winner, table, predicted = pick(y[:SCREEN], design, current)
    runs["predicted"] = predicted
    part = doe.fraction(design, NAMES, GENERATORS)
    small = doe.effects(y[:SCREEN][:, part], design[part], NAMES, order=1)
    table["effect_16_runs"] = table.term.map(dict(zip(small.term, small.effect)))

    horizon = []
    for k, t in enumerate((3, 6, 9, 12)):
        main = doe.effects(by_horizon[:SCREEN, k, :], design, NAMES, order=1)
        horizon += [{"months": t, "term": r.term, "effect": r.effect, "lo": r.lo, "hi": r.hi, "active": bool(r.active)} for r in main.itertuples()]
    horizon = pd.DataFrame(horizon)

    def check_of(run: int) -> pd.DataFrame:
        rows = []
        for (o, fail, alarms), label in list(zip(kept, labels))[SCREEN:]:
            p = abtest.paired(abtest.cost(alarms[in_use], fail), abtest.cost(alarms[run], fail))
            rows.append({"year": label, "drives": len(o), "in_use_per_1000": 1000 * abtest.cost(alarms[in_use], fail).mean(),
                         "other_per_1000": 1000 * abtest.cost(alarms[run], fail).mean(), "diff_per_1000": 1000 * p["diff"], "se_per_1000": 1000 * p["se"], "z": p["z"]})
        return pd.DataFrame(rows)

    held = y[SCREEN:].mean(axis=0)
    # the challenger for the A/B test: the experiment's pick, unless it picks the rule in use; then the rule this study recommended before
    if winner != in_use:
        challenger, why = winner, "the rule a designed experiment on six past years picked, checked on the three years after (docs/alarm-doe.md)"
    else:
        challenger, why = earlier, ("the rule this study recommended earlier on catch rate; a designed experiment on six past years found no setting that beats "
                                    "the rule in use, and found this one costs more (docs/alarm-doe.md)")
    check = check_of(challenger)
    diff = float(runs.screen_mean[challenger] - runs.screen_mean[in_use])
    expected = f"rule B {'costs more' if diff > 0 else 'costs less'} over a year: {diff:+.1f} per 1,000 drives on the six screening years, {check.diff_per_1000.mean():+.1f} on the three after"

    TABLES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(TABLES / "alarm_doe_runs.csv", index_label="run")
    table.to_csv(TABLES / "alarm_doe_effects.csv", index=False)
    horizon.to_csv(TABLES / "alarm_doe_horizon.csv", index=False)
    check.to_csv(TABLES / "alarm_doe_check.csv", index=False)

    def about(run: int) -> dict:
        return {"run": int(run), "rule": rules[run], "in_words": abtest.describe_rule(rules[run]), "screen_mean": float(runs.screen_mean[run]),
                "screen_rank": int((runs.screen_mean < runs.screen_mean[run]).sum() + 1), "check_mean": float(held[run]),
                "check_rank": int((held < held[run]).sum() + 1), "changed_from_in_use": [n for n, a, b in zip(NAMES, current, design[run]) if a != b]}

    summary = {
        "factors": [{"name": n, "low": lo_w, "high": hi_w} for n, _, _, _, lo_w, hi_w in FACTORS],
        "runs": len(design), "years": len(labels), "screen_years": labels[:SCREEN], "check_years": labels[SCREEN:],
        "grand_mean": float(y[:SCREEN].mean()), "terms_tested": len(table), "active_count": int(table.active.sum()),
        "active": table[table.active].sort_values("effect", key=abs, ascending=False)[["term", "effect", "lo", "hi", "blocks_same_sign"]].to_dict("records"),
        "in_use": about(in_use), "winner": {**about(winner), "predicted": float(predicted[winner])}, "earlier_pick": about(earlier),
        "best_on_screen": about(int(runs.screen_mean.idxmin())), "best_on_check": about(int(held.argmin())),
        "challenger": {**about(challenger), "why": why, "expected": expected,
                       "check": {"diff_per_1000": float(check.diff_per_1000.mean()), "years_cheaper": int((check.diff_per_1000 < 0).sum()), "years": len(check),
                                 "smallest_abs_z": float(check.z.abs().min())}},
        "by_cost_ratio": {str(ratio): about(pick(np.array(v)[:SCREEN], design, current)[0]) for ratio, v in by_ratio.items()},
        "fraction": {"runs": int(part.sum()), "generators": {k: " × ".join(v) for k, v in GENERATORS.items()},
                     "main_effects": [{"term": r.term, "full": r.effect, "fraction": r.effect_16_runs, "active": bool(r.active)} for r in table[table.factors == 1].itertuples()]},
    }
    (REPORTS / "alarm_doe.json").write_text(json.dumps(summary, indent=1) + "\n")
    figure(table, horizon)
    print(json.dumps({k: summary[k] for k in ("active", "in_use", "winner", "earlier_pick", "best_on_check", "challenger", "by_cost_ratio")}, indent=1))


def figure(table: pd.DataFrame, horizon: pd.DataFrame) -> None:
    from bbrel import plots
    plt = plots.plt
    plots.setup()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    top = table.reindex(table.effect.abs().sort_values(ascending=False).index).head(12).iloc[::-1]
    y = np.arange(len(top))
    colors = [plots.SERIES[0] if a else plots.NEUTRAL for a in top.active]
    left.hlines(y, top.lo, top.hi, colors=colors, linewidth=2.4)
    left.scatter(top.effect, y, color=colors, s=34, zorder=3)
    left.axvline(0, color=plots.NEUTRAL, linewidth=1.2)
    left.set_yticks(y, top.term, fontsize=9)
    left.set_xlabel("effect on cost per 1,000 drives a year (high setting minus low)")
    left.set_title(f"The 12 largest effects, with 95 % intervals from {SCREEN} years")
    left.set_xlabel("effect on cost per 1,000 drives a year (high setting minus low)\nblue: still clear of zero when the interval is widened for 21 terms")
    left.grid(axis="y", visible=False)

    nudge = {"two days": 5, "CRC": -5}
    for i, name in enumerate(NAMES):
        g = horizon[horizon.term == name]
        right.plot(g.months, g.effect, marker="o", markersize=4, color=plots.SERIES[i % len(plots.SERIES)], label=name)
        right.annotate(name, (12, g.effect.iloc[-1]), xytext=(6, nudge.get(name, 0)), textcoords="offset points", va="center", fontsize=8.5, color=plots.SERIES[i % len(plots.SERIES)])
    right.axhline(0, color=plots.NEUTRAL, linewidth=1.2)
    right.set_xticks([3, 6, 9, 12])
    right.set_xlim(2.5, 14.6)
    right.set_xlabel("months the rule has run")
    right.set_ylabel("effect on cost per 1,000 drives")
    right.set_title("Effects change with how long you watch")
    right.grid(axis="x", visible=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "89_alarm_doe.png")
    plt.close(fig)


def tables() -> None:
    s = json.loads((REPORTS / "alarm_doe.json").read_text())
    table, check, horizon = pd.read_csv(TABLES / "alarm_doe_effects.csv"), pd.read_csv(TABLES / "alarm_doe_check.csv"), pd.read_csv(TABLES / "alarm_doe_horizon.csv")
    print("| Term | Effect on cost per 1,000 | 95 % interval | Years with that sign | From 16 runs |\n|---|---|---|---|---|")
    for r in table.reindex(table.effect.abs().sort_values(ascending=False).index).head(12).itertuples():
        small = "" if pd.isna(r.effect_16_runs) else f"{r.effect_16_runs:+.2f}"
        print(f"| {'**' + r.term + '**' if r.active else r.term} | {r.effect:+.2f} | {r.lo:+.2f} to {r.hi:+.2f} | {r.blocks_same_sign} of {SCREEN} | {small} |")
    wide = horizon.pivot(index="term", columns="months", values="effect").reindex(NAMES)
    print("\n| Setting | 3 months | 6 months | 9 months | 12 months |\n|---|---|---|---|---|")
    for name, r in wide.iterrows():
        print(f"| {name} | " + " | ".join(f"{v:+.2f}" for v in r) + " |")
    print("\n| Year | Drives | Rule in use | Challenger | Difference | z |\n|---|---|---|---|---|---|")
    for r in check.itertuples():
        print(f"| {r.year} | {r.drives:,} | {r.in_use_per_1000:.2f} | {r.other_per_1000:.2f} | {r.diff_per_1000:+.2f} | {r.z:+.1f} |")
    print(json.dumps({k: s[k] for k in ("in_use", "winner", "earlier_pick", "best_on_screen", "best_on_check", "challenger", "by_cost_ratio", "active_count", "terms_tested", "grand_mean")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--figure", action="store_true", help="redraw figure 89 from the tables")
    args = ap.parse_args()
    if args.figure:
        figure(pd.read_csv(TABLES / "alarm_doe_effects.csv"), pd.read_csv(TABLES / "alarm_doe_horizon.csv"))
    else:
        tables() if args.tables else run()

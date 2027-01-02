"""A replacement threshold from the cost over the drive's remaining life, not the month's risk.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/life_threshold_study.py
    PYTHONPATH=src python scripts/life_threshold_study.py --figure       # redraw figure 50 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/life_threshold_study.py --figure

Follow-up to risk_policy_study.py. There, the decision rule "replace when the 30-day failure risk
exceeds 1 / cost ratio" was too cautious, and a calibrated model (the landmark Cox) made it worse. The rule prices
only the month: a swap also removes every failure the drive would have had later.

What a swap is worth follows from how the simulation books an alarm (policy_sim.params_from_alarms): it catches a
failure if the drive fails within the link L after it (365 days in the main design, 90 in the sensitivity design),
turning a failure (cost ratio c) into a planned swap (1); otherwise it is a false alarm and costs 1. The new drive
in the slot can itself fail within L. So, for a drive in state x today:

    keep:  c * P(fail within L | x)          swap:  1 + c * P_new(L)
    swap when  P(fail within L | x)  >=  1 / c + P_new(L)                       (the life rule)

P(fail within L | x) needs a model of the risk over L, not 30 days. Two are compared:

    landmark Cox   landmark_study.py's model fitted directly on an L-day window, on the design's training landmarks
                   with a full L days of follow-up
    survival model risk_policy_study.py's model (Weibull baseline, SMART state held fixed), over L days

Each is measured on a grid of thresholds on its own L-day risk, plus the life rule's thresholds, and run through
policy_sim.simulate as in risk_policy_study.py. Compared with that study's 30-day decision rule and its best
threshold in hindsight (reports/tables/risk_policy_summary.csv, same slots and seeds).

Writes reports/tables/life_threshold_*.csv and reports/life_threshold.json; caches alarm days in data/survival/.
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

from bbrel import forecast as fc  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
GRID = [float(x) for x in np.geomspace(2e-3, 0.9, 44)]
ALARMS = {"landmark": "lmk_first", "survival": "risk_first"}
NAMES = {"landmark": "landmark Cox", "survival": "survival model"}
PREVALENT_MAX = 0.01      # figure: thresholds where at most this share of drives alarm on their first day


def p_new(new_curve: np.ndarray, days: int) -> float:
    """Chance that a new drive put in the slot fails within `days`."""
    return float(1 - np.exp(-np.interp(days / 365.25, ps._AGES, new_curve)))


def life_rule(cr: float, pn: float) -> float:
    return 1 / cr + pn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 50")
    if ap.parse_args().figure:
        return figure()
    fd = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
    slots = ps.build_slots(fd, rp.FREEZE)
    curves = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)

    alarm_rows, rows, picks, out = [], [], [], {}
    for design, (train, window, L) in rp.DESIGNS.items():
        pn = p_new(new_curve, L)
        rules = {cr: life_rule(cr, pn) for cr in rp.COST_RATIOS}
        thresholds = sorted(set(GRID) | set(rules.values()))
        beta, params, weib, fitted = rp.design_models(train)
        lm_model = rp.fit_landmark(design, weib, w=L)
        fitted["landmark_cox"] = lm_model.pop("fit")
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_life.parquet"
        if not p.exists():
            sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, thresholds, L,
                            landmark=lm_model).to_parquet(p)
        a = pd.read_parquet(p)
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        rule = ps.params_from_alarms(*args, a.rule_first.to_numpy(float), L)
        mon = {m: [ps.params_from_alarms(*args, a[f"{col}_{k}"].to_numpy(float), L) for k in range(len(thresholds))]
               for m, col in ALARMS.items()}
        alarm_rows += [{"design": design, **rp.describe(rule, "SMART rule")}]
        alarm_rows += [{"design": design, **rp.describe(q, m, t)} for m in mon for q, t in zip(mon[m], thresholds)]
        print(f"{design}: {len(a):,} drives, {rule.failures:,} failures; new-drive risk within {L} days {pn:.4f}; "
              f"SMART rule catch {rule.catch:.3f}, false alarms {rule.false_alarm_rate:.4f}", flush=True)
        for cr in rp.COST_RATIOS:
            ts = ps.t_star_table(life, cr)
            sim = lambda q, pol, label: rows.append(
                {"design": design, **rp.run(slots, curves, new_curve, ts, q, pol, label, cr)})
            sim(rule, "run to failure", "run to failure")
            sim(rule, "monitoring", "monitoring: SMART rule")
            k_rule = thresholds.index(rules[cr])
            for m, qs in mon.items():
                c1 = [ps.cost(ps.summarize(ps.simulate(slots, curves, new_curve, ts, q, "monitoring", rp.HORIZON_Y,
                                                       seed=0), len(slots), "monitoring", rp.HORIZON_Y), cr).sum()
                      for q in qs]
                k_best = int(np.argmin(c1))
                sim(qs[k_rule], "monitoring", f"monitoring: {NAMES[m]}, life rule")
                sim(qs[k_best], "monitoring", f"monitoring: {NAMES[m]}, best in hindsight")
                if m == "landmark":
                    sim(qs[k_rule], "age + monitoring", f"age + monitoring: {NAMES[m]}, life rule")
                for kind, k in (("life rule", k_rule), ("best in hindsight", k_best)):
                    picks.append({"design": design, "cost_ratio": cr, "pick": kind,
                                  **rp.describe(qs[k], m, thresholds[k])})
        out[design] = {"model": fitted, "alarm_window": list(window), "link_d": L, "new_drive_risk": pn,
                       "life_rule_thresholds": {str(k): v for k, v in rules.items()},
                       "rule": rp.describe(rule, "SMART rule"), "drives_measured": int(len(a))}

    res = pd.DataFrame(rows)
    key = res.design + "|" + res.cost_ratio.astype(str)
    rtf = res[res.policy == "run to failure"].set_index(key[res.policy == "run to failure"])
    res["cost_vs_rtf"] = res.cost / key.map(rtf.cost)
    res["unplanned_vs_rtf"] = res.unplanned_failures / key.map(rtf.unplanned_failures)

    # the 30-day results of risk_policy_study.py, same slots and seeds: run to failure and the SMART rule must agree
    old = pd.read_csv(TABLES / "risk_policy_summary.csv")
    for pol in ("run to failure", "monitoring: SMART rule"):
        a_ = res[res.policy == pol].set_index(["design", "cost_ratio"]).cost
        b_ = old[old.policy == pol].set_index(["design", "cost_ratio"]).cost
        assert np.allclose(a_.sort_index(), b_.loc[a_.index].sort_index()), pol

    TABLES.mkdir(exist_ok=True)
    pd.DataFrame(alarm_rows).to_csv(TABLES / "life_threshold_alarms.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "life_threshold_thresholds.csv", index=False)
    res.to_csv(TABLES / "life_threshold_summary.csv", index=False)
    for design in rp.DESIGNS:
        base = res[(res.design == design) & (res.cost_ratio == rp.BASE_COST_RATIO)].set_index("policy")
        out[design]["base"] = base.drop(columns=["design", "cost_ratio"]).round(4).to_dict("index")
    out |= {"grid": GRID, "freeze": rp.FREEZE, "horizon_y": rp.HORIZON_Y, "seeds": rp.SEEDS,
            "slots": int(len(slots)), "base_cost_ratio": rp.BASE_COST_RATIO, "cost_ratios": list(rp.COST_RATIOS)}
    Path("reports/life_threshold.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(res.pivot_table(index=["design", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())
    print(pd.DataFrame(picks)[["design", "cost_ratio", "alarm", "pick", "threshold", "catch", "false_alarm_rate",
                               "lead_median_d"]].round(4).to_string(index=False))
    figure()


def figure() -> None:
    """50: the life rule against the 30-day decision rule and the SMART rule."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    res = pd.read_csv(TABLES / "life_threshold_summary.csv")
    old = pd.read_csv(TABLES / "risk_policy_summary.csv")
    picks = pd.read_csv(TABLES / "life_threshold_thresholds.csv")
    al = pd.read_csv(TABLES / "life_threshold_alarms.csv")
    al30 = pd.read_csv(TABLES / "risk_policy_alarms.csv")
    info = json.loads(Path("reports/life_threshold.json").read_text())
    main_d, alt_d = list(rp.DESIGNS)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))
    cr = np.array(rp.COST_RATIOS)

    # a, b: cost against the cost ratio
    lines = [(res, "monitoring: SMART rule", "SMART rule", SERIES[1], "-", "s"),
             (old, "monitoring: risk, decision rule", "30-day risk > 1 / ratio (survival model)", NEUTRAL, "-", "o"),
             (res, "monitoring: landmark Cox, life rule", "life rule, landmark Cox", SERIES[2], "-", "D"),
             (res, "monitoring: survival model, life rule", "life rule, survival model", SERIES[0], "-", "^"),
             (res, "monitoring: landmark Cox, best in hindsight", "landmark Cox, best threshold in hindsight",
              SERIES[2], ":", None)]
    for ax, d in ((axes[0, 0], main_d), (axes[0, 1], alt_d)):
        for tab, pol, label, color, ls, mk in lines:
            g = tab[(tab.design == d) & (tab.policy == pol)].sort_values("cost_ratio")
            ax.plot(g.cost_ratio, 100 * g.cost_vs_rtf, ls, color=color, marker=mk, ms=5, lw=2, label=label)
        ax.axhline(100, color=TEXT_2, lw=1, ls=":")
        ax.set_xscale("log")
        plain_log_ticks(ax, list(rp.COST_RATIOS))
        ax.set_ylim(40, 150)
        ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
        ax.set_ylabel("Cost over 5 years, % of run to failure")
        ax.set_title(d, fontsize=10)
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    off = res[(res.design == alt_d) & (res.policy == "monitoring: SMART rule") & (res.cost_vs_rtf > 1.5)]
    if len(off):
        axes[0, 1].text(0.03, 0.04, "SMART rule off the scale: " + ", ".join(
            f"{100 * v:.0f}% at {c}:1" for c, v in zip(off.cost_ratio, off.cost_vs_rtf)),
            transform=axes[0, 1].transAxes, va="bottom", fontsize=7.5, color=TEXT_2)

    # c: the life rule's threshold against the best in hindsight
    ax = axes[1, 0]
    for d, ls in ((main_d, "-"), (alt_d, "--")):
        rule = info[d]["life_rule_thresholds"]
        ax.plot(cr, [rule[str(c)] for c in cr], ls, color=TEXT_2, lw=1.5,
                label=f"life rule: 1 / ratio + new-drive risk, {d.split(',')[0]}")
        for m, color, mk in (("landmark", SERIES[2], "D"), ("survival", SERIES[0], "^")):
            g = picks[(picks.design == d) & (picks.alarm == m) & (picks.pick == "best in hindsight")]
            g = g.sort_values("cost_ratio")
            ax.plot(g.cost_ratio, g.threshold, mk, color=color, ms=7, mfc=color if ls == "-" else "none", mew=1.5,
                    label=f"best in hindsight, {NAMES[m]}, {d.split(',')[0]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, list(rp.COST_RATIOS))
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_ylim(0.008, 1.2)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("Threshold on the risk of failing within the link")
    ax.set_title("Where the rule puts the threshold, and where it should be", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)

    # d: catch against false alarms, main design
    ax = axes[1, 1]
    for tab, alarm, label, color, ls in ((al, "landmark", "landmark Cox, 365-day risk", SERIES[2], "-"),
                                         (al, "survival", "survival model, 365-day risk", SERIES[0], "-"),
                                         (al30, "risk", "survival model, 30-day risk", SERIES[0], ":")):
        g = tab[(tab.design == main_d) & (tab.alarm == alarm)].sort_values("threshold", ascending=False)
        g = g[g.prevalent_alarms <= PREVALENT_MAX * info[main_d]["drives_measured"]]   # most drives alarm on day 1
        ax.plot(g.false_alarm_rate, 100 * g.catch, ls, color=color, lw=2, label=label, marker="." if ls == "-" else None, ms=7)
    for m, color in (("landmark", SERIES[2]), ("survival", SERIES[0])):
        k = picks[(picks.design == main_d) & (picks.alarm == m) & (picks.pick == "life rule")
                  & (picks.cost_ratio == rp.BASE_COST_RATIO)].iloc[0]
        ax.plot(k.false_alarm_rate, 100 * k.catch, "D", mfc="none", mec=color, ms=9, mew=1.6,
                label=f"life rule at {rp.BASE_COST_RATIO}:1, {NAMES[m]}")
    rl = al[(al.design == main_d) & (al.alarm == "SMART rule")].iloc[0]
    ax.plot(rl.false_alarm_rate, 100 * rl.catch, "s", color=SERIES[1], ms=8, label="SMART rule")
    ax.set_xscale("log")
    plain_log_ticks(ax, [0.001, 0.003, 0.01, 0.03, 0.1])
    ax.set_ylim(0, None)
    ax.set_xlabel("False alarms per drive-year (healthy drives replaced)")
    ax.set_ylabel("% of failures caught in time")
    ax.set_title(f"Ranking: the alarms, {main_d}", fontsize=10)
    ax.text(0.98, 0.03, "a dot is one threshold; drives alarming on their first day\nare left out of false alarms, so a curve can step back", transform=ax.transAxes,
            ha="right", fontsize=7, color=TEXT_2)
    ax.legend(fontsize=7.5, loc="upper left")
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "50_life_threshold")


if __name__ == "__main__":
    main()

"""The remaining-life model's risk over the link, as a replacement trigger.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/remaining_life_trigger_study.py
    PYTHONPATH=src python scripts/remaining_life_trigger_study.py --figure       # redraw figure 53 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/remaining_life_trigger_study.py --figure

Follow-up to remaining_life_study.py (figure 52). That model's risk is on the right level in the three-year test and
ranks better than the survival model's, which is what each earlier trigger lacked: the landmark Cox model was
calibrated but ranked less well, and the survival model ranked well but needed recalibrating
(recalibrated_trigger_study.py). Here its risk of failing within the link L, recomputed daily from that day's
SMART state (survival.first_alarms with `remaining`), drives the policy simulation with the life rule

    swap when P(fail within L) >= 1 / cost ratio + P_new(L)

applied with no recalibration, and with the best threshold in hindsight (44-point grid, life_threshold_study.GRID).
The model for each design is remaining_life_study.design_model: training ends 2022-09-30 for the three-year test
and 2025-09-30 for the one-year test. Same slots, seeds and drives as life_threshold_study.py, whose run-to-failure
and SMART-rule costs must be reproduced.

Writes reports/tables/rl_trigger_*.csv and reports/rl_trigger.json; caches alarm days in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import life_threshold_study as lt  # noqa: E402
import remaining_life_study as rls  # noqa: E402
import risk_policy_study as rp  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
RL_DESIGN = {"3-year test, 365-day link": "3-year test", "1-year test, 90-day link": "1-year test"}
NAME = "remaining-life model"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 53")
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
        pn = lt.p_new(new_curve, L)
        rules = {cr: lt.life_rule(cr, pn) for cr in rp.COST_RATIOS}
        thresholds = sorted(set(lt.GRID) | set(rules.values()))
        model, info = rls.design_model(RL_DESIGN[design])
        beta, params, weib, fitted = rp.design_models(train)
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_rl.parquet"
        if not p.exists():
            sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, thresholds, L, remaining=model).to_parquet(p)
        a = pd.read_parquet(p)
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        rule = ps.params_from_alarms(*args, a.rule_first.to_numpy(float), L)
        mon = [ps.params_from_alarms(*args, a[f"rl_first_{k}"].to_numpy(float), L) for k in range(len(thresholds))]
        alarm_rows += [{"design": design, **rp.describe(rule, "SMART rule")}]
        alarm_rows += [{"design": design, **rp.describe(q, NAME, t)} for q, t in zip(mon, thresholds)]
        print(f"{design}: {len(a):,} drives, {rule.failures:,} failures; SMART rule catch {rule.catch:.3f}, "
              f"false alarms {rule.false_alarm_rate:.4f}", flush=True)
        for cr in rp.COST_RATIOS:
            ts = ps.t_star_table(life, cr)
            sim = lambda q, pol, label: rows.append(
                {"design": design, **rp.run(slots, curves, new_curve, ts, q, pol, label, cr)})
            sim(rule, "run to failure", "run to failure")
            sim(rule, "monitoring", "monitoring: SMART rule")
            k_rule = thresholds.index(rules[cr])
            c1 = [ps.cost(ps.summarize(ps.simulate(slots, curves, new_curve, ts, q, "monitoring", rp.HORIZON_Y,
                                                   seed=0), len(slots), "monitoring", rp.HORIZON_Y), cr).sum()
                  for q in mon]
            k_best = int(np.argmin(c1))
            sim(mon[k_rule], "monitoring", f"monitoring: {NAME}, life rule")
            sim(mon[k_best], "monitoring", f"monitoring: {NAME}, best in hindsight")
            sim(mon[k_rule], "age + monitoring", f"age + monitoring: {NAME}, life rule")
            for kind, k in (("life rule", k_rule), ("best in hindsight", k_best)):
                picks.append({"design": design, "cost_ratio": cr, "pick": kind, **rp.describe(mon[k], NAME, thresholds[k])})
            print(f"  {cr}:1 done", flush=True)
        out[design] = {"model": info, "alarm_window": list(window), "link_d": L, "new_drive_risk": pn,
                       "life_rule_thresholds": {str(k): v for k, v in rules.items()},
                       "rule": rp.describe(rule, "SMART rule"), "drives_measured": int(len(a))}

    res = pd.DataFrame(rows)
    key = res.design + "|" + res.cost_ratio.astype(str)
    rtf = res[res.policy == "run to failure"].set_index(key[res.policy == "run to failure"])
    res["cost_vs_rtf"] = res.cost / key.map(rtf.cost)
    res["unplanned_vs_rtf"] = res.unplanned_failures / key.map(rtf.unplanned_failures)
    old = pd.read_csv(TABLES / "life_threshold_summary.csv")
    for pol in ("run to failure", "monitoring: SMART rule"):
        a_ = res[res.policy == pol].set_index(["design", "cost_ratio"]).cost.sort_index()
        b_ = old[old.policy == pol].set_index(["design", "cost_ratio"]).cost
        assert np.allclose(a_, b_.loc[a_.index]), pol

    TABLES.mkdir(exist_ok=True)
    pd.DataFrame(alarm_rows).to_csv(TABLES / "rl_trigger_alarms.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "rl_trigger_thresholds.csv", index=False)
    res.to_csv(TABLES / "rl_trigger_summary.csv", index=False)
    out |= {"grid": lt.GRID, "freeze": rp.FREEZE, "horizon_y": rp.HORIZON_Y, "seeds": rp.SEEDS,
            "slots": int(len(slots)), "base_cost_ratio": rp.BASE_COST_RATIO, "cost_ratios": list(rp.COST_RATIOS)}
    Path("reports/rl_trigger.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    rec = pd.read_csv(TABLES / "recal_trigger_summary.csv")
    both = pd.concat([old[old.policy != "run to failure"], rec[rec.policy != "run to failure"],
                      res[~res.policy.isin(["run to failure", "monitoring: SMART rule"])]])
    print(both.pivot_table(index=["design", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())
    print(pd.DataFrame(picks)[["design", "cost_ratio", "pick", "threshold", "catch", "false_alarm_rate",
                               "lead_median_d"]].round(4).to_string(index=False))
    figure()


def figure() -> None:
    """53: the remaining-life model's risk over the link as a replacement trigger."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from bbrel.plots import SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    res = pd.read_csv(TABLES / "rl_trigger_summary.csv")
    old = pd.read_csv(TABLES / "life_threshold_summary.csv")
    rec = pd.read_csv(TABLES / "recal_trigger_summary.csv")
    al = pd.read_csv(TABLES / "rl_trigger_alarms.csv")
    al_lt = pd.read_csv(TABLES / "life_threshold_alarms.csv")
    picks = pd.read_csv(TABLES / "rl_trigger_thresholds.csv")
    info = json.loads(Path("reports/rl_trigger.json").read_text())
    main_d, alt_d = list(rp.DESIGNS)
    cr = np.array(rp.COST_RATIOS)
    RL = SERIES[6]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a, b: cost against the cost ratio
    lines = [(old, "monitoring: SMART rule", "SMART rule", SERIES[1], "-", "s", 2),
             (old, "monitoring: landmark Cox, life rule", "life rule, landmark Cox", SERIES[2], "-", "D", 2),
             (rec, "monitoring: survival model, recalibrated life rule", "life rule, survival model recalibrated",
              SERIES[3], "-", "o", 2),
             (res, f"monitoring: {NAME}, life rule", f"life rule, {NAME}", RL, "-", "o", 2.6),
             (res, f"monitoring: {NAME}, best in hindsight", f"{NAME}, best threshold in hindsight", RL, ":", None, 2),
             (res, f"age + monitoring: {NAME}, life rule", f"age replacement + life rule, {NAME}", RL, "--", "^", 1.6)]
    for ax, d in ((axes[0, 0], main_d), (axes[0, 1], alt_d)):
        for tab, pol, label, color, ls, mk, lw in lines:
            g = tab[(tab.design == d) & (tab.policy == pol)].sort_values("cost_ratio")
            ax.plot(g.cost_ratio, 100 * g.cost_vs_rtf, ls, color=color, marker=mk, ms=5, lw=lw, label=label)
        ax.axhline(100, color=TEXT_2, lw=1, ls=":")
        ax.set_xscale("log")
        plain_log_ticks(ax, list(rp.COST_RATIOS))
        ax.set_ylim(40, 150)
        ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
        ax.set_ylabel("Cost over 5 years, % of run to failure")
        ax.set_title(f"Cost, {d}", fontsize=10)
        off = old[(old.design == d) & (old.policy == "monitoring: SMART rule") & (old.cost_vs_rtf > 1.5)]
        if len(off):
            ax.text(0.03, 0.04, "SMART rule off the scale: " + ", ".join(
                f"{100 * v:.0f}% at {c}:1" for c, v in zip(off.cost_ratio, off.cost_vs_rtf)),
                transform=ax.transAxes, va="bottom", fontsize=7.5, color=TEXT_2)
    axes[0, 0].legend(fontsize=7.5, loc="upper right")

    # c: failures caught against false alarms, three-year test
    ax = axes[1, 0]
    drives = info[main_d]["drives_measured"]
    for tab, alarm, label, color in ((al_lt, "survival", "survival model, risk within a year", SERIES[0]),
                                     (al_lt, "landmark", "landmark Cox, risk within a year", SERIES[2]),
                                     (al, NAME, f"{NAME}, risk within a year", RL)):
        g = tab[(tab.design == main_d) & (tab.alarm == alarm) & (tab.prevalent_alarms <= lt.PREVALENT_MAX * drives)]
        g = g.sort_values("false_alarm_rate")
        ax.plot(g.false_alarm_rate, 100 * g.catch, "-", color=color, lw=2.6 if color == RL else 2, label=label)
    s_ = al[(al.design == main_d) & (al.alarm == "SMART rule")].iloc[0]
    ax.plot(s_.false_alarm_rate, 100 * s_.catch, "s", color=SERIES[1], ms=8, label="SMART rule")
    pk = picks[(picks.design == main_d) & (picks.pick == "life rule")].sort_values("cost_ratio")
    ax.plot(pk.false_alarm_rate, 100 * pk.catch, "o", color=RL, ms=7, mfc="none", mew=1.8,
            label=f"{NAME}, life rule at 2, 3, 5, 10, 20:1")
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.001, 0.003, 0.01, 0.03], ["0.001", "0.003", "0.01", "0.03"])
    ax.set_xlim(8e-4, 0.06)
    ax.set_ylim(0, 75)
    ax.set_xlabel("False alarms per drive-year")
    ax.set_ylabel("Failures caught within the link, %")
    ax.set_title(f"Ranking, {main_d}", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")

    # d: the rule's threshold against the best in hindsight
    ax = axes[1, 1]
    for d, ls, mk in ((main_d, "-", "o"), (alt_d, "--", "^")):
        rule = info[d]["life_rule_thresholds"]
        ax.plot(cr, [rule[str(c)] for c in cr], ls, color=RL, lw=2, marker=mk, ms=5,
                label=f"life rule: 1 / ratio + new-drive risk, {d.split(',')[0]}")
        g = picks[(picks.design == d) & (picks.pick == "best in hindsight")].sort_values("cost_ratio")
        ax.plot(g.cost_ratio, g.threshold, mk, color=TEXT_2, ms=9, mfc="none", mew=1.6,
                label=f"best in hindsight, {d.split(',')[0]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, list(rp.COST_RATIOS))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_ylim(0.04, 1.2)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel(f"Threshold on the {NAME}'s risk within the link")
    ax.set_title("No recalibration: where the rule puts the threshold", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "53_remaining_life_trigger")


if __name__ == "__main__":
    main()

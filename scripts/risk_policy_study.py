"""What is a per-drive life forecast worth? The Cox model's risk as a replacement trigger, in the policy simulation.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/risk_policy_study.py
    PYTHONPATH=src python scripts/risk_policy_study.py --figure       # redraw figure 47 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/risk_policy_study.py --figure

policy_sim describes condition monitoring by three measured numbers: the share of
failures an alarm catches, how long before the failure it fires, and how often healthy drives alarm. This script
measures them for two alarms on the same drives and the same out-of-sample period:

    SMART rule   the study's recommended alarm (pending or offline-uncorrectable sectors, reported uncorrectable,
                 or reallocations grown within 7 days)
    risk         the survival model's predicted chance of failing within RISK_HORIZON_D days reaches a threshold

Two designs, because the answer depends on how long an alarm may precede the failure it is credited with:

    1-year test, 90-day link     the survival model of survival_study.py (fitted Oct 2022 - Sep 2025), alarms in
                                 Oct 2025 - Sep 2026: a year of test data leaves room only for a short link
    3-year test, 365-day link    the same model refitted on Oct 2019 - Sep 2022, alarms in Oct 2022 - Sep 2025:
                                 run_all's 365-day link, so the SMART rule's numbers are comparable with the study's

Three risk thresholds, none tuned on costs except the last:

    decision rule     replace when the 30-day failure probability exceeds 1 / cost ratio, where the failure
                      cost it averts equals the cost of the swap
    matched           the lowest threshold whose false-alarm rate is no higher than the SMART rule's
    best in hindsight the threshold with the lowest simulated cost, chosen on the test period itself (optimistic)

Each runs through policy_sim.simulate, unchanged, on the fleet in service on 2026-09-30 for 5 years, alone and
(rule and matched) with age replacement.

Reads reports/survival.json (from survival_study.py). Writes reports/tables/risk_policy_*.csv and
reports/risk_policy.json; caches rows and alarm days in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bbrel import forecast as fc
from bbrel import landmark as lmk
from bbrel import policy_sim as ps
from bbrel import survival as sv
from bbrel.paths import DATA

DAILY, DRIVES = str(DATA / "drive_days.parquet"), str(DATA / "drives.parquet")
CACHE, TABLES = Path("data/survival"), Path("reports/tables")
DESIGNS = {   # name: (training window or None for survival_study's fit, alarm window, follow-up days)
    "3-year test, 365-day link": (("2019-10-01", "2022-09-30"), ("2022-10-01", "2025-09-30"), 365),
    "1-year test, 90-day link": (None, ("2025-10-01", "2026-09-30"), 90),
}
LANDMARK_FIT = {   # design: monthly landmarks for the landmark Cox fit, and the end of their follow-up (the last
                   # landmark is 4 months before the end, as in landmark_study.py)
    "3-year test, 365-day link": (("2019-10-01", "2022-06-01"), "2022-09-30"),
    "1-year test, 90-day link": (("2022-10-01", "2025-06-01"), "2025-09-30"),
}
LANDMARK_PENALIZER = 1e-4     # landmark_study.PENALIZER
RISK_HORIZON_D = 30
THRESHOLDS = [float(x) for x in np.geomspace(1e-3, 0.5, 40)]
FREEZE = "2026-09-30"
HORIZON_Y = 5.0
COST_RATIOS = (2, 3, 5, 10, 20)  # run_all.POLICY_COST_RATIOS
BASE_COST_RATIO = 10
SEEDS = 3
NEW_DRIVE_MAX_AGE = 8         # run_all.WARRANTY_FIG_MAX_AGE


def describe(p: ps.MonitoringParams, name: str, threshold: float = np.nan) -> dict:
    return {"alarm": name, "threshold": threshold, "catch": p.catch, "false_alarm_rate": p.false_alarm_rate,
            "lead_median_d": float(np.median(p.lead_days)) if len(p.lead_days) else np.nan,
            "lead_p10_d": float(np.percentile(p.lead_days, 10)) if len(p.lead_days) else np.nan,
            "lead_p90_d": float(np.percentile(p.lead_days, 90)) if len(p.lead_days) else np.nan,
            "failures": p.failures, "caught": p.caught, "prevalent_alarms": p.prevalent_alarms}


def run(slots, curves, new_curve, t_star, mon, policy, label, cr) -> dict:
    tabs = []
    for seed in range(SEEDS):
        t = ps.summarize(ps.simulate(slots, curves, new_curve, t_star, mon, policy, HORIZON_Y, seed=seed),
                         len(slots), policy, HORIZON_Y)
        t["cost"] = ps.cost(t, cr)
        tabs.append(t.drop(columns=["policy", "year", "slots"]).sum())
    tot = pd.DataFrame(tabs)
    return {"policy": label, "cost_ratio": cr, **tot.mean().to_dict(), "cost_sd": float(tot.cost.std())}


def nearest(threshold: float) -> int:
    return int(np.argmin(np.abs(np.log(THRESHOLDS) - np.log(threshold))))


def monthly(first: str, last: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(first, last, freq="MS")]


def fit_landmark(design: str, weib: dict, w: int = RISK_HORIZON_D) -> dict:
    """The landmark Cox model of landmark_study.py on a w-day window, fitted on the design's training landmarks
    whose follow-up covers the window (all of LANDMARK_FIT's for 30 days): coefficients on landmark.FEATURES and
    the baseline cumulative hazard at w days."""
    (first, last), end = LANDMARK_FIT[design]
    dates = monthly(first, last)
    p = CACHE / f"landmarks_{dates[0]}_{dates[-1]}.parquet"
    if not p.exists():
        sv.landmarks(DAILY, DRIVES, dates, end).to_parquet(p)
    lm = pd.read_parquet(p)
    lm = lm[lm.model.isin(weib) & (lm.landmark <= pd.Timestamp(end) - pd.Timedelta(w, "D"))].reset_index(drop=True)
    dates = sorted(lm.landmark.dt.strftime("%Y-%m-%d").unique())
    X = lmk.features(lm, weib, w)[lmk.FEATURES].to_numpy()
    t, e = lmk.window(lm, w)
    t0 = time.time()
    gamma, _ = lmk.fit_cox(t, e, X, w=w, penalizer=LANDMARK_PENALIZER)
    H0 = lmk.breslow_grid(t, e, X @ gamma, w=w)
    print(f"landmark Cox on {len(lm):,} drive-landmarks ({dates[0]} to {dates[-1]}, {int(e.sum()):,} failures "
          f"within {w} days) in {time.time() - t0:.0f}s: hazard ratios "
          f"{dict(zip(lmk.FEATURES, np.exp(gamma).round(3)))}, H0({w}) = {H0[w]:.3g}", flush=True)
    return {"gamma": gamma, "H0": float(H0[w] - H0[0]), "weibull": weib,
            "fit": {"landmarks": [dates[0], dates[-1]], "follow_up_end": end, "drive_landmarks": int(len(lm)),
                    "drives": int(lm.serial_number.nunique()), "failures_in_window": int(e.sum()),
                    "baseline_cumhaz": float(H0[w] - H0[0]),
                    "hazard_ratios": dict(zip(lmk.FEATURES, np.exp(gamma).tolist()))}}


def design_models(train) -> tuple[np.ndarray, dict, dict, dict]:
    """The survival model for a design: Cox coefficients, Weibull + SMART curves, age-only Weibull curves, and a
    description. train None is survival_study.py's published fit; otherwise it is refitted on the window."""
    if train is None:
        r = json.loads(Path("reports/survival.json").read_text())
        beta = np.array([h["coef"] for h in r["hazard_ratios"]])
        params = {k: (v["beta"], v["eta_years"] * 365.25) for k, v in r["weibull_with_smart"].items()}
        weib = {k: (v["beta"], v["eta_years"] * 365.25) for k, v in r["weibull"].items()}
        fitted = {"train": r["train"], "source": "reports/survival.json"}
    else:
        p = CACHE / f"train_{train[0]}_{train[1]}.parquet"
        if not p.exists():
            sv.counting_process(DAILY, DRIVES, *train).to_parquet(p)
        rows = pd.read_parquet(p)
        t0 = time.time()
        f = sv.fit(rows)
        beta, params, weib = f["beta"], f["weibull_with_smart"], f["weibull"]
        print(f"refitted on {train[0]} to {train[1]} in {time.time() - t0:.0f}s: hazard ratios "
              f"{dict(zip(sv.COVARIATES, np.exp(beta).round(3)))}", flush=True)
        fitted = {"train": list(train), "rows": int(len(rows)), "drives": int(rows.serial_number.nunique()),
                  "failures": int(rows.event.sum()), "drive_models": len(params),
                  "hazard_ratios": dict(zip(sv.COVARIATES, np.exp(beta).tolist()))}
    return beta, params, weib, fitted


def design_params(design, train, window, follow_up_d) -> tuple[ps.MonitoringParams, list, list, pd.DataFrame, dict]:
    """The SMART rule's, each risk threshold's and each landmark-risk threshold's monitoring parameters on the
    alarm window."""
    beta, params, weib, fitted = design_models(train)
    lm_model = fit_landmark(design, weib)
    fitted["landmark_cox"] = lm_model.pop("fit")
    p = CACHE / f"alarms_{window[0]}_{window[1]}_{RISK_HORIZON_D}d_landmark.parquet"
    if not p.exists():
        sv.first_alarms(DAILY, DRIVES, params, beta, *window, THRESHOLDS, RISK_HORIZON_D,
                        landmark=lm_model).to_parquet(p)
    a = pd.read_parquet(p)
    args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
    rule = ps.params_from_alarms(*args, a.rule_first.to_numpy(float), follow_up_d)
    risk = [ps.params_from_alarms(*args, a[f"risk_first_{k}"].to_numpy(float), follow_up_d)
            for k in range(len(THRESHOLDS))]
    landmark = [ps.params_from_alarms(*args, a[f"lmk_first_{k}"].to_numpy(float), follow_up_d)
                for k in range(len(THRESHOLDS))]
    fitted["drives_measured"] = int(len(a))
    return rule, risk, landmark, a, fitted


def figure() -> None:
    """47: the survival model's risk as a replacement trigger, in the policy simulation."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    al = pd.read_csv(TABLES / "risk_policy_alarms.csv")
    res = pd.read_csv(TABLES / "risk_policy_summary.csv")
    picks = pd.read_csv(TABLES / "risk_policy_thresholds.csv")
    main_d, alt_d = list(DESIGNS)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15, 1]})

    # a: catch against false alarms
    for d, ls, alpha in ((main_d, "-", 1.0), (alt_d, "--", 0.75)):
        g = al[(al.design == d) & (al.alarm == "risk")].sort_values("false_alarm_rate")
        a1.plot(g.false_alarm_rate, 100 * g.catch, ls, color=SERIES[0], lw=2, alpha=alpha,
                label=f"risk threshold, {d}")
        rl = al[(al.design == d) & (al.alarm == "SMART rule")].iloc[0]
        a1.plot(rl.false_alarm_rate, 100 * rl.catch, "s", color=SERIES[1], ms=8, alpha=alpha,
                label="SMART rule" if d == main_d else None)
        for kind, mk in (("matched", "o"), ("decision rule", "D")):
            k = picks[(picks.design == d) & (picks.alarm == "risk") & (picks.pick == kind)
                      & (picks.cost_ratio == BASE_COST_RATIO)].iloc[0]
            a1.plot(k.false_alarm_rate, 100 * k.catch, mk, mfc="none", mec=TEXT_2, ms=9, mew=1.5,
                    label=({"matched": "same false alarms as the rule",
                            "decision rule": "decision rule at 10:1"}[kind] if d == main_d else None))
    a1.set_xscale("log")
    plain_log_ticks(a1, [0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
    a1.set_xlabel("False alarms per drive-year (healthy drives replaced)")
    a1.set_ylabel("% of failures caught in time")
    a1.set_ylim(0, None)
    a1.set_title("Two alarms on the same drives", fontsize=10)
    a1.legend(fontsize=7.5, loc="lower right")

    # b: cost against run to failure at the base cost ratio, both designs
    order = ["age", "monitoring: SMART rule", "monitoring: risk, matched false alarms",
             "monitoring: risk, decision rule", "monitoring: risk, best in hindsight",
             "age + monitoring: SMART rule", "age + monitoring: risk, matched false alarms"]
    names = {"age": "age replacement", "monitoring: SMART rule": "SMART rule",
             "monitoring: risk, matched false alarms": "risk, matched",
             "monitoring: risk, decision rule": "risk, decision rule",
             "monitoring: risk, best in hindsight": "risk, best in hindsight",
             "age + monitoring: SMART rule": "age + SMART rule",
             "age + monitoring: risk, matched false alarms": "age + risk, matched"}
    y = np.arange(len(order))[::-1]
    for k, (d, color) in enumerate(((main_d, SERIES[0]), (alt_d, NEUTRAL))):
        b = res[(res.design == d) & (res.cost_ratio == BASE_COST_RATIO)].set_index("policy").loc[order]
        a2.barh(y + (0.5 - k) * 0.38, 100 * b.cost_vs_rtf, 0.38, color=color, label=d)
        for yy, v in zip(y + (0.5 - k) * 0.38, b.cost_vs_rtf):
            a2.text(100 * v - 1.5, yy, f"{100 * v:.0f}%", va="center", ha="right", fontsize=7.5, color="white")
    a2.axvline(100, color=TEXT_2, lw=1, ls=":")
    a2.set_yticks(y, [names[o] for o in order], fontsize=8.5)
    a2.set_xlim(0, 105)
    a2.set_xlabel("Cost over 5 years, % of run to failure")
    a2.set_title(f"Cost at {BASE_COST_RATIO}:1 (failure : planned swap)", fontsize=10)
    a2.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    a2.grid(False, axis="y")

    # c: across cost ratios, main design
    style = {"age": (NEUTRAL, "--"), "monitoring: SMART rule": (SERIES[1], "-"),
             "monitoring: risk, decision rule": (SERIES[0], "-"),
             "monitoring: risk, best in hindsight": (SERIES[0], ":"),
             "age + monitoring: SMART rule": (SERIES[2], "-")}
    for pol, (color, ls) in style.items():
        g = res[(res.design == main_d) & (res.policy == pol)].sort_values("cost_ratio")
        a3.plot(g.cost_ratio, 100 * g.cost_vs_rtf, ls, color=color, marker="o", ms=4, lw=2, label=names[pol])
    a3.axhline(100, color=TEXT_2, lw=1, ls=":")
    a3.set_xscale("log")
    plain_log_ticks(a3, list(COST_RATIOS))
    a3.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    a3.set_ylabel("Cost, % of run to failure")
    a3.set_title(f"Across cost ratios ({main_d})", fontsize=10)
    a3.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save(fig, "47_risk_policy")


def figure_landmark() -> None:
    """49: the landmark Cox model's risk as a replacement trigger, against the survival model's and the SMART rule."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    al = pd.read_csv(TABLES / "risk_policy_alarms.csv")
    res = pd.read_csv(TABLES / "risk_policy_summary.csv")
    picks = pd.read_csv(TABLES / "risk_policy_thresholds.csv")
    main_d, alt_d = list(DESIGNS)
    colors = {"risk": SERIES[0], "landmark risk": SERIES[2]}
    labels = {"risk": "survival model risk", "landmark risk": "landmark Cox risk"}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a, b: catch against false alarms, one design each
    for ax, d in ((axes[0, 0], main_d), (axes[0, 1], alt_d)):
        for alarm in ("risk", "landmark risk"):
            g = al[(al.design == d) & (al.alarm == alarm)].sort_values("false_alarm_rate")
            ax.plot(g.false_alarm_rate, 100 * g.catch, "-", color=colors[alarm], lw=2, label=labels[alarm])
            k = picks[(picks.design == d) & (picks.alarm == alarm) & (picks.pick == "decision rule")
                      & (picks.cost_ratio == BASE_COST_RATIO)].iloc[0]
            ax.plot(k.false_alarm_rate, 100 * k.catch, "D", mfc="none", mec=colors[alarm], ms=9, mew=1.6,
                    label=f"decision rule at {BASE_COST_RATIO}:1 (risk > {k.threshold:.2f})")
        rl = al[(al.design == d) & (al.alarm == "SMART rule")].iloc[0]
        ax.plot(rl.false_alarm_rate, 100 * rl.catch, "s", color=SERIES[1], ms=8, label="SMART rule")
        ax.set_xscale("log")
        plain_log_ticks(ax, [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1])
        ax.set_xlim(1.5e-4, 0.2)
        ax.set_ylim(0, None)
        ax.set_xlabel("False alarms per drive-year (healthy drives replaced)")
        ax.set_ylabel("% of failures caught in time")
        ax.set_title(f"Two risk alarms, {d}", fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")

    # c: cost at the base cost ratio, both designs
    ax = axes[1, 0]
    order = [("monitoring: SMART rule", "SMART rule", SERIES[1]),
             ("monitoring: risk, matched false alarms", "survival risk, matched", SERIES[0]),
             ("monitoring: landmark risk, matched false alarms", "landmark risk, matched", SERIES[2]),
             ("monitoring: risk, decision rule", "survival risk, decision rule", SERIES[0]),
             ("monitoring: landmark risk, decision rule", "landmark risk, decision rule", SERIES[2]),
             ("monitoring: risk, best in hindsight", "survival risk, best in hindsight", SERIES[0]),
             ("monitoring: landmark risk, best in hindsight", "landmark risk, best in hindsight", SERIES[2])]
    y = np.arange(len(order))[::-1]
    for k, (d, alpha, hatch) in enumerate(((main_d, 1.0, None), (alt_d, 0.45, None))):
        b = res[(res.design == d) & (res.cost_ratio == BASE_COST_RATIO)].set_index("policy")
        v = 100 * b.loc[[o[0] for o in order], "cost_vs_rtf"].to_numpy()
        yy = y + (0.5 - k) * 0.38
        ax.barh(yy, v, 0.38, color=[o[2] for o in order], alpha=alpha)
        for yi, vi in zip(yy, v):
            ax.text(vi - 1.5, yi, f"{vi:.0f}%", va="center", ha="right", fontsize=7.5, color="white")
    ax.axvline(100, color=TEXT_2, lw=1, ls=":")
    ax.set_yticks(y, [o[1] for o in order], fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Cost over 5 years, % of run to failure")
    ax.set_title(f"Cost at {BASE_COST_RATIO}:1 (failure : planned swap)", fontsize=10)
    ax.grid(False, axis="y")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NEUTRAL, alpha=a_, label=d) for d, a_ in ((main_d, 1.0), (alt_d, 0.45))],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)

    # d: the decision rule's threshold against the threshold that turned out best
    ax = axes[1, 1]
    cr = np.array(COST_RATIOS)
    ax.plot(cr, 1 / cr, "--", color=NEUTRAL, lw=1.5, label="decision rule: 1 / cost ratio")
    for alarm in ("risk", "landmark risk"):
        for d, ls, mk in ((main_d, "-", "o"), (alt_d, ":", "^")):
            g = picks[(picks.design == d) & (picks.alarm == alarm) & (picks.pick == "best in hindsight")]
            g = g.sort_values("cost_ratio")
            ax.plot(g.cost_ratio, g.threshold, ls, marker=mk, ms=5, lw=2, color=colors[alarm],
                    label=f"best in hindsight: {labels[alarm]}, {d.split(',')[0]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, list(COST_RATIOS))
    ax.set_yticks([0.001, 0.003, 0.01, 0.03, 0.1, 0.3], ["0.001", "0.003", "0.01", "0.03", "0.1", "0.3"])
    ax.set_ylim(8e-4, 0.8)
    ax.set_xlim(1.8, 22)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("30-day risk threshold")
    ax.set_title("Where to set the threshold", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "49_risk_policy_landmark")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figures 47 and 49")
    if ap.parse_args().figure:
        figure()
        return figure_landmark()
    fd = fc.load_drives(DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(FREEZE)))
    slots = ps.build_slots(fd, FREEZE)
    curves = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)

    alarm_rows, rows, picks, out = [], [], [], {}
    for design, (train, window, follow_up_d) in DESIGNS.items():
        rule, risk, landmark, a, fitted = design_params(design, train, window, follow_up_d)
        alarm_rows += [{"design": design, **describe(rule, "SMART rule")}] + \
                      [{"design": design, **describe(q, "risk", t)} for q, t in zip(risk, THRESHOLDS)] + \
                      [{"design": design, **describe(q, "landmark risk", t)} for q, t in zip(landmark, THRESHOLDS)]
        k_match = next(k for k, q in enumerate(risk) if q.false_alarm_rate <= rule.false_alarm_rate)
        m_match = next(k for k, q in enumerate(landmark) if q.false_alarm_rate <= rule.false_alarm_rate)
        print(f"{design}: {len(a):,} drives, {rule.failures:,} failures. SMART rule: catch {rule.catch:.3f}, "
              f"false alarms {rule.false_alarm_rate:.4f}/drive-year; matched risk threshold "
              f"{THRESHOLDS[k_match]:.4f}: catch {risk[k_match].catch:.3f}, "
              f"false alarms {risk[k_match].false_alarm_rate:.4f}; matched landmark threshold "
              f"{THRESHOLDS[m_match]:.4f}: catch {landmark[m_match].catch:.3f}, "
              f"false alarms {landmark[m_match].false_alarm_rate:.4f}", flush=True)
        for cr in COST_RATIOS:
            ts = ps.t_star_table(life, cr)
            sim = lambda mon, pol, label: rows.append(
                {"design": design, **run(slots, curves, new_curve, ts, mon, pol, label, cr)})
            sim(rule, "run to failure", "run to failure")
            sim(rule, "age", "age")
            sim(rule, "monitoring", "monitoring: SMART rule")
            sim(rule, "age + monitoring", "age + monitoring: SMART rule")
            sim(risk[k_match], "monitoring", "monitoring: risk, matched false alarms")
            sim(risk[k_match], "age + monitoring", "age + monitoring: risk, matched false alarms")
            k_dec = nearest(1 / cr)
            sim(risk[k_dec], "monitoring", "monitoring: risk, decision rule")
            c1 = [ps.cost(ps.summarize(ps.simulate(slots, curves, new_curve, ts, q, "monitoring", HORIZON_Y, seed=0),
                                       len(slots), "monitoring", HORIZON_Y), cr).sum() for q in risk]
            k_best = int(np.argmin(c1))
            sim(risk[k_best], "monitoring", "monitoring: risk, best in hindsight")
            sim(landmark[m_match], "monitoring", "monitoring: landmark risk, matched false alarms")
            sim(landmark[m_match], "age + monitoring", "age + monitoring: landmark risk, matched false alarms")
            sim(landmark[k_dec], "monitoring", "monitoring: landmark risk, decision rule")
            c2 = [ps.cost(ps.summarize(ps.simulate(slots, curves, new_curve, ts, q, "monitoring", HORIZON_Y, seed=0),
                                       len(slots), "monitoring", HORIZON_Y), cr).sum() for q in landmark]
            m_best = int(np.argmin(c2))
            sim(landmark[m_best], "monitoring", "monitoring: landmark risk, best in hindsight")
            for alarm, qs, ks in (("risk", risk, (k_match, k_dec, k_best)),
                                  ("landmark risk", landmark, (m_match, k_dec, m_best))):
                for kind, k in zip(("matched", "decision rule", "best in hindsight"), ks):
                    picks.append({"design": design, "cost_ratio": cr, "pick": kind,
                                  **describe(qs[k], alarm, THRESHOLDS[k])})
        out[design] = {"model": fitted, "alarm_window": list(window), "follow_up_d": follow_up_d,
                       "rule": describe(rule, "SMART rule"),
                       "risk_matched": describe(risk[k_match], "risk", THRESHOLDS[k_match]),
                       "landmark_matched": describe(landmark[m_match], "landmark risk", THRESHOLDS[m_match])}

    res = pd.DataFrame(rows)
    key = res.design + "|" + res.cost_ratio.astype(str)
    rtf = res[res.policy == "run to failure"].set_index(key[res.policy == "run to failure"])
    res["cost_vs_rtf"] = res.cost / key.map(rtf.cost)
    res["unplanned_vs_rtf"] = res.unplanned_failures / key.map(rtf.unplanned_failures)
    TABLES.mkdir(exist_ok=True)
    pd.DataFrame(alarm_rows).to_csv(TABLES / "risk_policy_alarms.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "risk_policy_thresholds.csv", index=False)
    res.to_csv(TABLES / "risk_policy_summary.csv", index=False)
    for design in DESIGNS:
        base = res[(res.design == design) & (res.cost_ratio == BASE_COST_RATIO)].set_index("policy")
        out[design]["base"] = base.drop(columns=["design", "cost_ratio"]).round(4).to_dict("index")
    out |= {"risk_horizon_d": RISK_HORIZON_D, "freeze": FREEZE, "horizon_y": HORIZON_Y, "seeds": SEEDS,
            "slots": int(len(slots)), "base_cost_ratio": BASE_COST_RATIO, "cost_ratios": list(COST_RATIOS)}
    Path("reports/risk_policy.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    show = ["design", "policy", "unplanned_failures", "planned_swaps", "cost_sd", "cost_vs_rtf", "unplanned_vs_rtf"]
    print(res[res.cost_ratio == BASE_COST_RATIO][show].round(3).to_string(index=False))
    print(pd.DataFrame(picks)[["design", "cost_ratio", "alarm", "pick", "threshold", "catch", "false_alarm_rate",
                               "lead_median_d"]].round(4).to_string(index=False))
    figure()
    figure_landmark()

if __name__ == "__main__":
    main()

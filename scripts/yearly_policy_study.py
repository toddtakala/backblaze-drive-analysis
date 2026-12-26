"""The triggers one test year at a time, and rules that adapt to the latest year before it.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/yearly_policy_study.py
    PYTHONPATH=src python scripts/yearly_policy_study.py --calibration   # each year against the check before it
    PYTHONPATH=src python scripts/policy_paths.py                     # then score every run on the drives' histories
    PYTHONPATH=src python scripts/yearly_policy_study.py --figure     # figure 64, after policy_paths.py
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/yearly_policy_study.py --figure

Follow-up to wait_memory_study.py. Two test windows gave two answers on the option to wait, and the paired
bootstrap can't say which year is typical. Here the comparison runs on four single test years, October to September,
2022-23 to 2025-26, each with its models fitted on the three years before (the survival model on Oct Y-3 - Sep Y,
the landmark Cox model and recalibration on the monthly landmarks Oct Y-3 - Jun Y), and a 90-day link. The 2025-26
year is the 1-year design of the earlier studies.

Besides the earlier policies (the SMART rule; on each risk the life rule, the option to wait, with memory, and the
best threshold in hindsight), two rules decided at the start of each year from data before it:

    recent recalibration   refit the risk's scale on the latest twelve monthly landmarks with a full link of
                           follow-up before the year (logistic, as recalibrated_trigger_study.py), and apply the life
                           rule to it
    switch                 if, on those landmarks, drives above 10% risk failed less than SWITCH_OE times as often as
                           predicted, use the option to wait; otherwise the life rule

Writes reports/tables/yearly_policy_*.csv and reports/yearly_policy.json; caches alarm days in data/survival/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import life_threshold_study as lt  # noqa: E402
import recalibrated_trigger_study as rt  # noqa: E402
import risk_policy_study as rp  # noqa: E402
import wait_memory_study as wm  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import landmark as lmk  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
L = 90
RECENT_MONTHS = 12
SWITCH_OE = 0.8
TOP = 0.1
YEARS = {   # name: (survival training window or None for reports/survival.json, alarm window, landmark fit)
    "Oct 2022 - Sep 2023": (("2019-10-01", "2022-09-30"), ("2022-10-01", "2023-09-30"),
                            (("2019-10-01", "2022-06-01"), "2022-09-30")),
    "Oct 2023 - Sep 2024": (("2020-10-01", "2023-09-30"), ("2023-10-01", "2024-09-30"),
                            (("2020-10-01", "2023-06-01"), "2023-09-30")),
    "Oct 2024 - Sep 2025": (("2021-10-01", "2024-09-30"), ("2024-10-01", "2025-09-30"),
                            (("2021-10-01", "2024-06-01"), "2024-09-30")),
    "Oct 2025 - Sep 2026": (None, ("2025-10-01", "2026-09-30"), (("2022-10-01", "2025-06-01"), "2025-09-30")),
}
for _n, (_t, _w, _f) in YEARS.items():   # the shared functions look designs up by name
    rp.DESIGNS[_n] = (_t, _w, L)
    rp.LANDMARK_FIT[_n] = _f


def recent(design: str, models: dict, run: dict) -> dict:
    """The latest RECENT_MONTHS landmarks with a full link of follow-up before the year: each risk's recalibration
    on them, and how often drives above TOP failed against prediction."""
    beta, params, weib = models[design]
    (first, last), end = rp.LANDMARK_FIT[design]
    lm = rt.known(rt.landmark_rows(first, last, end), params, end, L)
    lm = lm[lm.model.isin(weib)]
    last_lm = lm.landmark.max()
    lm = lm[lm.landmark > last_lm - pd.DateOffset(months=RECENT_MONTHS)].reset_index(drop=True)
    _, y = sv.outcome(lm, L)
    X = lmk.features(lm, weib, L)[lmk.FEATURES].to_numpy()
    m = run["lm_model"]
    a_, b_ = run["recal"]["a"], run["recal"]["b"]
    risks = {"landmark": 1 - np.exp(-m["H0"] * np.exp(X @ np.asarray(m["gamma"]))),
             "recal": rt.recal(rt.survival_risk(lm, params, beta, L), a_, b_)}
    out = {"landmarks": [f"{lm.landmark.min():%Y-%m-%d}", f"{last_lm:%Y-%m-%d}"], "drive_landmarks": int(len(lm)),
           "failures": int(y.sum())}
    for name, r in risks.items():
        a, b = rt.fit_recal(y, r)
        top = r >= TOP
        out[name] = {"a": a, "b": b, "obs_exp": float(y.sum() / r.sum()),
                     "top_obs_exp": float(y[top].sum() / max(r[top].sum(), 1e-9)), "top_failures": int(y[top].sum())}
    return out


def calibration() -> None:
    """How each test year turned out against prediction above TOP, beside the recent-year check the switch used
    (yearly_policy_calibration.csv). The year's own monthly landmarks with a full link of follow-up."""
    y = json.loads(Path("reports/yearly_policy.json").read_text())
    rows = []
    for design, (train, window, ((first, last), end)) in YEARS.items():
        beta, params, weib, _ = rp.design_models(train)
        m = rp.fit_landmark(design, weib, w=L)
        m.pop("fit")
        a, b = y["years"][design]["recal"]["a"], y["years"][design]["recal"]["b"]
        t_last = (pd.Timestamp(window[1]) - pd.Timedelta(days=L)).strftime("%Y-%m-01")
        te = rt.known(rt.landmark_rows(window[0], min(t_last, f"{window[1][:4]}-06-01"), window[1]), params,
                      window[1], L)
        te = te[te.model.isin(weib)].reset_index(drop=True)
        _, yy = sv.outcome(te, L)
        X = lmk.features(te, weib, L)[lmk.FEATURES].to_numpy()
        risks = {"landmark": 1 - np.exp(-m["H0"] * np.exp(X @ np.asarray(m["gamma"]))),
                 "recal": rt.recal(rt.survival_risk(te, params, beta, L), a, b)}
        for name, r in risks.items():
            ok = np.isfinite(r)
            r, yk = r[ok], yy[ok]
            top = r >= TOP
            rows.append({"design": design, "risk": name, "test_obs_exp": float(yk.sum() / r.sum()),
                         "test_top_obs_exp": float(yk[top].sum() / r[top].sum()), "test_top_failures": int(yk[top].sum()),
                         "recent_obs_exp": y["years"][design]["recent"][name]["obs_exp"],
                         "recent_top_obs_exp": y["years"][design]["recent"][name]["top_obs_exp"],
                         "test_landmarks": int(len(te))})
        print(pd.DataFrame(rows[-2:]).round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "yearly_policy_calibration.csv", index=False)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", action="store_true", help="only the test years' calibration against the check")
    ap.add_argument("--figure", action="store_true", help="only redraw figure 64")
    a_ = ap.parse_args()
    if a_.figure:
        return figure()
    if a_.calibration:
        return calibration()
    fd = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
    slots = ps.build_slots(fd, rp.FREEZE)
    curves = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    pn = lt.p_new(new_curve, L)

    rows, thr, picks, out = [], [], [], {"windows": {}, "years": {}}
    for design, (train, window, _) in YEARS.items():
        beta, params, weib, _ = rp.design_models(train)
        models = {design: (beta, params, weib)}
        run = wm.solve_run(design, L, models, new_curve)
        rec = recent(design, models, run)
        print(f"{design}: recent {rec['landmarks']}: " + ", ".join(
            f"{n} obs/exp {rec[n]['obs_exp']:.2f}, above {TOP:.0%} {rec[n]['top_obs_exp']:.2f}" for n in wm.RISKS),
            flush=True)
        # the adaptive rules' thresholds, on each risk's own scale (the recalibrated risk's is the raw survival risk)
        extra = {}
        for name, info in run["risks"].items():
            a, b = rec[name]["a"], rec[name]["b"]
            for c, v in info["by_cost_ratio"].items():
                q = rt.raw_threshold(lt.life_rule(c, pn), a, b)          # on the risk the rule is read on
                raw = q if name == "landmark" else rt.raw_threshold(q, run["recal"]["a"], run["recal"]["b"])
                use_wait = rec[name]["top_obs_exp"] < SWITCH_OE and np.isfinite(v["wait_raw"])
                extra[(name, c)] = {"recent_raw": float(raw),
                                    "switch_raw": float(v["wait_raw"] if use_wait else v["life_raw"]),
                                    "switch_to_wait": bool(use_wait)}
        a_tab, ths = alarms(run, models, [x for e in extra.values() for x in (e["recent_raw"], e["switch_raw"])])
        args = (a_tab.event.to_numpy(bool), a_tab.fd.to_numpy(), a_tab.ld.to_numpy(), a_tab.drive_days.to_numpy())
        q = lambda col: ps.params_from_alarms(*args, a_tab[col].to_numpy(float), L)
        smart = q("rule_first")
        grid = {name: [q(f"{wm.RISKS[name][2]}_{k}") for k in range(len(ths))] for name in wm.RISKS}
        print(f"{design}: {len(a_tab):,} drives, {smart.failures:,} failures; SMART rule catch {smart.catch:.3f}", flush=True)
        for c in rp.COST_RATIOS:
            ts = ps.t_star_table(life, c)
            res = {}

            def sim(col, label, mon=None, pol="monitoring"):
                m_ = mon if mon is not None else q(col)
                r_ = rp.run(slots, curves, new_curve, ts, m_, pol, label, c)
                rows.append({"design": design, "link_d": L, **r_,
                             **{f"alarm_{k}": v for k, v in rp.describe(m_, label).items() if k != "alarm"}})
                picks.append({"design": design, "link_d": L, "cost_ratio": c, "policy": label, "column": col})
                res[label] = r_["cost"]

            sim("rule_first", "run to failure", smart, "run to failure")
            sim("rule_first", "SMART rule", smart)
            for name, info in run["risks"].items():
                v = info["by_cost_ratio"][c]
                col = wm.RISKS[name][2]
                sim(f"{col}_{ths.index(v['life_raw'])}", f"{name}: life rule")
                if np.isfinite(v["wait_raw"]):
                    sim(f"{col}_{ths.index(v['wait_raw'])}", f"{name}: option to wait")
                sim(f"mem_first_{name}_{c}", f"{name}: option to wait, memory")
                e = extra[(name, c)]
                sim(f"{col}_{ths.index(e['recent_raw'])}", f"{name}: recent recalibration")
                sim(f"{col}_{ths.index(e['switch_raw'])}", f"{name}: switch")
                c1 = [ps.cost(ps.summarize(ps.simulate(slots, curves, new_curve, ts, m_, "monitoring", rp.HORIZON_Y,
                                                       seed=0), len(slots), "monitoring", rp.HORIZON_Y), c).sum()
                      for m_ in grid[name]]
                k_best = int(np.argmin(c1))
                sim(f"{col}_{k_best}", f"{name}: best in hindsight", grid[name][k_best])
                thr.append({"design": design, "link_d": L, "cost_ratio": c, "risk": name, "life_rule": v["life"],
                            "life_rule_raw": v["life_raw"], "wait_raw": v["wait_raw"],
                            "recent_raw": e["recent_raw"], "switch_raw": e["switch_raw"],
                            "switch_to_wait": e["switch_to_wait"], "best_in_hindsight_raw": ths[k_best]})
            rtf = res["run to failure"]
            print(f"  {c}:1 " + "  ".join(f"{k} {100 * x / rtf:.1f}" for k, x in res.items() if k != "run to failure"),
                  flush=True)
        run.pop("lm_model")
        out["windows"][design] = list(window)
        out["years"][design] = run | {"recent": rec, "drives": int(len(a_tab)), "failures": smart.failures}

    res = pd.DataFrame(rows)
    key = res.design + "|" + res.cost_ratio.astype(str)
    base = res[res.policy == "run to failure"].set_index(key[res.policy == "run to failure"])
    res["cost_vs_rtf"] = res.cost / key.map(base.cost)
    res["unplanned_vs_rtf"] = res.unplanned_failures / key.map(base.unplanned_failures)
    # the 2025-26 year is the 1-year design: same models, same alarms, same results
    old = pd.read_csv(TABLES / "wait_memory_summary.csv")
    o = old[(old.design == wm.ALT) & (old.link_d == L)].set_index(["cost_ratio", "policy"]).cost_vs_rtf
    n = res[res.design == "Oct 2025 - Sep 2026"].set_index(["cost_ratio", "policy"]).cost_vs_rtf
    common = n.index.intersection(o.index)
    print("2025-26 against the 1-year design (points):", float((100 * (n[common] - o[common])).abs().max()), flush=True)
    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / "yearly_policy_summary.csv", index=False)
    pd.DataFrame(thr).to_csv(TABLES / "yearly_policy_thresholds.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "yearly_policy_picks.csv", index=False)
    out |= {"link_d": L, "recent_months": RECENT_MONTHS, "switch_obs_exp": SWITCH_OE, "top": TOP,
            "seeds": rp.SEEDS, "horizon_y": rp.HORIZON_Y, "cost_ratios": list(rp.COST_RATIOS)}
    Path("reports/yearly_policy.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(res.pivot_table(index=["design", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())


def alarms(run: dict, models: dict, extra: list[float]) -> tuple[pd.DataFrame, list[float]]:
    """wait_memory_study.alarms with the adaptive rules' thresholds added, cached as *_yearly."""
    design = run["design"]
    beta, params, weib = models[design]
    window = rp.DESIGNS[design][1]
    ths = set(lt.GRID) | {float(x) for x in extra if np.isfinite(x)}
    rules = {}
    for name, info in run["risks"].items():
        rc, pc = wm.RISKS[name][:2]
        for c, v in info["by_cost_ratio"].items():
            ths |= {float(x) for x in (v["life_raw"], v["wait_raw"]) if np.isfinite(x)}
            rules[f"{name}_{c}"] = wm.rule_sql(rc, pc, info["bands_raw"], v["memory_raw"])
    ths = sorted(ths)
    p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_yearly.parquet"
    spec = {"thresholds": ths, "rules": rules, "gamma": [float(g) for g in run["lm_model"]["gamma"]],
            "H0": run["lm_model"]["H0"]}
    meta = Path(str(p) + ".json")
    if p.exists() and json.loads(meta.read_text()) != spec:
        p.unlink()
    if not p.exists():
        sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, ths, L, landmark=run["lm_model"],
                        memory={"days": wm.MEM_DAYS, "rules": rules}).to_parquet(p)
        meta.write_text(json.dumps(spec))
    return pd.read_parquet(p), ths


def figure() -> None:
    """64: the triggers year by year, in the simulation and on the drives' histories, and the check before each."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    sm = pd.read_csv(TABLES / "yearly_policy_summary.csv")
    pa = pd.read_csv(TABLES / "policy_paths_summary.csv")
    pa = pa[pa.source == "yearly"]
    cal = pd.read_csv(TABLES / "yearly_policy_calibration.csv")
    years = list(YEARS)
    x = np.arange(len(years))
    labels = [y.replace("Oct ", "").replace(" - Sep ", "-") for y in years]
    lines = [("SMART rule", "SMART rule", SERIES[1], "-", "s"),
             ("landmark: life rule", "landmark Cox, life rule", TEXT_2, "-", "o"),
             ("landmark: option to wait", "landmark Cox, option to wait", SERIES[2], "-", "D"),
             ("recal: life rule", "recalibrated, life rule", SERIES[0], "--", "^"),
             ("recal: option to wait", "recalibrated, option to wait", SERIES[0], "-", "D"),
             ("recal: recent recalibration", "recalibrated, recent recalibration", SERIES[6], ":", "v")]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))
    for ax, df, col, c, title in ((axes[0, 0], sm, "cost_vs_rtf", 10, "In the simulation, 10:1: waiting wins in two years of four"),
                                  (axes[0, 1], pa, "path_cost_vs_rtf", 10,
                                   "On the drives' histories, 10:1: the recalibrated life rules lead every year"),
                                  (axes[1, 0], pa, "path_cost_vs_rtf", 20, "On the drives' histories, 20:1")):
        g = df[df.cost_ratio == c]
        for pol, label, color, ls, mk in lines:
            v = g[g.policy == pol].set_index("design").reindex(years)[col]
            ax.plot(x, 100 * v.to_numpy(), ls, color=color, marker=mk, ms=6, lw=2, label=label)
        if col == "path_cost_vs_rtf":
            v = g[g.policy == "recal: best on the paths"].set_index("design").reindex(years)[col]
            ax.plot(x, 100 * v.to_numpy(), ":", color=NEUTRAL, lw=2, label="recalibrated, best threshold on the paths")
        ax.set_xticks(x, labels)
        ax.set_xlabel("Test year (October to September), 90-day link")
        ax.set_ylabel("Cost, % of run to failure" + (" (5-year simulation)" if col == "cost_vs_rtf" else
                                                    " (the test year's drives)"))
        ax.set_title(title, fontsize=10)
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    h, lab = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend(h[-1:], lab[-1:], fontsize=7.5, loc="upper left")
    ax = axes[1, 1]
    for name, color, label in (("landmark", SERIES[2], "landmark Cox"), ("recal", SERIES[0], "recalibrated")):
        g = cal[cal.risk == name].set_index("design").reindex(years)
        ax.plot(x, g.recent_top_obs_exp, "--", marker="o", ms=6, color=color, mfc="none",
                label=f"{label}: the 12 months before the year (the check)")
        ax.plot(x, g.test_top_obs_exp, "-", marker="o", ms=6, color=color, label=f"{label}: the test year itself")
    ax.axhline(SWITCH_OE, color=SERIES[1], lw=1.2, ls=":")
    ax.text(len(years) - 1.05, SWITCH_OE - 0.03, "switch to waiting below this", ha="right", va="top", fontsize=7.5,
            color=SERIES[1])
    ax.axhline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Test year (October to September), 90-day link")
    ax.set_ylabel(f"Observed ÷ expected failures above {TOP:.0%} risk")
    ax.set_title("The 12 months before each year didn't foresee its calibration at the top", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "64_yearly_policy")


if __name__ == "__main__":
    main()

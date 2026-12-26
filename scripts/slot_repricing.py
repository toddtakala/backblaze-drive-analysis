"""The replacement policies repriced for the slot: a new drive put where one has just been removed fails more often.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/slot_repricing.py     # after location_study.py, policy_paths.py
    PYTHONPATH=src python scripts/slot_repricing.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/slot_repricing.py --figure

Every policy study priced the drive that goes into a slot as a generic new one: the fleet's failure rate by age year
(policy_sim's new_curve, policy_paths' H_new, the life rule's P_new). The location study found that a new drive put in
a failed drive's slot fails several times as often as one installed in a refresh, most of it in its first months, and
one put in place of a drive that left without failing is close to the refresh rate.

1. The excess by time since arrival. location_study.slot_design's Poisson model, with the arrival type split by band
   of days since arrival (0-29, 30-89, 90-364, 365+) for replacements after a failure, and one ratio for replacements
   after a drive left (too few failures to split). Adjusted for drive model, datacenter, half-year of arrival and the
   rest of the pod's record; standard errors clustered by vault. The replacement's cumulative hazard is then the
   fleet's new-drive curve with its hazard multiplied band by band.

2. Which removals carry it. Drive Stats records a drive pulled on a SMART warning as a failure, so "after a failure"
   in the data already mixes failures with proactive pulls, and doesn't say which carries the excess. Three scenarios:
     fresh               every replacement is a generic new drive (the studies as published);
     every removal       the excess follows every removal Backblaze would count, failures and alarm swaps alike: the
                         slot, not the failure, is what fails again;
     failures only       the excess follows only unplanned failures; a drive swapped on an alarm is replaced like one
                         that left without failing;
     measured split      from slot_pull_split.py: a replacement after a drive that was warned and kept reporting to
                         its last day (a pull) carries 2.6 times the new-pod rate, one after any other failure 5.8
                         times; alarm swaps get the first, unplanned failures the second (each the band shape of
                         the overall excess, scaled to its own ratio).
   The excess's own uncertainty runs through the first two as its interval's ends (every band's log ratio scaled by
   the overall ratio's interval over its estimate).

3. The policies rescored. On the drives' histories (policy_paths' scoring: a swap costs 1 plus c x its replacement's
   cumulative hazard to the slot's end; a failure costs c plus c x its replacement's hazard to the window's end), and
   in the five-year simulation (policy_sim with replacement_curves). The two main designs at their own links: the
   3-year test with a 365-day link and the 1-year test with a 90-day link. The life rule's threshold, 1/c + P_new(L),
   is also recomputed with the swap's replacement risk and put on the nearest threshold of the cached alarm grid.
   Paired intervals: 1,000 replicates resampling drive models, as in policy_paths.

Writes reports/slot_repricing.json and reports/tables/slot_repricing_*.csv; figure 69.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402
import policy_paths as pp  # noqa: E402
import recalibrated_trigger_study as rt  # noqa: E402
import risk_policy_study as rp  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402

TABLES = rp.TABLES
BANDS_D = [0, 30, 90, 365]
BAND_LABELS = ls.PIECE_LABELS
PULL_SPLIT = Path("reports/slot_pull_split.json")   # scripts/slot_pull_split.py: the excess after a pull and after a death
SCENARIOS = ("fresh", "every removal", "failures only") + (("measured split",) if PULL_SPLIT.exists() else ())
POLICIES = ("SMART rule", "landmark: life rule", "recal: life rule", "landmark: best in hindsight")
PAIRS = [("landmark: life rule", "run to failure"), ("landmark: life rule", "SMART rule"),
         ("recal: life rule", "SMART rule"), ("landmark: repriced life rule", "landmark: life rule"),
         ("recal: repriced life rule", "recal: life rule"), ("SMART rule", "run to failure")]


# ---------------------------------------------------------------- 1. the excess by time since arrival

def excess_by_band() -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    s = ls.expected(ls.stints())
    a = ls.arrivals(s)
    _, d = ls.slot_design(a, s)
    cols = []
    for i, lab in enumerate(BAND_LABELS):
        c = f"fail_b{i}"
        d[c] = ((d.type == "after a failure") & (d.piece == lab)).astype(int)
        cols.append(c)
    d["left"] = (d.type == "after a drive left").astype(int)
    f = ("y ~ " + " + ".join(cols) + " + left + lpod + C(piece) + C(model) + C(dc) + C(half)")
    m = smf.glm(f, data=d, family=sm.families.Poisson(), offset=d.logx).fit(
        cov_type="cluster", cov_kwds={"groups": d.vault_id.to_numpy()})
    ci = lambda k: {"rr": float(np.exp(m.params[k])), "lo": float(np.exp(m.params[k] - 1.96 * m.bse[k])),  # noqa: E731
                    "hi": float(np.exp(m.params[k] + 1.96 * m.bse[k]))}
    out = {"after a failure": {lab: ci(c) | {"failures": int(d.loc[d[c] == 1, "y"].sum())}
                               for lab, c in zip(BAND_LABELS, cols)},
           "after a drive left": ci("left") | {"failures": int(d.loc[d.left == 1, "y"].sum())}}
    # the overall ratio, for the interval scaling: the single-ratio model of the location study
    loc = json.loads(Path("reports/location.json").read_text())["slot_memory"]["rate_ratio_vs_refresh"]
    out["overall"] = loc
    return out


def hazard_curve(new_curve: np.ndarray, mult_by_band: list[float]) -> np.ndarray:
    """new_curve's hazard multiplied band by band in time since arrival (the curve's age is time in the slot)."""
    h = np.diff(new_curve) / ps.GRID_STEP
    t_d = ps._AGES[:-1] * 365.25
    k = np.searchsorted(BANDS_D, t_d, side="right") - 1
    return np.concatenate([[0.0], np.cumsum(h * np.asarray(mult_by_band)[k] * ps.GRID_STEP)])


def curves_for(ex: dict, new_curve: np.ndarray) -> dict:
    """Replacement curves after a failure (est, lo, hi) and after a drive left."""
    o = ex["overall"]["after a failure"]
    est = np.array([ex["after a failure"][b]["rr"] for b in BAND_LABELS])
    out = {"fresh": new_curve, "left": hazard_curve(new_curve, [ex["after a drive left"]["rr"]] * len(BAND_LABELS))}
    for name in ("est", "lo", "hi"):
        scale = np.log(o["rr" if name == "est" else name]) / np.log(o["rr"])
        out[f"fail_{name}"] = hazard_curve(new_curve, list(np.exp(np.log(est) * scale)))
    if PULL_SPLIT.exists():
        two = json.loads(PULL_SPLIT.read_text())["two_way"]["all follow-up"]
        for kind, key in (("pulled", "after a failure: pulled"), ("notpulled", "after a failure: not pulled")):
            for name in ("est", "lo", "hi"):
                scale = np.log(two[key]["rr" if name == "est" else name]) / np.log(o["rr"])
                out[f"{kind}_{name}"] = hazard_curve(new_curve, list(np.exp(np.log(est) * scale)))
    return out


def scenario_curves(C: dict, scenario: str, bound: str = "est") -> tuple[np.ndarray, np.ndarray]:
    """(after an unplanned failure, after an alarm swap) for a scenario."""
    if scenario == "fresh":
        return C["fresh"], C["fresh"]
    if scenario == "every removal":
        return C[f"fail_{bound}"], C[f"fail_{bound}"]
    if scenario == "measured split":
        return C[f"notpulled_{bound}"], C[f"pulled_{bound}"]
    return C[f"fail_{bound}"], C["left"]


# ---------------------------------------------------------------- 3. the policies on the drives' histories

def path_cost(a: pd.DataFrame, fa: np.ndarray, c: float, H_fail: np.ndarray, H_swap: np.ndarray) -> np.ndarray:
    """policy_paths.drive_cost with the replacement's curve by why the slot was emptied."""
    ev = a.event.to_numpy(bool)
    ld = a.ld.to_numpy(float)
    W = float(ld.max())
    end = np.where(ev, W, ld)
    h = lambda H, days: np.interp(np.maximum(days, 0) / 365.25, ps._AGES, H)  # noqa: E731
    has = ~np.isnan(fa)
    swap = has & ((fa < ld) | ~ev)
    rtf = c * ev * (1 + np.where(ev, h(H_fail, W - ld), 0.0))
    return np.where(swap, 1 + c * h(H_swap, end - np.where(has, fa, 0)), rtf)


def repriced_columns(design: str, L: int, ths: list[float], c: float, pn: float) -> dict:
    """The life rule at 1/c + pn on each risk's raw scale, at the nearest cached threshold."""
    run = json.loads(Path("reports/wait_memory.json").read_text())[f"{design}|{L}"]
    t = 1 / c + pn
    raw = {"landmark": t, "recal": rt.raw_threshold(t, run["recal"]["a"], run["recal"]["b"]) if t < 1 else np.inf}
    lt_ = np.log(np.asarray(ths))
    out = {}
    for name, col in (("landmark", "lmk_first"), ("recal", "risk_first")):
        if not np.isfinite(raw[name]):
            continue
        k = int(np.argmin(np.abs(lt_ - np.log(raw[name]))))
        out[f"{name}: repriced life rule"] = {"column": f"{col}_{k}", "rule": t, "raw": raw[name], "grid": ths[k]}
    return out


def score_paths(C: dict, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    picks = pd.read_csv(TABLES / "wait_memory_picks.csv")
    rows, pairs, rules = [], [], []
    for design, (_, window, L) in rp.DESIGNS.items():
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_memory.parquet"
        ths = json.loads(Path(str(p) + ".json").read_text())["thresholds"]
        a = pd.read_parquet(p)
        codes, uniq = pd.factorize(a.model)
        g = picks[(picks.design == design) & (picks.link_d == L)]
        for c, gc in g.groupby("cost_ratio"):
            cols = {pol: col for pol, col in zip(gc.policy, gc.column) if pol in POLICIES}
            for scen in SCENARIOS:
                for bound in (("est",) if scen == "fresh" else ("est", "lo", "hi")):
                    Hf, Hs = scenario_curves(C, scen, bound)
                    pn = float(1 - np.exp(-np.interp(L / 365.25, ps._AGES, Hs)))
                    rep = repriced_columns(design, L, ths, c, pn)
                    allc = cols | {k: v["column"] for k, v in rep.items()}
                    sums = {"run to failure": np.bincount(codes, path_cost(a, np.full(len(a), np.nan), c, Hf, Hs),
                                                          len(uniq))}
                    for pol, col in allc.items():
                        sums[pol] = np.bincount(codes, path_cost(a, a[col].to_numpy(float), c, Hf, Hs), len(uniq))
                    for name, pre in (("landmark", "lmk_first"), ("recal", "risk_first")):
                        tot = [path_cost(a, a[f"{pre}_{k}"].to_numpy(float), c, Hf, Hs).sum() for k in range(len(ths))]
                        k = int(np.argmin(tot))
                        sums[f"{name}: best on the paths"] = np.bincount(
                            codes, path_cost(a, a[f"{pre}_{k}"].to_numpy(float), c, Hf, Hs), len(uniq))
                        rules.append({"design": design, "link_d": L, "cost_ratio": c, "scenario": scen, "bound": bound,
                                      "risk": name, "best_on_paths_raw": ths[k]})
                    base = sums["run to failure"].sum()
                    for pol, v in sums.items():
                        rows.append({"design": design, "link_d": L, "cost_ratio": c, "scenario": scen, "bound": bound,
                                     "policy": pol, "cost": float(v.sum()), "cost_vs_rtf": float(v.sum() / base)})
                    for k_, v in rep.items():
                        rules.append({"design": design, "link_d": L, "cost_ratio": c, "scenario": scen, "bound": bound,
                                      "risk": k_.split(":")[0], "p_new": pn, "life_rule": v["rule"],
                                      "life_rule_raw": v["raw"], "grid_raw": v["grid"]})
                    if bound == "est":
                        pp.PAIRS = PAIRS
                        for (pol, ref), (lo, hi) in pp.pair_intervals(sums, rng).items():
                            pairs.append({"design": design, "link_d": L, "cost_ratio": c, "scenario": scen,
                                          "policy": pol, "against": ref,
                                          "point_pts": 100 * (sums[pol].sum() - sums[ref].sum()) / base,
                                          "lo_pts": lo, "hi_pts": hi})
            r = pd.DataFrame(rows)
            r = r[(r.design == design) & (r.cost_ratio == c) & (r.bound == "est")]
            print(f"{design}, {c}:1  " + "  |  ".join(
                f"{sc}: " + " ".join(f"{p_.split(':')[0][:4]}{'*' if 'repriced' in p_ else ''}"
                                     f"{'/best' if 'best on' in p_ else ''} {100 * v:.1f}"
                                     for p_, v in zip(x.policy, x.cost_vs_rtf) if p_ != "run to failure"
                                     and ("life" in p_ or "best on" in p_ or p_ == "SMART rule"))
                for sc, x in r.groupby("scenario", sort=False)), flush=True)
    pr = pd.DataFrame(pairs)
    pr["clear"] = (pr.hi_pts < 0) | (pr.lo_pts > 0)
    return pd.DataFrame(rows), pr, pd.DataFrame(rules)


# ---------------------------------------------------------------- 3. the policies in the simulation

def simulate_all(C: dict) -> pd.DataFrame:
    picks = pd.read_csv(TABLES / "wait_memory_picks.csv")
    fd = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
    slots = ps.build_slots(fd, rp.FREEZE)
    curves = ps.curves_from_life_models(life)
    rows = []
    for design, (_, window, L) in rp.DESIGNS.items():
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_memory.parquet"
        ths = json.loads(Path(str(p) + ".json").read_text())["thresholds"]
        a = pd.read_parquet(p)
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        q = lambda col: ps.params_from_alarms(*args, a[col].to_numpy(float), L)  # noqa: E731
        g = picks[(picks.design == design) & (picks.link_d == L)]
        for c, gc in g.groupby("cost_ratio"):
            cols = {pol: col for pol, col in zip(gc.policy, gc.column) if pol in POLICIES}
            for scen in SCENARIOS:
                Hf, Hs = scenario_curves(C, scen)
                rc = {"failure": Hf, "alarm_true": Hs, "alarm_false": Hs}
                pn = float(1 - np.exp(-np.interp(L / 365.25, ps._AGES, Hs)))
                allc = {"run to failure": "rule_first"} | cols | {
                    k: v["column"] for k, v in repriced_columns(design, L, ths, c, pn).items()}
                for pol, col in allc.items():
                    policy = "run to failure" if pol == "run to failure" else "monitoring"
                    tabs = []
                    for seed in range(rp.SEEDS):
                        t = ps.summarize(ps.simulate(slots, curves, C["fresh"], {}, q(col), policy, rp.HORIZON_Y,
                                                     seed=seed, replacement_curves=rc), len(slots), policy, rp.HORIZON_Y)
                        t["cost"] = ps.cost(t, c)
                        tabs.append(t.drop(columns=["policy", "year", "slots"]).sum())
                    m = pd.DataFrame(tabs).mean()
                    rows.append({"design": design, "link_d": L, "cost_ratio": c, "scenario": scen, "policy": pol,
                                 **m.to_dict()})
            r = pd.DataFrame(rows)
            r = r[(r.design == design) & (r.cost_ratio == c)]
            print(f"sim {design}, {c}:1  " + "  |  ".join(
                f"{sc}: " + " ".join(f"{p_[:12]} {100 * v / x.cost.iloc[0]:.1f}" for p_, v in zip(x.policy, x.cost)
                                     if p_ != "run to failure") for sc, x in r.groupby("scenario", sort=False)),
                  flush=True)
    out = pd.DataFrame(rows)
    key = out.design + "|" + out.cost_ratio.astype(str) + "|" + out.scenario
    base = out[out.policy == "run to failure"].set_index(key[out.policy == "run to failure"]).cost
    out["cost_vs_rtf"] = out.cost / key.map(base)
    return out


def check_fresh(paths: pd.DataFrame, sim: pd.DataFrame) -> dict:
    """The fresh scenario must reproduce policy_paths and wait_memory_study (same alarms, same curve, same seeds)."""
    old_p = pd.read_csv(TABLES / "policy_paths_summary.csv")
    old_p = old_p[old_p.source == "wait_memory"]
    old_s = pd.read_csv(TABLES / "wait_memory_summary.csv")
    worst_p = worst_s = 0.0
    for design, (_, _, L) in rp.DESIGNS.items():
        for pol in POLICIES:
            for c in rp.COST_RATIOS:
                new = paths[(paths.design == design) & (paths.scenario == "fresh") & (paths.policy == pol)
                            & (paths.cost_ratio == c)].cost_vs_rtf
                old = old_p[(old_p.design == design) & (old_p.link_d == L) & (old_p.policy == pol)
                            & (old_p.cost_ratio == c)].path_cost_vs_rtf
                if len(new) and len(old):
                    worst_p = max(worst_p, abs(float(new.iloc[0]) - float(old.iloc[0])))
                new = sim[(sim.design == design) & (sim.scenario == "fresh") & (sim.policy == pol)
                          & (sim.cost_ratio == c)].cost_vs_rtf
                old = old_s[(old_s.design == design) & (old_s.link_d == L) & (old_s.policy == pol)
                            & (old_s.cost_ratio == c)].cost_vs_rtf
                if len(new) and len(old):
                    worst_s = max(worst_s, abs(float(new.iloc[0]) - float(old.iloc[0])))
    return {"paths_max_abs_diff": worst_p, "simulation_max_abs_diff": worst_s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--no-sim", action="store_true", help="skip the simulation")
    a_ = ap.parse_args()
    if a_.figure:
        return figure()
    ex = excess_by_band()
    print(json.dumps(ex, indent=1), flush=True)
    C = curves_for(ex, pp.new_curve())
    p_new = {name: {f"{d}d": float(1 - np.exp(-np.interp(d / 365.25, ps._AGES, H))) for d in (30, 90, 365, 1826)}
             for name, H in C.items()}
    print(json.dumps(p_new, indent=1), flush=True)
    paths, pairs, rules = score_paths(C, np.random.default_rng(0))
    TABLES.mkdir(exist_ok=True)
    paths.to_csv(TABLES / "slot_repricing_paths.csv", index=False)
    pairs.to_csv(TABLES / "slot_repricing_pairs.csv", index=False)
    rules.to_csv(TABLES / "slot_repricing_rules.csv", index=False)
    res = {"excess": ex, "p_new": p_new, "scenarios": list(SCENARIOS), "bands_days": BANDS_D}
    if not a_.no_sim:
        sim = simulate_all(C)
        sim.to_csv(TABLES / "slot_repricing_sim.csv", index=False)
        res["check_fresh"] = check_fresh(paths, sim)
        print(json.dumps(res["check_fresh"]), flush=True)
    Path("reports/slot_repricing.json").write_text(json.dumps(res, indent=1) + "\n")
    figure()


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    res = json.loads(Path("reports/slot_repricing.json").read_text())
    paths = pd.read_csv(TABLES / "slot_repricing_paths.csv")
    fig, ax = plt.subplots(2, 2, figsize=(13.6, 9.8))

    a = ax[0, 0]
    ex = res["excess"]["after a failure"]
    x = np.arange(len(BAND_LABELS))
    rr = np.array([ex[b]["rr"] for b in BAND_LABELS])
    lo = np.array([ex[b]["lo"] for b in BAND_LABELS])
    hi = np.array([ex[b]["hi"] for b in BAND_LABELS])
    a.errorbar(x, rr, yerr=[rr - lo, hi - rr], fmt="o", color=SERIES[1], capsize=4, ms=7, label="after a failure")
    lf = res["excess"]["after a drive left"]
    a.axhspan(lf["lo"], lf["hi"], color=SERIES[0], alpha=0.12, lw=0)
    a.axhline(lf["rr"], color=SERIES[0], lw=1.5, ls="--", label=f"after a drive left: {lf['rr']:.1f} ({lf['lo']:.1f}-{lf['hi']:.1f})")
    a.axhline(1, color=TEXT_2, lw=0.8)
    for xi, r_, b in zip(x, rr, BAND_LABELS):
        a.text(xi + 0.08, r_, f"{r_:.1f}x ({ex[b]['failures']} failures)", va="center", fontsize=9)
    a.set_yscale("log")
    a.set_xticks(x, BAND_LABELS)
    a.set(xlabel="time in the slot", ylabel="failure rate against a refresh install", xlim=(-0.4, 3.9),
          title="A replacement's excess, by time since it arrived")
    a.legend(fontsize=8.5, loc="upper right")

    a = ax[0, 1]
    pn = res["p_new"]
    names = [("fresh", "generic new drive"), ("left", "after a drive left"), ("fail_est", "after a failure")]
    days = ["30d", "90d", "365d", "1826d"]
    w = 0.26
    for i, (k, lab) in enumerate(names):
        v = [100 * pn[k][d] for d in days]
        a.bar(np.arange(4) + (i - 1) * w, v, w, color=[NEUTRAL, SERIES[0], SERIES[1]][i], label=lab)
        for j, vv in enumerate(v):
            a.text(j + (i - 1) * w, vv + 0.15, f"{vv:.1f}", ha="center", fontsize=8)
    a.set_xticks(np.arange(4), ["30 days", "90 days", "1 year", "5 years"])
    a.set(ylabel="% of replacements failing within", title="P_new: the chance the replacement fails")
    a.legend(fontsize=8.5, loc="upper left")

    pols = [("SMART rule", "SMART rule", SERIES[3]), ("landmark: life rule", "landmark life rule", SERIES[0]),
            ("recal: life rule", "recalibrated life rule", SERIES[2])]
    ls_ = {"fresh": "-", "every removal": "--", "failures only": ":", "measured split": "-."}
    top = 160
    for k_, design in enumerate(rp.DESIGNS):
        a = ax[1, k_]
        d = paths[(paths.design == design) & (paths.bound == "est")]
        crs = sorted(d.cost_ratio.unique())
        xs = np.arange(len(crs))
        for pol, lab, cl in pols:
            for scen in SCENARIOS:
                v = 100 * d[(d.policy == pol) & (d.scenario == scen)].set_index("cost_ratio").cost_vs_rtf.reindex(crs)
                a.plot(xs, np.minimum(v.to_numpy(), top), marker="o", ms=4, color=cl, ls=ls_[scen], lw=1.6)
            vs = np.array([100 * d[(d.policy == pol) & (d.scenario == sc)].set_index("cost_ratio").cost_vs_rtf
                           .reindex(crs).to_numpy() for sc in SCENARIOS])
            for xi in xs:
                if vs[:, xi].max() > top:
                    a.text(xi + 0.08, top - 9, f"{lab}\noff scale:\n{vs[:, xi].min():.0f}-{vs[:, xi].max():.0f}%",
                           fontsize=7.8, color=cl, va="top")
        a.axhline(100, color=TEXT_2, lw=0.8)
        a.set_xticks(xs, [f"{c}:1" for c in crs])
        a.set_ylim(30, top + 5)
        a.set(xlabel="cost ratio (unplanned failure : planned swap)", ylabel="% of running to failure, on the drives",
              title=f"{design}: scored on the drives' histories")
        if k_ == 0:
            from matplotlib.lines import Line2D
            hs = [Line2D([], [], color=cl, lw=2, label=lab) for _, lab, cl in pols] + \
                 [Line2D([], [], color=TEXT_2, lw=1.6, ls=ls_[sc], label=f"replacements: {sc}") for sc in SCENARIOS]
            a.legend(handles=hs, fontsize=7.8, loc="upper right", ncol=1)
    fig.tight_layout()
    save(fig, "69_slot_repricing")


if __name__ == "__main__":
    main()

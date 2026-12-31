"""The action plan priced on the per-tome fault tree: the deadline action 1 already sets, and the order in which to
replace HUH721212ALN604.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/plan_pricing.py   # after model_mixing.py
    PYTHONPATH=src python scripts/plan_pricing.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/plan_pricing.py --figure

1. Action 1's deadline. The SMART alarm includes any pending or offline-uncorrectable sector, so on a model under
the alarm policy a drive with a pending sector is pulled at the next weekly poll: its episode ends 1 to 8 days after
onset (the poll's wait, uniform over the week, plus a day to pull it). Models where replacing on an alarm doesn't pay
at 10:1 (action 3: watch only) and ST24000NM002H (action 2: outside the alarm policy) keep action 4's 30 days.
A deadline scales a drive's pending prevalence by r(D) (scripts/pending_deadline.py, day by day); a mix of deadlines
averages r over them. A drive's prevalence for the rebuild's read is its model's times k, where k(D) is the factor
on every tome's prevalence that gives the deadline's measured chance of meeting a pending sector, failure-weighted,
with the base chance and residual frailty from scripts/model_mixing.py. So a uniform deadline reproduces the tree's.

Action 1 also more than doubles removals: in the policy simulation, recorded removals go from 6,010 a year run to
failure to 13,950 under monitoring, of which 2,890 unplanned. If a planned swap takes the slot out for the same
rebuild window as a failure, drives go down 2.3 times as often while the failures that can't wait fall to 0.48 of
the rate; if the swap copies the drive before pulling it, the slot never goes down for it and both rates are 0.48.
The tree's rates are today's removals, which already include the pulls Backblaze makes now, so the two are bounds,
not estimates.

2. Replacing HUH721212ALN604, under the plan's deadlines. A replaced drive takes the fleet's mean failure and pending
rates. Three orders, by pod (a pod's drives sit one per tome across its vault): oldest pod first; vault by vault,
riskiest vault first; and greedily, the pod whose replacement removes the most risk per drive at each step.

And whether replacing them all now pays on failures alone, against following the monitored replacement age (7.6
years at 10:1, from the policy simulation): each drive's Weibull life (beta 2.17, eta 16.0 years), an alarm catching
89% of its failures in time (a caught failure costs one planned swap, a missed one 10), and a new drive failing at
1.0% a year with 53% caught, over 5 years. A programme that replaces them at an even pace through one year is priced
by the fleet's expected data-loss events during it, for each order.

Writes reports/plan_pricing.json and reports/tables/plan_pricing_*.csv; figure 77.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).parent))
import model_mixing as mm  # noqa: E402

from bbrel import alarms  # noqa: E402

TABLES = Path("reports/tables")
OUT = Path("reports/plan_pricing.json")
DEADLINE = Path("reports/pending_deadline.json")
RISK = TABLES / "cm_post_alarm_risk.csv"
REPLACE_AGES = TABLES / "policy_sim_replacement_ages.csv"
WEIBULL = TABLES / "weibull_by_model.csv"
CF_CP = 10
POLL_D = 7
PULL_D = 1
SLOW_D = 14
ACTION4_D = 30
OUTSIDE = ("ST24000NM002H",)                  # action 2: outside the alarm policy
WORST = "HUH721212ALN604"
HORIZON_Y = 5.0
NEW_AFR, NEW_CATCH = 0.010, 0.53          # a new drive: the fleet's rate to age 2.5, the catch in its first year
HUH_CATCH = 0.886                         # the alarm's catch for HUH721212ALN604 (monitoring efficacy by model)


def ratio_for(days: np.ndarray, dl: pd.DataFrame) -> float:
    """Prevalence ratio for episodes ending at a deadline drawn evenly from days."""
    r = dl.set_index("deadline_d").prevalence_ratio
    return float(np.mean([r[float(x)] for x in days]))


def q_for_ratio(ratio: float, dl: pd.DataFrame) -> float:
    """The read's chance of a pending sector at a prevalence ratio, interpolated on the day-by-day table."""
    t = dl.sort_values("prevalence_ratio")
    return float(np.interp(ratio, np.r_[0, t.prevalence_ratio], np.r_[0, t.q]))


def main() -> None:
    rng = np.random.default_rng(0)
    c = mm.setup(rng)
    ft, r, onset, d, base = c["ft"], c["r"], c["onset"], c["d"], c["base"]
    lam_scale, prev_mean, t2, q_base, wts, rel_b = (c[k] for k in ("lam_scale", "prev_mean", "t2_res", "q_base",
                                                                    "wts", "rel_b"))
    dl = pd.DataFrame(json.loads(DEADLINE.read_text())["deadlines"]).dropna(subset=["deadline_d"])
    ps = c["M"]["policy_sim"]["base"]
    rtf, mon = ps["run to failure"], ps["monitoring"]
    down_x = mon["removals_backblaze"] / rtf["unplanned_failures"]
    fail_x = mon["unplanned_failures"] / rtf["unplanned_failures"]

    # k: the factor on prevalence that gives a deadline's chance of a pending sector, failure-weighted
    def k_for_q(q: float) -> float:
        if q <= 0:
            return 0.0
        return brentq(lambda k: float((wts * (1 - (1 - q_base) ** (rel_b * k))).sum() / wts.sum()) - q, 1e-9, 1.0)

    risk = pd.read_csv(RISK)
    watch = risk[(risk.by == "model") & (risk.breakeven_cf_cp > CF_CP)].group.tolist()
    long_models = set(watch) | set(OUTSIDE)
    fast = np.arange(PULL_D, POLL_D + PULL_D + 1)                     # 1..8 days
    slow = np.arange(PULL_D, SLOW_D + PULL_D + 1)                     # 1..15 days
    deadlines = {"none": None, "30 d": np.array([ACTION4_D]), "1-8 d": fast, "1-15 d": slow}
    k = {}
    for name, days in deadlines.items():
        if days is None:
            k[name] = 1.0
            continue
        rat = ratio_for(days, dl)
        k[name] = k_for_q(q_for_ratio(rat, dl))
    print({"watch_only": watch, "k": k, "down_x": down_x, "fail_x": fail_x}, flush=True)

    stand = mm.tomes(d, c["arr"][mm.ARRANGEMENTS[0]][0]).sort_values(["tome", "slot"])

    def price(t: pd.DataFrame, short: str | None, down: float = 1.0, fail: float = 1.0) -> np.ndarray:
        """Each tome's data-loss frequency: alarm models at the short deadline, the rest at 30 days."""
        t = t.sort_values(["tome", "slot"])
        if short is None:
            kk = np.ones(len(t))
        else:
            kk = np.where(t.model.isin(long_models), k["30 d"], k[short])
        g = t.assign(pq=t.prev * kk).groupby("tome", sort=True)
        lam = np.stack(g.afr.apply(lambda v: v.to_numpy() * lam_scale).to_numpy())
        rel = g.prev.mean().to_numpy() / prev_mean
        rel_q = g.pq.mean().to_numpy() / prev_mean
        f = mm.tree_by_tome(lam, rel, ft, onset, r["cluster_rr"], r["cluster_weeks"], t2, q_base, rel_q=rel_q,
                            down=down, fail=fail)
        return f[:, :2].sum(1)

    def replaced(t: pd.DataFrame, mask: pd.Series | np.ndarray) -> pd.DataFrame:
        t = t.copy()
        t.loc[mask, ["afr", "prev"]] = [base.afr.mean(), prev_mean]
        t.loc[mask, "model"] = "new"
        return t

    scen = []
    huh = stand.model == WORST
    for name, t_, short, dn, fl in (
            ("no deadline", stand, None, 1, 1),
            ("action 4 alone: 30 days", stand, "30 d", 1, 1),
            ("the plan: alarm pull at the poll (1-8 d), others 30 d", stand, "1-8 d", 1, 1),
            ("the plan, alarm pull within 1-15 d", stand, "1-15 d", 1, 1),
            ("the plan, swaps copy the drive first", stand, "1-8 d", fail_x, fail_x),
            ("the plan, swaps take the slot out", stand, "1-8 d", down_x, fail_x),
            (f"the plan, {WORST} replaced", replaced(stand, huh), "1-8 d", 1, 1)):
        top = price(t_, short, dn, fl)
        dom = t_.groupby("tome", sort=True).model.agg(lambda m: m.value_counts().index[0]).to_numpy()
        scen.append({"scenario": name, "top": float(top.mean()), "fleet_events_per_year": float(top.sum()),
                     "fleet_years_between_events": float(1 / top.sum()),
                     "worst_share": float(top[dom == WORST].sum() / top.sum())})
    sc = pd.DataFrame(scen)
    sc["vs_no_deadline"] = sc.top / sc.top.iloc[0]
    print(sc.to_string(), flush=True)

    # 2. the order of replacing HUH721212ALN604, under the plan
    con = alarms.connect()
    drv = con.sql(f"SELECT serial_number, first_date, entry_age_d, age_ok FROM '{mm.PROC / 'drives.parquet'}'").df()
    con.close()
    end = pd.Timestamp(mm.ls.END)
    drv["age_y"] = (drv.entry_age_d.fillna(0) + (end - pd.to_datetime(drv.first_date)).dt.days) / 365.25
    dall = d.merge(drv[["serial_number", "age_y"]], on="serial_number", how="left")
    h_all = dall[dall.model == WORST]
    pods = (h_all.groupby(["vault_id", "pod_id"]).agg(drives=("serial_number", "size"), age=("age_y", "median"))
            .reset_index())
    st = stand.merge(dall[["serial_number", "age_y"]], on="serial_number", how="left")
    print(f"{WORST}: {len(h_all):,} drives in {len(pods)} pods, {pods.vault_id.nunique()} vaults; "
          f"{int((st.model == WORST).sum()):,} in full tomes", flush=True)

    vaults = {v: g.copy() for v, g in st.groupby("vault_id")}
    vrisk = {v: float(price(g, "1-8 d").sum()) for v, g in vaults.items()}
    total0 = sum(vrisk.values())
    full_rep = float(price(replaced(stand, huh), "1-8 d").sum())
    gain_all = total0 - full_rep

    def run(order: list[tuple]) -> pd.DataFrame:
        cur = {v: g.copy() for v, g in vaults.items() if v in {p[0] for p in order}}
        cr = {v: vrisk[v] for v in cur}
        tot, n, out = total0, 0, [{"drives": 0, "fleet": total0}]
        for v, p in order:
            if v in cur:                               # a pod in a vault with no full tome changes nothing priced
                g = cur[v]
                m = (g.pod_id == p) & (g.model == WORST)
                cur[v] = replaced(g, m)
                new = float(price(cur[v], "1-8 d").sum())
                tot += new - cr[v]
                cr[v] = new
            n += int(((h_all.vault_id == v) & (h_all.pod_id == p)).sum())
            out.append({"drives": n, "fleet": tot})
        return pd.DataFrame(out)

    by_age = pods.sort_values("age", ascending=False)
    o_age = list(zip(by_age.vault_id, by_age.pod_id))
    vr = pods.assign(vr=pods.vault_id.map(vrisk)).sort_values(["vr", "age"], ascending=[False, False])
    o_vault = list(zip(vr.vault_id, vr.pod_id))
    # greedy by pod: the reduction per drive, recomputed only in the vault that changed
    cur = {v: g.copy() for v, g in vaults.items() if v in set(pods.vault_id)}
    cr = {v: vrisk[v] for v in cur}
    priced = set(zip(st[st.model == WORST].vault_id, st[st.model == WORST].pod_id))
    nd = {(v, p): int(n) for v, p, n in zip(pods.vault_id, pods.pod_id, pods.drives) if (v, p) in priced}
    unpriced = [(v, p) for v, p in zip(by_age.vault_id, by_age.pod_id) if (v, p) not in priced]

    def gain(v, p):
        g = cur[v]
        return (cr[v] - float(price(replaced(g, (g.pod_id == p) & (g.model == WORST)), "1-8 d").sum())) / nd[(v, p)]

    left = set(nd)
    cand = {vp: gain(*vp) for vp in left}
    o_greedy = []
    while left:
        vp = max(left, key=lambda x: cand[x])
        v, p = vp
        g = cur[v]
        cur[v] = replaced(g, (g.pod_id == p) & (g.model == WORST))
        cr[v] = float(price(cur[v], "1-8 d").sum())
        o_greedy.append(vp)
        left.discard(vp)
        for x in [x for x in left if x[0] == v]:
            cand[x] = gain(*x)
    o_greedy += unpriced
    # a rule a technician can follow: one pod from each vault built wholly of the model in turn, oldest pod first
    # within a vault, then the rest oldest first
    nh = pods.groupby("vault_id").size()
    full_v = nh[nh == nh.max()].index
    fv = by_age[by_age.vault_id.isin(full_v)].copy()
    fv["round"] = fv.groupby("vault_id").cumcount()
    o_turn = list(zip(*[fv.sort_values(["round", "age"], ascending=[True, False])[c] for c in ("vault_id", "pod_id")]))
    o_turn += [vp for vp in o_age if vp not in set(o_turn)]
    curves = []
    for name, o in (("oldest pod first", o_age), ("riskiest vault first", o_vault),
                    ("one pod per vault in turn", o_turn), ("greedy by pod", o_greedy)):
        cv = run(o).assign(order=name)
        cv["share_of_gain"] = (total0 - cv.fleet) / gain_all
        curves.append(cv)
    cv = pd.concat(curves, ignore_index=True)
    reach = []
    for name, g in cv.groupby("order", sort=False):
        row = {"order": name}
        for s_ in (0.5, 0.8, 0.9):
            row[f"drives_for_{int(100 * s_)}pct"] = int(g[g.share_of_gain >= s_ - 1e-9].drives.min())
        reach.append(row)
    reach = pd.DataFrame(reach)
    go = pd.DataFrame(o_greedy, columns=["vault_id", "pod_id"]).merge(pods, on=["vault_id", "pod_id"])
    go["step"] = np.arange(1, len(go) + 1)
    go["cum_drives"] = go.drives.cumsum()
    go["pods_in_vault_so_far"] = go.groupby("vault_id").cumcount() + 1
    go["vault_huh_pods"] = go.vault_id.map(pods.groupby("vault_id").size())
    go.to_csv(TABLES / "plan_pricing_greedy_order.csv", index=False)
    first = go[go.cum_drives <= int(reach[reach.order == "greedy by pod"].drives_for_80pct.iloc[0])]
    pattern = {"pods_for_80pct": int(len(first)), "vaults_touched_for_80pct": int(first.vault_id.nunique()),
               "vaults_with_huh": int(pods.vault_id.nunique()),
               "share_of_vault_huh_pods_taken": float((first.groupby("vault_id").size()
                                                       / first.vault_id.map(pods.groupby("vault_id").size())
                                                       .groupby(first.vault_id).first()).mean()),
               "vaults_wholly_of_model": int((pods.groupby("vault_id").size() == 20).sum()),
               "drives_in_those_vaults": int(pods[pods.vault_id.map(pods.groupby("vault_id").size()) == 20].drives.sum()),
               "huh_pods_per_vault": pods.groupby("vault_id").size().describe().to_dict(),
               "drives_per_pod": pods.drives.describe().to_dict()}
    print(pattern, flush=True)
    print(reach.to_string(), flush=True)

    # 3. does replacing them all now pay on failures alone, against the monitored replacement age?
    wb = pd.read_csv(WEIBULL).set_index("model").loc[WORST]
    beta, eta = float(wb.beta), float(wb.eta)
    ra = pd.read_csv(REPLACE_AGES)
    T = float(ra[(ra.model == WORST) & (ra.cost_ratio == CF_CP)].t_star_with_monitoring_y.iloc[0])
    cf = HUH_CATCH * 1 + (1 - HUH_CATCH) * CF_CP
    r_new = NEW_AFR * (NEW_CATCH * 1 + (1 - NEW_CATCH) * CF_CP)
    S = lambda a: np.exp(-(np.maximum(a, 0) / eta) ** beta)  # noqa: E731
    h = lambda a: beta / eta * (np.maximum(a, 1e-9) / eta) ** (beta - 1)  # noqa: E731
    ages = h_all.age_y.to_numpy()
    tt = np.linspace(0, HORIZON_Y, 501)
    dt = tt[1] - tt[0]

    def cost_wait(a: float) -> float:
        if a >= T:
            return 1 + r_new * HORIZON_Y
        stop = min(T - a, HORIZON_Y)
        t = tt[tt <= stop]
        dens = S(a + t) / S(a) * h(a + t)
        c_ = float(np.sum(dens * (cf + r_new * (HORIZON_Y - t))) * dt)
        surv = float(S(a + stop) / S(a))
        return c_ + (surv * (1 + r_new * (HORIZON_Y - stop)) if stop < HORIZON_Y else 0.0)

    cw = np.array([cost_wait(a) for a in ages])
    cn = 1 + r_new * HORIZON_Y
    past = ages >= T
    econ = {"beta": beta, "eta": eta, "t_star_monitored_y": T, "cost_failure": cf, "new_cost_per_year": r_new,
            "drives": int(len(ages)), "past_t_star": int(past.sum()), "median_age_y": float(np.median(ages)),
            "cost_now": float(cn * len(ages)), "cost_wait": float(cw.sum()),
            "extra_cost_now": float(cn * len(ages) - cw.sum()),
            "extra_cost_now_younger": float((cn - cw[~past]).sum())}

    econ.update({f"past_t_star_within_{m}m": int((ages + m / 12 >= T).sum()) for m in (6, 12)})
    econ["age_quantiles_y"] = {str(q): float(np.quantile(ages, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    print(econ, flush=True)

    # a year-long programme at an even pace: the fleet's expected data-loss events during it, by order
    prog = {name: float(np.trapezoid(g.fleet, g.drives) / g.drives.max()) for name, g in cv.groupby("order", sort=False)}
    prog_none = total0
    print({"programme_events": prog, "none": prog_none, "after": full_rep}, flush=True)
    TABLES.mkdir(exist_ok=True)
    sc.to_csv(TABLES / "plan_pricing_scenarios.csv", index=False)
    cv.to_csv(TABLES / "plan_pricing_order.csv", index=False)
    reach.to_csv(TABLES / "plan_pricing_order_reach.csv", index=False)
    res = {"date": str(mm.ls.END.date()), "cf_cp": CF_CP, "watch_only": watch, "outside_alarm_policy": list(OUTSIDE),
           "k": k, "down_x": down_x, "fail_x": fail_x, "scenarios": sc.to_dict(orient="records"),
           "worst": {"model": WORST, "drives": int(len(h_all)), "pods": int(len(pods)),
                     "vaults": int(pods.vault_id.nunique()), "drives_in_full_tomes": int((st.model == WORST).sum()),
                     "fleet_now": total0, "fleet_all_replaced": full_rep, "reach": reach.to_dict(orient="records")},
           "economics": econ, "programme_events_per_year": prog, "greedy_pattern": pattern}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, save, setup
    setup()
    res = json.loads(OUT.read_text())
    sc = pd.DataFrame(res["scenarios"])
    cv = pd.read_csv(TABLES / "plan_pricing_order.csv")
    fig, ax = plt.subplots(1, 2, figsize=(14.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    a = ax[0]
    y = np.arange(len(sc))[::-1]
    cols = [NEUTRAL, SERIES[0], SERIES[2], SERIES[2], SERIES[1], SERIES[3], SERIES[4]][: len(sc)]
    a.barh(y, 1e6 * sc.top, color=cols, height=0.6)
    for yi, (_, row) in zip(y, sc.iterrows()):
        v = 1e6 * row.top
        a.text(v * 1.15, yi, (f"{v:.2f}" if v < 1 else f"{v:.1f}") + f"  (one in {row.fleet_years_between_events:,.0f} y)",
               va="center", fontsize=8.5)
    a.set_xscale("log")
    a.set_axisbelow(True)
    a.set_yticks(y, [s.replace("the plan, ", "plan: ").replace("the plan: ", "plan: ") for s in sc.scenario],
                 fontsize=8.5)
    a.set_xlim(1e6 * sc.top.min() / 2, 1e6 * sc.top.max() * 8)
    a.set(xlabel="data-loss events per million tome-years (log)",
          title="What the plan does to data loss\neach drive at its own model's rates")
    a = ax[1]
    w = res["worst"]
    for i, (name, g) in enumerate(cv.groupby("order", sort=False)):
        a.plot(g.drives, 100 * g.share_of_gain, color=SERIES[[0, 2, 3, 4][i % 4]], lw=2, label=name,
               ls="--" if name == "greedy by pod" else "-")
    a.axhline(80, color=NEUTRAL, lw=0.8, ls=":")
    a.set(xlabel=f"{res['worst']['model']} drives replaced", ylabel="% of the full replacement's cut",
          ylim=(0, 102), xlim=(0, w["drives"]),
          title=f"Which {w['model']} drives first\n{w['drives']:,} drives in {w['pods']} pods, under the plan")
    a.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "77_plan_pricing")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    figure() if ap.parse_args().figure else main()

"""The option to wait: a replacement threshold from a dynamic programme, against the life rule.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/wait_option_study.py
    PYTHONPATH=src python scripts/wait_option_study.py --memory       # does the past matter beyond the bin?
    PYTHONPATH=src python scripts/wait_option_study.py --figure       # redraw figure 60 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/wait_option_study.py --figure

Follow-up to life_threshold_study.py (docs/life-threshold.md). Its life rule swaps a drive when

    P(fail within the link L | today)  >=  1 / c + P_new(L)

which compares swapping today with keeping the drive for the whole link. It ignores a third choice: keep it a month
and decide again. A drive whose risk is high but steady can be watched, and one whose risk keeps climbing can still
be swapped next month. That option is worth most where the risk moves a lot from month to month.

Here the choice is made month by month. On the design's monthly training landmarks, each drive's landmark Cox risk
of failing within L (the life study's model, refitted the same way) is put in a risk bin. From one landmark to the
next, the data give, for each bin, the chance of failing within the month and the chances of moving to each bin.
A drive that leaves without failing drops out of the counts. Two problems are solved on that chain:

    the option to wait   the life rule's own bookkeeping, as the policy simulation counts: a swap costs
                         1 + c P_new(L) and saves the failures within L after it; a failure before the swap costs c.
                         Against never swapping, swapping in bin s is worth 1 + c P_new(L) - c P_L(s), with P_L the
                         chain's own L-day risk, and waiting a month keeps the choice. Value iteration on
                         V(s) = min(swap(s), (1 - f(s)) sum T(s, s') V(s')) gives the first-crossing threshold.
                         The life rule is the same problem with no second chance; waiting can only raise it.
    full renewal         no link: a swap (1) or a failure (c) puts a new drive, from the bins of drives under 31
                         days old, in the slot, and every later failure counts. Relative value iteration on the
                         average cost per slot-month. This is the cost structure without the simulation's link.

Each gives a threshold on the risk, found where swapping and waiting cost the same, interpolated in log risk between
the bins' mean model risks. Both go through life_threshold_study.py's simulation unchanged (policy_sim.simulate, the
same 365,900 slots, 5 years and 3 seeds), beside the life rule and the best threshold in hindsight.

Writes reports/tables/wait_option_*.csv and reports/wait_option.json; caches alarm days in data/survival/.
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
import risk_policy_study as rp  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import landmark as lmk  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
EDGES = np.r_[0.0, np.geomspace(2e-3, 0.8, 33), 1.0]   # risk bins on P(fail within L)
MIN_ROWS = 300            # bins with fewer drive-landmarks are merged into the one below
NEW_AGE_D = 31            # a drive this young at a landmark is a new drive
MONTH_D = 365.25 / 12


def chain_rows(design: str, lm_model: dict, L: int) -> pd.DataFrame:
    """Every monthly training landmark with its risk over L, and what happened by the next landmark."""
    (first, last), end = rp.LANDMARK_FIT[design]
    dates = rp.monthly(first, last)
    lm = pd.read_parquet(rp.CACHE / f"landmarks_{dates[0]}_{dates[-1]}.parquet")
    lm = lm[lm.model.isin(lm_model["weibull"])].reset_index(drop=True)
    X = lmk.features(lm, lm_model["weibull"], L)[lmk.FEATURES].to_numpy()
    risk = 1 - np.exp(-lm_model["H0"] * np.exp(X @ np.asarray(lm_model["gamma"])))
    fail_off, exit_off = lmk.offsets(lm)
    out = pd.DataFrame({"serial_number": lm.serial_number, "landmark": lm.landmark, "age": lm.age, "risk": risk,
                        "fail_off": fail_off, "exit_off": exit_off})
    out = out[np.isfinite(out.risk)].sort_values(["serial_number", "landmark"]).reset_index(drop=True)
    nxt = out.groupby("serial_number").landmark.shift(-1)
    gap = (nxt - out.landmark).dt.days
    out["next_risk"] = out.groupby("serial_number").risk.shift(-1).where(gap.between(27, 32))
    step = (out.landmark + pd.DateOffset(months=1) - out.landmark).dt.days
    out["fails"] = out.fail_off <= step
    out["leaves"] = ~out.fails & (out.exit_off <= step)
    last_lm = out.landmark.max()
    out = out[out.landmark < last_lm]                  # the last landmark has no next one in the file
    return out.reset_index(drop=True)


def make_bins(r: np.ndarray) -> np.ndarray:
    """EDGES with sparse bins merged down, so each has MIN_ROWS drive-landmarks."""
    e = list(EDGES)
    while True:
        n = np.histogram(r, e)[0]
        bad = [k for k in range(1, len(n)) if n[k] < MIN_ROWS]
        if not bad:
            return np.array(e)
        del e[bad[-1]]                                   # merge the highest sparse bin into the one below


def build_chain(rows: pd.DataFrame, edges: np.ndarray) -> dict:
    k = len(edges) - 1
    b = np.clip(np.searchsorted(edges, rows.risk.to_numpy(), side="right") - 1, 0, k - 1)
    seen = rows.fails | rows.next_risk.notna()            # failed, or seen at the next landmark
    f = np.bincount(b[rows.fails.to_numpy()], minlength=k)
    n = np.bincount(b[seen.to_numpy()], minlength=k)
    stay = (~rows.fails & rows.next_risk.notna()).to_numpy()
    b2 = np.clip(np.searchsorted(edges, rows.next_risk.to_numpy()[stay], side="right") - 1, 0, k - 1)
    T = np.zeros((k, k))
    np.add.at(T, (b[stay], b2), 1)
    T = T / np.maximum(T.sum(1, keepdims=True), 1)
    fail = f / np.maximum(n, 1)
    new = rows.age.to_numpy() < NEW_AGE_D
    pi0 = np.bincount(b[new], minlength=k).astype(float)
    pi0 /= pi0.sum()
    mean_risk = np.bincount(b, weights=rows.risk.to_numpy(), minlength=k) / np.maximum(np.bincount(b, minlength=k), 1)
    return {"edges": edges, "fail": fail, "T": T, "pi0": pi0, "n": n, "failures": f, "mean_risk": mean_risk,
            "new_drives": int(new.sum())}


def chain_risk_over(ch: dict, months: int) -> np.ndarray:
    """The chain's own chance of failing within `months`, from each bin, with no swap."""
    P = (1 - ch["fail"])[:, None] * ch["T"]
    s = np.ones(len(ch["fail"]))
    for _ in range(months):
        s = P @ s
    return 1 - s


def evaluate(ch: dict, swap: np.ndarray, c: float) -> float:
    """Long-run cost per slot-month of a stationary policy (swap in the bins marked), exactly: the stationary
    distribution of the slot's chain. A swap costs 1 and a failure c; both put a new drive (pi0) in the slot, and
    a swapped-in drive serves the month."""
    k = len(ch["fail"])
    start = np.where(swap[:, None], ch["pi0"][None, :], np.eye(k))   # the drive that serves the month
    fail = start @ ch["fail"]
    M = start @ (((1 - ch["fail"])[:, None] * ch["T"]) + ch["fail"][:, None] * ch["pi0"][None, :])
    cost = swap * 1.0 + c * fail
    w, v = np.linalg.eig(M.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = pi / pi.sum()
    return float(pi @ cost)


def solve(ch: dict, c: float, tol: float = 1e-12, it: int = 200_000) -> tuple[np.ndarray, np.ndarray, float]:
    """Relative value iteration on the average cost per slot-month. Returns the swap set, the gain in keeping
    over swapping in each bin (positive: swap), and the average cost."""
    fail, T, pi0 = ch["fail"], ch["T"], ch["pi0"]
    h = np.zeros(len(fail))
    for _ in range(it):
        nh = pi0 @ h
        keep = fail * (c + nh) + (1 - fail) * (T @ h)
        swap_ = 1 + pi0 @ keep
        new = np.minimum(keep, swap_)
        g = new[0]
        new = new - g
        if np.max(np.abs(new - h)) < tol:
            h = new
            break
        h = new
    nh = pi0 @ h
    keep = fail * (c + nh) + (1 - fail) * (T @ h)
    swap_ = 1 + pi0 @ keep
    return keep > swap_, keep - swap_, float(g)


def solve_stop(ch: dict, c: float, own: np.ndarray, pn: float, tol: float = 1e-13) -> tuple[np.ndarray, np.ndarray]:
    """The option to wait under the life rule's bookkeeping. Against never swapping, swapping now in bin s costs
    1 + c pn - c own(s); waiting a month costs nothing if the drive fails in it (it would have failed anyway) and
    otherwise leads to next month's choice. Returns the value of the best policy and the cost of waiting minus
    swapping in each bin (positive: swap)."""
    swap = 1 + c * pn - c * own
    V = np.minimum(swap, 0)
    for _ in range(100_000):
        nV = np.minimum(swap, (1 - ch["fail"]) * (ch["T"] @ V))
        if np.max(np.abs(nV - V)) < tol:
            V = nV
            break
        V = nV
    return V, (1 - ch["fail"]) * (ch["T"] @ V) - swap


def stop_value(ch: dict, c: float, own: np.ndarray, pn: float, swap_set: np.ndarray) -> np.ndarray:
    """The value of a first-crossing policy (swap in the bins marked) under the same bookkeeping."""
    swap = 1 + c * pn - c * own
    V = np.where(swap_set, swap, 0.0)
    for _ in range(100_000):
        nV = np.where(swap_set, swap, (1 - ch["fail"]) * (ch["T"] @ V))
        if np.max(np.abs(nV - V)) < 1e-13:
            return nV
        V = nV
    return V


def crossing(ch: dict, diff: np.ndarray) -> float:
    """The risk at which keeping starts to cost more than swapping: the sign change of diff, interpolated in
    log risk between the bins' mean risks."""
    x = np.log(np.maximum(ch["mean_risk"], 1e-6))
    ok = ch["n"] > 0
    x, d = x[ok], diff[ok]
    k = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
    if not len(k):
        return float("nan") if (d <= 0).all() else float(np.exp(x[0]))
    k = k[-1]
    return float(np.exp(x[k] + (x[k + 1] - x[k]) * (-d[k]) / (d[k + 1] - d[k])))


def memory() -> None:
    """Does a drive's past matter beyond its risk bin? Failure within the month by risk band, for drives whose risk
    was at least 10% on one of the previous six landmarks against the rest (wait_option_memory.csv)."""
    rows = []
    for design, (train, _, L) in rp.DESIGNS.items():
        _, _, weib, _ = rp.design_models(train)
        m = rp.fit_landmark(design, weib, w=L)
        m.pop("fit")
        r = chain_rows(design, m, L)
        r["past_max"] = r.groupby("serial_number").risk.transform(lambda x: x.shift(1).rolling(6, min_periods=1).max())
        r = r[r.fails | r.next_risk.notna()]
        r["band"] = pd.cut(r.risk, [0, 0.01, 0.03, 0.1, 1]).astype(str)
        r["was_high"] = r.past_max >= 0.1
        t = r.groupby(["band", "was_high"]).agg(drive_landmarks=("fails", "size"), failures=("fails", "sum"),
                                                mean_risk=("risk", "mean")).reset_index()
        t["fail_month_pct"] = 100 * t.failures / t.drive_landmarks
        rows.append(t.assign(design=design))
        print(t.round(4).to_string(), flush=True)
    pd.concat(rows).to_csv(TABLES / "wait_option_memory.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 60")
    ap.add_argument("--memory", action="store_true", help="only the check of the chain's memory")
    a_ = ap.parse_args()
    if a_.figure:
        return figure()
    if a_.memory:
        return memory()
    fd = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
    slots = ps.build_slots(fd, rp.FREEZE)
    curves = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    old = pd.read_csv(TABLES / "life_threshold_summary.csv")
    old_picks = pd.read_csv(TABLES / "life_threshold_thresholds.csv")

    out, chain_tab, thr_rows, rows = {}, [], [], []
    for design, (train, window, L) in rp.DESIGNS.items():
        pn = lt.p_new(new_curve, L)
        months = int(round(L / MONTH_D))
        beta, params, weib, _ = rp.design_models(train)
        lm_model = rp.fit_landmark(design, weib, w=L)
        lm_model.pop("fit")
        r = chain_rows(design, lm_model, L)
        ch = build_chain(r, make_bins(r.risk.to_numpy()))
        own = chain_risk_over(ch, months)
        k = len(ch["fail"])
        chain_tab.append(pd.DataFrame({"design": design, "bin": range(k), "lo": ch["edges"][:-1],
                                       "hi": ch["edges"][1:], "drive_landmarks": ch["n"],
                                       "failures_in_month": ch["failures"], "fail_month": ch["fail"],
                                       "mean_risk_L": ch["mean_risk"], "chain_risk_L": own, "new_share": ch["pi0"],
                                       "stay_in_bin": np.diag(ch["T"])}))
        info = {"link_d": L, "months": months, "drive_landmarks": int(len(r)),
                "transitions": int(r.next_risk.notna().sum()), "failures_in_month": int(r.fails.sum()),
                "left_in_month": int(r.leaves.sum()), "bins": k, "new_drives": ch["new_drives"],
                "new_drive_risk_fleet": pn, "new_drive_risk_chain": float(ch["pi0"] @ own),
                "chain_over_model_risk": float((ch["n"] * own).sum() / (ch["n"] * ch["mean_risk"]).sum())}
        print(f"{design}: {info}", flush=True)
        dp_t, wait_t = {}, {}
        w_n = ch["n"] / ch["n"].sum()
        for c in rp.COST_RATIOS:
            V, wdiff = solve_stop(ch, c, own, pn)
            t_wait = crossing(ch, wdiff)
            life_stop = 1 + c * pn - c * own <= 0
            V_life = stop_value(ch, c, own, pn, life_stop)
            V_model_life = stop_value(ch, c, own, pn, ch["mean_risk"] >= lt.life_rule(c, pn))
            swap, diff, g = solve(ch, c)
            t_dp = crossing(ch, diff)
            t_life = lt.life_rule(c, pn)
            rtf = evaluate(ch, np.zeros(k, bool), c)
            life_set = ch["mean_risk"] >= t_life
            # the life rule read on the chain's own L-day risk, the comparison the option is about
            life_own = own >= 1 / c + info["new_drive_risk_chain"]
            monotone = bool(np.all(np.diff(swap[ch["n"] > 0].astype(int)) >= 0))
            best = old_picks[(old_picks.design == design) & (old_picks.cost_ratio == c)
                             & (old_picks.alarm == "landmark") & (old_picks.pick == "best in hindsight")]
            thr_rows.append({"design": design, "cost_ratio": c, "life_rule": t_life, "wait": t_wait,
                             "wait_over_life": t_wait / t_life,
                             "wait_monotone": bool(np.all(np.diff((wdiff > 0)[ch["n"] > 0].astype(int)) >= 0)),
                             "wait_saving_per_drive_landmark": float(w_n @ (V_model_life - V)),
                             "wait_saving_vs_chain_life_rule": float(w_n @ (V_life - V)),
                             "dp": t_dp, "dp_over_life": t_dp / t_life, "best_in_hindsight": float(best.threshold.iloc[0]),
                             "dp_monotone": monotone, "chain_cost_rtf": rtf,
                             "chain_cost_dp_vs_rtf": g / rtf, "chain_cost_life_vs_rtf": evaluate(ch, life_set, c) / rtf,
                             "chain_cost_life_own_vs_rtf": evaluate(ch, life_own, c) / rtf})
            dp_t[c], wait_t[c] = t_dp, t_wait
            print(f"  {c}:1  life rule {t_life:.3f}  wait {t_wait:.3f}  dp {t_dp:.3f}  ({t_dp / t_life:.2f}x)  best in hindsight "
                  f"{float(best.threshold.iloc[0]):.3f}; chain cost vs run to failure: dp {g / rtf:.3f}, "
                  f"life {thr_rows[-1]['chain_cost_life_vs_rtf']:.3f}", flush=True)
        # the dp thresholds through the simulation
        ts_list = sorted(set(v for v in list(dp_t.values()) + list(wait_t.values()) if np.isfinite(v)))
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_wait.parquet"
        if p.exists():
            a = pd.read_parquet(p)
            if json.loads(Path(str(p) + ".json").read_text()) != ts_list:
                p.unlink()
        if not p.exists():
            sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, ts_list, L, landmark=lm_model).to_parquet(p)
            Path(str(p) + ".json").write_text(json.dumps(ts_list))
        a = pd.read_parquet(p)
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        for c in rp.COST_RATIOS:
            ts = ps.t_star_table(life, c)
            for name, t in (("option to wait", wait_t[c]), ("full renewal", dp_t[c])):
                if not np.isfinite(t):
                    continue
                q = ps.params_from_alarms(*args, a[f"lmk_first_{ts_list.index(t)}"].to_numpy(float), L)
                rows.append({"design": design, **rp.run(slots, curves, new_curve, ts, q, "monitoring",
                                                        f"monitoring: landmark Cox, {name}", c),
                             **{f"alarm_{k2}": v for k2, v in rp.describe(q, "landmark", t).items()}})
                print(f"  {c}:1 {name} simulated: {rows[-1]['cost']:.0f}", flush=True)
        out[design] = info

    res = pd.DataFrame(rows)
    keep = ["monitoring: SMART rule", "monitoring: landmark Cox, life rule", "monitoring: landmark Cox, best in hindsight",
            "run to failure"]
    base = old[old.policy.isin(keep)]
    rtf = base[base.policy == "run to failure"].set_index(["design", "cost_ratio"]).cost
    res["cost_vs_rtf"] = [c_ / rtf.loc[(d, r)] for d, r, c_ in zip(res.design, res.cost_ratio, res.cost)]
    res["unplanned_vs_rtf"] = [u / base[(base.policy == "run to failure") & (base.design == d) & (base.cost_ratio == r)]
                               .unplanned_failures.iloc[0] for d, r, u in zip(res.design, res.cost_ratio,
                                                                              res.unplanned_failures)]
    summary = pd.concat([base[["design", "policy", "cost_ratio", "cost", "cost_sd", "cost_vs_rtf"]],
                         res[["design", "policy", "cost_ratio", "cost", "cost_sd", "cost_vs_rtf"]]])
    TABLES.mkdir(exist_ok=True)
    pd.concat(chain_tab).to_csv(TABLES / "wait_option_chain.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(TABLES / "wait_option_thresholds.csv", index=False)
    res.to_csv(TABLES / "wait_option_alarms.csv", index=False)
    summary.to_csv(TABLES / "wait_option_summary.csv", index=False)
    out |= {"edges": EDGES.tolist(), "min_rows": MIN_ROWS, "new_age_d": NEW_AGE_D, "cost_ratios": list(rp.COST_RATIOS),
            "seeds": rp.SEEDS, "horizon_y": rp.HORIZON_Y}
    Path("reports/wait_option.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(pd.DataFrame(thr_rows).round(3).to_string(index=False))
    print(summary.pivot_table(index=["design", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())
    figure()


def figure() -> None:
    """60: the option to wait, and the full-renewal threshold, against the life rule."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    ch = pd.read_csv(TABLES / "wait_option_chain.csv")
    th = pd.read_csv(TABLES / "wait_option_thresholds.csv")
    sm = pd.read_csv(TABLES / "wait_option_summary.csv")
    main_d, alt_d = list(rp.DESIGNS)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))
    cr = list(rp.COST_RATIOS)

    # a: how sticky the risk is, and how often a drive fails in the month, by risk bin
    ax = axes[0, 0]
    for d, ls, mk in ((main_d, "-", "o"), (alt_d, "--", "s")):
        g = ch[(ch.design == d) & (ch.drive_landmarks > 0)]
        ax.plot(g.mean_risk_L, 100 * g.stay_in_bin, ls, marker=mk, ms=4, color=SERIES[0],
                label=f"in the same bin a month later, {d.split(',')[0]}")
        ax.plot(g.mean_risk_L, 100 * g.fail_month, ls, marker=mk, ms=4, color=SERIES[7],
                label=f"failed within the month, {d.split(',')[0]}")
    ax.set_xscale("log")
    plain_log_ticks(ax, [0.003, 0.01, 0.03, 0.1, 0.3, 1])
    ax.set_xlabel("Landmark Cox risk of failing within the link (bin mean)")
    ax.set_ylabel("% of drive-landmarks in the bin")
    ax.set_title("High risk doesn't last: above 7%, about half the drives move each month", fontsize=10)
    ax.legend(fontsize=7.5, loc="center left")

    # b: thresholds
    ax = axes[0, 1]
    for d, ls, filled in ((main_d, "-", True), (alt_d, "--", False)):
        g = th[th.design == d].sort_values("cost_ratio")
        tag = d.split(",")[0]
        for col, name, color, mk in (("life_rule", "life rule", TEXT_2, None), ("wait", "option to wait", SERIES[2], "D"),
                                     ("dp", "full renewal", SERIES[4], "v"),
                                     ("best_in_hindsight", "best in hindsight", SERIES[1], "o")):
            ax.plot(g.cost_ratio, g[col], ls, color=color, marker=mk, ms=6, mfc=color if filled else "none",
                    lw=1.6 if mk else 1.4, label=f"{name}, {tag}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, cr)
    ax.set_yticks([0.003, 0.01, 0.03, 0.1, 0.3, 1], ["0.003", "0.01", "0.03", "0.1", "0.3", "1"])
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("Threshold on the risk of failing within the link")
    ax.set_title("Waiting raises the threshold; counting every later failure lowers it", fontsize=10)
    ax.legend(fontsize=6.8, loc="lower left", ncol=2)

    # c, d: simulated cost
    lines = [("monitoring: SMART rule", "SMART rule", SERIES[1], "-", "s"),
             ("monitoring: landmark Cox, life rule", "life rule", TEXT_2, "-", None),
             ("monitoring: landmark Cox, option to wait", "option to wait", SERIES[2], "-", "D"),
             ("monitoring: landmark Cox, full renewal", "full renewal", SERIES[4], "-", "v"),
             ("monitoring: landmark Cox, best in hindsight", "best threshold in hindsight", NEUTRAL, ":", None)]
    for ax, d in ((axes[1, 0], main_d), (axes[1, 1], alt_d)):
        for pol, label, color, ls, mk in lines:
            g = sm[(sm.design == d) & (sm.policy == pol)].sort_values("cost_ratio")
            ax.plot(g.cost_ratio, 100 * g.cost_vs_rtf, ls, color=color, marker=mk, ms=5, lw=2, label=label)
        ax.axhline(100, color=TEXT_2, lw=1, ls=":")
        ax.set_xscale("log")
        plain_log_ticks(ax, cr)
        ax.set_ylim(40, 150)
        ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
        ax.set_ylabel("Cost over 5 years, % of run to failure")
        ax.set_title(f"In the policy simulation: {d}", fontsize=10)
        off = sm[(sm.design == d) & (sm.policy == "monitoring: SMART rule") & (sm.cost_vs_rtf > 1.5)]
        if len(off):
            ax.text(0.03, 0.04, "SMART rule off the scale: " + ", ".join(
                f"{100 * v:.0f}% at {c}:1" for c, v in zip(off.cost_ratio, off.cost_vs_rtf)),
                transform=ax.transAxes, va="bottom", fontsize=7.5, color=TEXT_2)
    axes[1, 0].legend(fontsize=7.5, loc="upper right")
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "60_wait_option")


if __name__ == "__main__":
    main()

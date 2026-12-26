"""The bootstrap with the thresholds refitted: how much does choosing the threshold add to the noise?

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/bootstrap_refit.py
    PYTHONPATH=src python scripts/bootstrap_refit.py --summarize      # redo the tables from the saved replicates
    PYTHONPATH=src python scripts/bootstrap_refit.py --figure         # redraw figure 65
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/bootstrap_refit.py --figure

policy_bootstrap.py held each trigger's threshold fixed and resampled only the test drives. Here every step that
sets a threshold is refitted on each replicate: the recalibration of the survival model's risk, the month-to-month
chains behind the option to wait, and the best threshold in hindsight. Each replicate draws drive models with
replacement once and applies the draw to the training landmarks and the test drives alike.

The two risk models themselves (the survival model and the landmark Cox model) stay as fitted: refitting them would
change every drive's daily risk and need a new daily pass per replicate, about 20 hours in all. With them fixed,
each drive's first day above any threshold is read from one dense pass (DENSE thresholds per risk), and a
replicate's thresholds are snapped to the nearest one (at most 3% apart). The bins of each chain are fixed too.

Each replicate scores, with the same seed for every trigger, both the refitted thresholds and the study's own
(snapped the same way): in the policy simulation, and on the drives' own histories (policy_paths.py). So the
difference between the two intervals is what choosing the threshold adds.

Writes reports/tables/bootstrap_refit_*.csv and reports/bootstrap_refit.json; caches alarm days and replicates in
data/survival/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit, logit  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import life_threshold_study as lt  # noqa: E402
import policy_paths as pp  # noqa: E402
import recalibrated_trigger_study as rt  # noqa: E402
import risk_policy_study as rp  # noqa: E402
import wait_option_study as wo  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import landmark as lmk  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
DENSE = [float(x) for x in np.geomspace(1e-3, 0.95, 120)]
B = 200
PROCS = 20
RAW = rp.CACHE / "bootstrap_refit_replicates.parquet"
POLICIES = ["SMART rule", "landmark: life rule", "landmark: option to wait", "landmark: best in hindsight",
            "recal: life rule", "recal: option to wait", "recal: best in hindsight"]
PAIRS = [("landmark: option to wait", "landmark: life rule"), ("landmark: life rule", "landmark: best in hindsight"),
         ("recal: life rule", "landmark: life rule"), ("recal: option to wait", "recal: life rule"),
         ("recal: option to wait", "landmark: life rule"), ("landmark: life rule", "SMART rule"),
         ("recal: life rule", "SMART rule")]
G: dict = {}


def snap(t: float) -> int:
    return int(np.argmin(np.abs(np.log(DENSE) - np.log(t)))) if np.isfinite(t) else -1


def prepare(design: str) -> dict:
    """Everything a replicate needs for one design, computed once."""
    train, window, L = rp.DESIGNS[design]
    beta, params, weib, _ = rp.design_models(train)
    m = rp.fit_landmark(design, weib, w=L)
    m.pop("fit")
    (first, last), train_end = rp.LANDMARK_FIT[design]
    lm = rt.landmark_rows(first, last, train_end)
    lm = lm[lm.model.isin(weib) & lm.model.isin(params)].reset_index(drop=True)
    X = lmk.features(lm, weib, L)[lmk.FEATURES].to_numpy()
    r = 1 - np.exp(-m["H0"] * np.exp(X @ np.asarray(m["gamma"])))
    p = rt.survival_risk(lm, params, beta, L)
    fail_off, exit_off = lmk.offsets(lm)
    d = pd.DataFrame({"serial_number": lm.serial_number, "landmark": lm.landmark, "model": lm.model, "age": lm.age,
                      "r": r, "p": p, "fail_off": fail_off, "exit_off": exit_off})
    d = d[np.isfinite(d.r) & np.isfinite(d.p)].sort_values(["serial_number", "landmark"]).reset_index(drop=True)
    g = d.groupby("serial_number")
    ok = (g.landmark.shift(-1) - d.landmark).dt.days.between(27, 32)
    d["next_r"] = g.r.shift(-1).where(ok)
    d["next_p"] = g.p.shift(-1).where(ok)
    d["fails"] = d.fail_off <= (d.landmark + pd.DateOffset(months=1) - d.landmark).dt.days
    d = d[d.landmark < d.landmark.max()].reset_index(drop=True)
    tr = rt.known(rt.landmark_rows(first, last, train_end), params, train_end, L)
    _, y_tr = sv.outcome(tr, L)
    p_tr = rt.survival_risk(tr, params, beta, L)
    a0, b0 = rt.fit_recal(y_tr, p_tr)
    p_ = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_dense.parquet"
    if not p_.exists():
        sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, DENSE, L, landmark=m).to_parquet(p_)
    al = pd.read_parquet(p_)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    nc = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    pn = lt.p_new(nc, L)
    edges = {"landmark": wo.make_bins(d.r.to_numpy()), "recal": wo.make_bins(rt.recal(d.p.to_numpy(), a0, b0))}
    models = sorted(set(d.model) | set(al.model) | set(tr.model))
    th = pd.read_csv(TABLES / "wait_memory_thresholds.csv")
    th = th[(th.design == design) & (th.link_d == L)]
    fixed = {}
    for _, row in th.iterrows():
        fixed[(row.risk, int(row.cost_ratio))] = {"life": snap(row.life_rule_raw), "wait": snap(row.wait_raw),
                                                  "best": snap(row.best_in_hindsight_raw)}
    print(f"{design}: {len(d):,} chain rows, {len(tr):,} recalibration rows, {len(al):,} test drives, "
          f"{len(models)} drive models; recalibration {a0:.3f} + {b0:.3f} logit p", flush=True)
    return {"design": design, "L": L, "rows": d, "tr_model": tr.model.to_numpy(), "tr_y": y_tr, "tr_p": p_tr,
            "alarms": al, "pn": pn, "edges": edges, "models": models, "fixed": fixed,
            "months": int(round(L / wo.MONTH_D)), "new_curve": nc}


def weighted_chain(r, nxt, fails, age, w, edges) -> dict:
    k = len(edges) - 1
    bin_of = lambda x: np.clip(np.searchsorted(edges, x, side="right") - 1, 0, k - 1)
    b = bin_of(r)
    has = ~np.isnan(nxt)
    seen = fails | has
    stay = ~fails & has
    f = np.bincount(b[fails], w[fails], k)
    n = np.bincount(b[seen], w[seen], k)
    T = np.zeros((k, k))
    np.add.at(T, (b[stay], bin_of(nxt[stay])), w[stay])
    T = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    new = age < wo.NEW_AGE_D
    pi0 = np.bincount(b[new], w[new], k)
    return {"fail": f / np.maximum(n, 1e-12), "T": T, "pi0": pi0 / pi0.sum(), "n": n,
            "mean_risk": np.bincount(b, w * r, k) / np.maximum(np.bincount(b, w, k), 1e-12)}


def fit_recal_w(y, p, w) -> tuple[float, float]:
    import statsmodels.api as sm
    x = logit(np.clip(p, 1e-9, 1 - 1e-9))
    keep = w > 0
    f = sm.GLM(y[keep].astype(float), sm.add_constant(x[keep]), family=sm.families.Binomial(),
               freq_weights=w[keep]).fit()
    return float(f.params[0]), float(f.params[1])


def replicate(task: tuple) -> list[dict]:
    design, b = task
    P = G[design]
    rng = np.random.default_rng(20_000 + b)
    names = P["models"]
    mult = pd.Series(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), index=names)
    d = P["rows"]
    w = mult.reindex(d.model).fillna(0).to_numpy(float)
    a, bb = fit_recal_w(P["tr_y"], P["tr_p"], mult.reindex(P["tr_model"]).fillna(0).to_numpy(float))
    fails, age = d.fails.to_numpy(), d.age.to_numpy()
    risk = {"landmark": (d.r.to_numpy(), d.next_r.to_numpy()),
            "recal": (rt.recal(d.p.to_numpy(), a, bb), np.where(d.next_p.isna(), np.nan,
                                                                  rt.recal(d.next_p.fillna(0.5).to_numpy(), a, bb)))}
    refit = {}
    for name, (r, nxt) in risk.items():
        ch = weighted_chain(r, nxt, fails, age, w, P["edges"][name])
        own = wo.chain_risk_over(ch, P["months"])
        for c in rp.COST_RATIOS:
            t_life = lt.life_rule(c, P["pn"])
            _, wd = wo.solve_stop(ch, c, own, P["pn"])
            t_wait = wo.crossing(ch, wd)
            if name == "recal":
                to_raw = lambda q: rt.raw_threshold(q, a, bb) if np.isfinite(q) else np.nan
                t_life, t_wait = to_raw(t_life), to_raw(t_wait)
            refit[(name, c)] = {"life": snap(t_life), "wait": snap(t_wait)}
    # the test drives of the drawn models
    al = P["alarms"]
    groups = al.groupby("model").indices
    idx = np.concatenate([np.tile(groups[m], k) for m, k in mult.items() if k and m in groups])
    s = al.iloc[idx].reset_index(drop=True)
    args = (s.event.to_numpy(bool), s.fd.to_numpy(), s.ld.to_numpy(), s.drive_days.to_numpy())
    n = len(G["slots"])
    sim = lambda mon, pol: ps.summarize(ps.simulate(G["slots"], G["curves"], P["new_curve"], {}, mon, pol,
                                                    rp.HORIZON_Y, seed=b), n, pol, rp.HORIZON_Y)
    ev_rtf = sim(ps.params_from_alarms(*args, s.rule_first.to_numpy(float), P["L"]), "run to failure")
    ev_smart = sim(ps.params_from_alarms(*args, s.rule_first.to_numpy(float), P["L"]), "monitoring")
    grid = {name: [sim(ps.params_from_alarms(*args, s[f"{col}_{k}"].to_numpy(float), P["L"]), "monitoring")
                   for k in range(len(DENSE))] for name, col in (("landmark", "lmk_first"), ("recal", "risk_first"))}
    parts = pp.parts(s, P["new_curve"])
    out = []
    for c in rp.COST_RATIOS:
        rtf = ps.cost(ev_rtf, c).sum()
        cost = lambda ev: ps.cost(ev, c).sum() / rtf
        path_rtf = (c * parts["ev"] * (1 + parts["h_after_fail"])).sum()
        path = lambda col: pp.drive_cost(parts, s[col].to_numpy(float), c).sum() / path_rtf
        sims = {name: np.array([cost(e) for e in grid[name]]) for name in grid}
        row = {"design": design, "b": b, "cost_ratio": c, "recal_a": a, "recal_b": bb}
        for kind in ("fixed", "refit"):
            row[f"{kind}|SMART rule|sim"] = cost(ev_smart)
            row[f"{kind}|SMART rule|path"] = path("rule_first")
            for name, col in (("landmark", "lmk_first"), ("recal", "risk_first")):
                ks = dict(P["fixed"][(name, c)]) if kind == "fixed" else dict(refit[(name, c)])
                if kind == "refit":
                    ks["best"] = int(np.argmin(sims[name]))
                for pol, k in (("life rule", ks["life"]), ("option to wait", ks["wait"]),
                               ("best in hindsight", ks["best"])):
                    if k < 0:
                        continue
                    row[f"{kind}|{name}: {pol}|sim"] = float(sims[name][k])
                    row[f"{kind}|{name}: {pol}|path"] = path(f"{col}_{k}")
                    row[f"{kind}|{name}: {pol}|threshold"] = DENSE[k]
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 65")
    ap.add_argument("--summarize", action="store_true", help="only summarize the saved replicates")
    ap.add_argument("-B", type=int, default=B)
    a_ = ap.parse_args()
    if a_.figure:
        return figure()
    if not a_.summarize:
        fd = fc.load_drives(rp.DRIVES)
        life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
        G["slots"] = ps.build_slots(fd, rp.FREEZE)
        G["curves"] = ps.curves_from_life_models(life)
        designs = [d for d in rp.DESIGNS][:2]
        for d in designs:
            G[d] = prepare(d)
        tasks = [(d, b) for d in designs for b in range(a_.B)]
        rows = []
        with Pool(PROCS) as pool:
            for k, r in enumerate(pool.imap_unordered(replicate, tasks, chunksize=1)):
                rows += r
                if (k + 1) % 20 == 0:
                    print(f"{k + 1} of {len(tasks)} replicates", flush=True)
        pd.DataFrame(rows).to_parquet(RAW)
        Path("reports/bootstrap_refit.json").write_text(json.dumps(
            {"replicates": a_.B, "dense_thresholds": DENSE, "designs": designs, "pairs": [list(p) for p in PAIRS]},
            indent=1) + "\n")
    summarize()


def summarize() -> None:
    raw = pd.read_parquet(RAW)
    rows = []
    for (design, c), g in raw.groupby(["design", "cost_ratio"]):
        for kind in ("fixed", "refit"):
            for metric in ("sim", "path"):
                for pol, ref in PAIRS:
                    a, b = f"{kind}|{pol}|{metric}", f"{kind}|{ref}|{metric}"
                    if a not in g or b not in g:
                        continue
                    x = 100 * (g[a] - g[b]).dropna()
                    if not len(x):
                        continue
                    rows.append({"design": design, "cost_ratio": c, "thresholds": kind, "metric": metric,
                                 "policy": pol, "against": ref, "mean_pts": x.mean(), "lo_pts": x.quantile(0.025),
                                 "hi_pts": x.quantile(0.975), "sd_pts": x.std(), "replicates": len(x)})
                for pol in POLICIES:
                    col = f"{kind}|{pol}|threshold"
                    if col in g:
                        t = g[col].dropna()
                        rows.append({"design": design, "cost_ratio": c, "thresholds": kind, "metric": "threshold",
                                     "policy": pol, "against": "", "mean_pts": t.median(), "lo_pts": t.quantile(0.025),
                                     "hi_pts": t.quantile(0.975), "sd_pts": np.nan, "replicates": len(t)})
    out = pd.DataFrame(rows)
    out["clear"] = (out.metric != "threshold") & ((out.hi_pts < 0) | (out.lo_pts > 0))
    out.to_csv(TABLES / "bootstrap_refit_pairs.csv", index=False)
    show = out[out.metric != "threshold"].copy()
    show["ci"] = show.apply(lambda r: f"{r.mean_pts:+.1f} [{r.lo_pts:+.1f},{r.hi_pts:+.1f}]" + ("*" if r.clear else ""),
                            axis=1)
    print(show.pivot_table(index=["design", "metric", "policy", "against", "thresholds"], columns="cost_ratio",
                           values="ci", aggfunc="first").to_string())
    figure()


def figure() -> None:
    """65: the key differences with the thresholds held fixed and refitted in every replicate, both designs, scored
    in the simulation and on the drives' histories."""
    import matplotlib.pyplot as plt
    from bbrel.plots import SERIES, TEXT_2, save, setup
    setup()
    t = pd.read_csv(TABLES / "bootstrap_refit_pairs.csv")
    show = [(("landmark: option to wait", "landmark: life rule"), "landmark Cox: option to wait − life rule", SERIES[2]),
            (("recal: option to wait", "recal: life rule"), "recalibrated: option to wait − life rule", SERIES[0]),
            (("recal: life rule", "landmark: life rule"), "life rule: recalibrated − landmark Cox", SERIES[1])]
    ratios = sorted(t.cost_ratio.unique())
    designs = list(rp.DESIGNS)[:2]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), sharey="row")
    for i, metric in enumerate(("sim", "path")):
        for j, design in enumerate(designs):
            ax = axes[i, j]
            for k, ((pol, ref), label, color) in enumerate(show):
                for kind, dx, mfc, lw in (("fixed", -0.09, "none", 1.2), ("refit", 0.09, color, 2.2)):
                    g = t[(t.design == design) & (t.metric == metric) & (t.thresholds == kind) & (t.policy == pol)
                          & (t.against == ref)].set_index("cost_ratio").reindex(ratios)
                    x = np.arange(len(ratios)) + (k - 1) * 0.26 + dx
                    ax.errorbar(x, g.mean_pts, yerr=[g.mean_pts - g.lo_pts, g.hi_pts - g.mean_pts], fmt="o",
                                color=color, mfc=mfc, ms=5, lw=lw, capsize=0,
                                label=f"{label}, {'thresholds refitted' if kind == 'refit' else 'thresholds fixed'}")
            ax.axhline(0, color=TEXT_2, lw=1)
            ax.set_xticks(np.arange(len(ratios)), [f"{c:g}:1" for c in ratios])
            ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
            if j == 0:
                ax.set_ylabel("Difference, points of run-to-failure cost\n" +
                              ("(5-year simulation)" if metric == "sim" else "(the test window's drives)"))
            where = "in the simulation" if metric == "sim" else "on the drives' histories"
            ax.set_title(f"{design}, {where}", fontsize=10)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, loc="lower center", ncol=3, frameon=False)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.suptitle(f"Refitting the thresholds in each of {int(t.replicates.max())} drive-model replicates: "
                 "95% intervals, open fixed, filled refitted", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "65_bootstrap_refit")


if __name__ == "__main__":
    main()

"""A neural survival model against the remaining-life model.

    conda activate bbrel-dl     # torch (CPU)
    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/neural_survival_study.py
    PYTHONPATH=src python scripts/neural_survival_study.py --trigger-only    # reuse the saved networks
    PYTHONPATH=src python scripts/neural_survival_study.py --figure         # redraw figure 55 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/neural_survival_study.py --figure

Models (bbrel.neural_survival has the method), each fitted on the same sampled training landmarks as the
remaining-life model (remaining_life_study.fit_model: every failure, a quarter of the rest weighted back up):

    remaining-life model        the shared age curve times exp(alpha_k + beta_k . x) per time band (figure 52)
    neural, on the age curve    the same baseline times exp(f_k(x, log age)), f a 32-unit one-hidden-layer
                                network, an ensemble of three
    neural, deeper              the same with two hidden layers of 64 units (scored only: not writable as SQL)
    neural, no age curve        no baseline: the rate per band from a 64-unit network of x, log age and the drive
                                model (one-hot), constant within a band (scored only)

Part 1 scores them on remaining_life_study's held-out landmarks with its tests: observed over expected at 1 to 3
years, AUC at 90 days and a year, calibration by decile of 1-year risk, the share failing before their own 10th,
50th and 90th percentile of remaining life, by group (drive-bootstrap intervals), and the test Poisson
log-likelihood against the remaining-life model's (a proper score: positive is better).

Part 2 puts "neural, on the age curve" into the policy simulation as remaining_life_trigger_study.py did for the
remaining-life model: daily risk over the link, the life rule and the best threshold in hindsight; run-to-failure
and SMART-rule costs must match life_threshold_summary.

Writes reports/tables/neural_survival_*.csv, neural_trigger_*.csv and reports/neural_survival.json; saves the
networks and caches alarm days in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import life_threshold_study as lt  # noqa: E402
import remaining_life_study as rls  # noqa: E402
import risk_policy_study as rp  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import landmark as lmk  # noqa: E402
from bbrel import neural_survival as ns  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import remaining_life as rl  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
RL = "remaining-life model"
NEURAL = "neural, on the age curve"
VARIANTS = {NEURAL: {"hidden": (32,), "curve": True},
            "neural, deeper": {"hidden": (64, 64), "curve": True},
            "neural, no age curve": {"hidden": (64,), "curve": False}}
MODELS = [RL, *VARIANTS]
SEEDS = (0, 1, 2)
TRIGGER_DESIGN = {"3-year test, 365-day link": "3-year test", "1-year test, 90-day link": "1-year test"}


def nets_path(design: str) -> Path:
    return rp.CACHE / f"neural_survival_{design.replace(' ', '_')}.pkl"


def fit_design(design: str, log: list) -> tuple[dict, rl.AgeCurve, dict]:
    """The remaining-life model and the neural variants of a design, on the same sampled training rows."""
    cfg = rls.DESIGNS[design]
    end = cfg["train_end"]
    curve, _ = rls.age_curve(rls.AGE_START, end)
    tr = rls.landmark_rows(*cfg["train_lm"], end)
    tr = tr[tr.landmark < pd.Timestamp(end)].reset_index(drop=True)
    t, e = rls.follow_up(tr)
    model_rl, _, kept = rls.fit_model(curve, tr, t, e)
    idx, w = lmk.sample(e, rls.SAMPLE_FRAC, seed=0)          # the rows fit_model used
    sub = tr.iloc[idx].reset_index(drop=True)
    ts, es = t[idx], e[idx]
    X, age, dm = sub[sv.COVARIATES].to_numpy(float), sub.age.to_numpy(float), sub.model.to_numpy()
    ev = rl.band_events(ts, es)
    off_curve = rl.band_offsets(curve, dm, age, ts)
    models = {RL: model_rl}
    for name, v in VARIANTS.items():
        t0 = time.time()
        print(f"  fitting {name} {v['hidden']} on {len(sub):,} rows", flush=True)
        off = off_curve if v["curve"] else ns.band_exposure(ts)
        net, logs = ns.fit(off, ev, X, age, sub.serial_number.to_numpy(), w, curve=curve if v["curve"] else None,
                           model=None if v["curve"] else dm, hidden=v["hidden"], seeds=SEEDS)
        models[name] = net
        log += [{"design": design, "model": name, "hidden": str(v["hidden"]), "fit_s": time.time() - t0, **g}
                for g in logs]
    info = {"train_end": end, "train_landmarks": int(len(tr)), "train_failures": int(e.sum()), "rows_fitted": kept}
    return models, curve, info


def scores(design: str, models: dict) -> tuple[list, list, list, list, dict]:
    cfg = rls.DESIGNS[design]
    te = rls.landmark_rows(*cfg["test_lm"], rls.FOLLOW_END)
    # the remaining-life study's test rows: drive models the survival model also covers
    beta, params, weib, _ = rp.design_models(cfg["survival_train"])
    te = te[te.model.isin(params) & te.model.isin(weib)].reset_index(drop=True)
    T, E = rls.follow_up(te)
    g = rls.groups(te)
    s, a, X = te.model.to_numpy(), te.age.to_numpy(float), te[sv.COVARIATES].to_numpy(float)
    rates = {k: (m.rate_mult(s, a, X) if isinstance(m, ns.NeuralHazard) else
                 np.exp(m.coef[:, 0] + X @ m.coef[:, 1:].T)) for k, m in models.items()}

    def offsets(m, t):
        t = np.broadcast_to(np.asarray(t, float), (len(a),))
        return m.offsets(s, a, t) if isinstance(m, ns.NeuralHazard) else rl.band_offsets(m.curve, s, a, t)

    H = {k: (lambda m, R: (lambda t: (R * offsets(m, t)).sum(1)))(m, rates[k]) for k, m in models.items()}
    # the cached rates give the models' own cumulative hazards
    for k, m in models.items():
        assert np.allclose(H[k](np.full(len(a), 400.0))[:2000], m.cumhaz(s[:2000], a[:2000], X[:2000], 400.0))
    bw = rls.boot_weights(te.serial_number, rls.BOOT)
    from sklearn.metrics import roc_auc_score
    ev = rl.band_events(T, E)
    ll = {}
    cal, deciles, grp, pit = [], [], [], []
    for name, m in models.items():
        h = H[name]
        r = {"design": design, "model": name}
        for hy in cfg["horizons_y"]:
            hd = hy * 365.0
            Hh = h(np.minimum(T, hd))
            obs = (E & (T <= hd)).sum()
            r[f"obs_exp_{hy}y"] = float(obs / Hh.sum())
            r[f"obs_exp_{hy}y_prob"] = float(obs / (-np.expm1(-Hh)).sum())
        for lab, hd in (("1y", 365), ("90d", 90)):
            known = (E & (T <= hd)) | (T > hd)
            yk = E[known] & (T[known] <= hd)
            r[f"auc_{lab}"] = float(roc_auc_score(yk, h(np.full(len(te), float(hd)))[known]))
        # Poisson log-likelihood of the band events over each drive's follow-up (constants dropped)
        off = offsets(m, T)
        mu = rates[name] * off
        with np.errstate(divide="ignore"):
            ll[name] = np.where(off > 0, ev * np.log(np.where(mu > 0, mu, 1.0)) - mu, 0.0).sum(1)
        r["rows_zero_hazard"] = int((h(T) <= 0).sum())
        cal.append(r)
        H1 = h(np.full(len(te), 365.0))
        dec = pd.qcut(pd.Series(H1).rank(method="first"), 10, labels=False).to_numpy()
        e1, o1 = h(np.minimum(T, 365.0)), (E & (T <= 365)).astype(float)
        deciles.append(pd.DataFrame({"design": design, "model": name, "decile": np.arange(1, 11),
                                     "expected": np.bincount(dec, weights=e1, minlength=10),
                                     "observed": np.bincount(dec, weights=o1, minlength=10)}))
        u = -np.expm1(-h(T))
        qs = {q: rl.quantile(h, len(te), q) for q in rls.QUANTILES}
        for gname, mk in [("all drives", np.ones(len(te), bool))] + [(k, g == k) for k in rls.GROUPS]:
            F = rl.km_pit(u[mk], E[mk], rls.PIT_GRID, min_at_risk=rls.MIN_AT_RISK)
            pit.append(pd.DataFrame({"design": design, "model": name, "group": gname, "q": rls.PIT_GRID, "share": F}))
            qa = np.array(rls.QUANTILES)
            pt = rl.km_pit(u[mk], E[mk], qa, min_at_risk=rls.MIN_AT_RISK)
            bs = np.array([rl.km_pit(u[mk], E[mk], qa, bw[b][mk], min_at_risk=rls.MIN_AT_RISK)
                           for b in range(rls.BOOT)])
            rec = {"design": design, "model": name, "group": gname, "rows": int(mk.sum()), "failures": int(E[mk].sum())}
            with np.errstate(all="ignore"):
                lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
            for i, q in enumerate(rls.QUANTILES):
                rec[f"t{int(q * 100)}_median_y"] = float(np.median(qs[q][mk] / rl.YEAR))
                rec[f"fail_before_t{int(q * 100)}"] = float(pt[i])
                rec[f"fail_before_t{int(q * 100)}_lo"], rec[f"fail_before_t{int(q * 100)}_hi"] = float(lo[i]), float(hi[i])
            grp.append(rec)
        print(f"  {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items() if k.startswith(("obs", "auc"))), flush=True)
    base = ll[RL]
    for r in cal:
        d = ll[r["model"]] - base
        r["loglik_gain_per_1000"] = float(1000 * d.mean())
        bs = np.array([(bw[b] * d).sum() / bw[b].sum() for b in range(rls.BOOT)]) * 1000
        r["loglik_gain_lo"], r["loglik_gain_hi"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    info = {"test_drive_landmarks": int(len(te)), "test_drives": int(te.serial_number.nunique()),
            "test_failures": int(E.sum())}
    return cal, deciles, grp, pit, info


def score_main() -> None:
    warnings.filterwarnings("ignore", message="All-NaN slice")
    cal, deciles, grp, pit, fits, out = [], [], [], [], [], {}
    for design in rls.DESIGNS:
        print(f"== {design}", flush=True)
        models, curve, info = fit_design(design, fits)
        nets_path(design).write_bytes(pickle.dumps(models))
        c, d, g, p, tinfo = scores(design, models)
        cal += c
        deciles += d
        grp += g
        pit += p
        out[design] = info | tinfo
    TABLES.mkdir(exist_ok=True)
    pd.DataFrame(cal).to_csv(TABLES / "neural_survival_calibration.csv", index=False)
    dd = pd.concat(deciles)
    dd["obs_exp"] = dd.observed / dd.expected
    dd.to_csv(TABLES / "neural_survival_deciles.csv", index=False)
    pd.DataFrame(grp).to_csv(TABLES / "neural_survival_groups.csv", index=False)
    pd.concat(pit).to_csv(TABLES / "neural_survival_pit.csv", index=False)
    pd.DataFrame(fits).to_csv(TABLES / "neural_survival_fits.csv", index=False)
    out |= {"variants": {k: {"hidden": list(v["hidden"]), "age_curve": v["curve"]} for k, v in VARIANTS.items()},
            "seeds": list(SEEDS), "sample_frac": rls.SAMPLE_FRAC, "boot": rls.BOOT}
    Path("reports/neural_survival.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(pd.DataFrame(cal).round(3).to_string(index=False))
    print(dd.pivot_table(index=["design", "model"], columns="decile", values="obs_exp").round(2).to_string())
    print(pd.DataFrame(grp).round(3).to_string(index=False))


def trigger() -> None:
    """Part 2: the neural model on the age curve as the replacement trigger."""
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
        net = pickle.loads(nets_path(TRIGGER_DESIGN[design]).read_bytes())[NEURAL]
        beta, params, weib, fitted = rp.design_models(train)
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_neural.parquet"
        if not p.exists():
            t0 = time.time()
            sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, thresholds, L, remaining=net).to_parquet(p)
            print(f"  alarms in {time.time() - t0:.0f}s", flush=True)
        a = pd.read_parquet(p)
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        rule = ps.params_from_alarms(*args, a.rule_first.to_numpy(float), L)
        mon = [ps.params_from_alarms(*args, a[f"rl_first_{k}"].to_numpy(float), L) for k in range(len(thresholds))]
        alarm_rows += [{"design": design, **rp.describe(rule, "SMART rule")}]
        alarm_rows += [{"design": design, **rp.describe(q, NEURAL, t)} for q, t in zip(mon, thresholds)]
        print(f"{design}: {len(a):,} drives, {rule.failures:,} failures", flush=True)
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
            sim(mon[k_rule], "monitoring", f"monitoring: {NEURAL}, life rule")
            sim(mon[k_best], "monitoring", f"monitoring: {NEURAL}, best in hindsight")
            sim(mon[k_rule], "age + monitoring", f"age + monitoring: {NEURAL}, life rule")
            for kind, k in (("life rule", k_rule), ("best in hindsight", k_best)):
                picks.append({"design": design, "cost_ratio": cr, "pick": kind,
                              **rp.describe(mon[k], NEURAL, thresholds[k])})
            print(f"  {cr}:1 done", flush=True)
        out[design] = {"alarm_window": list(window), "link_d": L, "new_drive_risk": pn,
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
    pd.DataFrame(alarm_rows).to_csv(TABLES / "neural_trigger_alarms.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "neural_trigger_thresholds.csv", index=False)
    res.to_csv(TABLES / "neural_trigger_summary.csv", index=False)
    j = Path("reports/neural_survival.json")
    d = json.loads(j.read_text()) if j.exists() else {}
    d["trigger"] = out | {"grid": lt.GRID, "seeds": rp.SEEDS, "slots": int(len(slots))}
    j.write_text(json.dumps(d, indent=1, default=float) + "\n")
    rlt = pd.read_csv(TABLES / "rl_trigger_summary.csv")
    both = pd.concat([rlt[~rlt.policy.isin(["run to failure"])], res[~res.policy.isin(["run to failure",
                                                                                         "monitoring: SMART rule"])]])
    print(both.pivot_table(index=["design", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 55")
    ap.add_argument("--trigger-only", action="store_true", help="only part 2, with the saved networks")
    ap.add_argument("--score-only", action="store_true", help="only part 1")
    a = ap.parse_args()
    if a.figure:
        return figure()
    if not a.trigger_only:
        score_main()
    if not a.score_only:
        trigger()


def figure() -> None:
    """55: the neural survival model against the remaining-life model."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from bbrel.plots import SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    cal = pd.read_csv(TABLES / "neural_survival_calibration.csv")
    dec = pd.read_csv(TABLES / "neural_survival_deciles.csv")
    grp = pd.read_csv(TABLES / "neural_survival_groups.csv")
    res = pd.read_csv(TABLES / "neural_trigger_summary.csv")
    rlt = pd.read_csv(TABLES / "rl_trigger_summary.csv")
    COL = {RL: SERIES[6], NEURAL: SERIES[4], "neural, deeper": SERIES[2], "neural, no age curve": SERIES[1]}
    main_d = "3-year test"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a: calibration by decile of 1-year risk
    ax = axes[0, 0]
    for name, ls, mk in ((RL, "-", "o"), (NEURAL, "-", "D"), ("neural, no age curve", "--", "^")):
        g = dec[(dec.design == main_d) & (dec.model == name)].sort_values("decile")
        ax.plot(g.decile, g.obs_exp, ls, marker=mk, ms=5, lw=2.6 if name == RL else 2, color=COL[name], label=name)
    ax.axhline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.3, 0.5, 0.7, 1, 1.4, 2, 3, 4], ["0.3", "0.5", "0.7", "1", "1.4", "2", "3", "4"])
    ax.set_ylim(0.28, 4.8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile of predicted 1-year risk (1 = safest)")
    ax.set_ylabel("Observed ÷ expected failures within a year")
    ax.set_title(f"Level by risk decile, {main_d}", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    # b: the share failing before their own 10th percentile, by group
    ax = axes[0, 1]
    groups = rls.GROUPS
    y = np.arange(len(groups))[::-1]
    for j, name in enumerate((RL, NEURAL)):
        g = grp[(grp.design == main_d) & (grp.model == name)].set_index("group").loc[groups]
        v, lo, hi = 100 * g.fail_before_t10, 100 * g.fail_before_t10_lo, 100 * g.fail_before_t10_hi
        yy = y + (0.15 if j == 0 else -0.15)
        ax.errorbar(v, yy, xerr=[v - lo, hi - v], fmt="o" if j == 0 else "D", ms=6, color=COL[name], lw=2,
                    capsize=3, label=name)
        for xi, hi_, yi in zip(v, hi, yy):
            ax.text(hi_ + 0.4, yi, f"{xi:.1f}", va="center", fontsize=7.5, color=COL[name])
    ax.axvline(10, color=TEXT_2, lw=1, ls=":")
    ax.text(10.2, y[0] + 0.45, "10%: right", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, groups)
    ax.set_xlim(0, 27)
    ax.set_ylim(-0.6, len(groups) - 0.3)
    ax.set_xlabel("Drives failing before their own 10th percentile of remaining life, %")
    ax.set_title(f"Intervals by drive group, {main_d}", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")

    # c: proper score and ranking against the remaining-life model
    ax = axes[1, 0]
    names = list(VARIANTS)
    yb = np.arange(len(names))[::-1]
    for j, (d, mk) in enumerate(((main_d, "o"), ("1-year test", "^"))):
        g = cal[cal.design == d].set_index("model").loc[names]
        yy = yb + (0.15 if j == 0 else -0.15)
        for name, yi in zip(names, yy):
            r = g.loc[name]
            v = r.loglik_gain_per_1000
            lab = f"{d}" if name == names[0] else None
            note = f"AUC 90 d {r.auc_90d:.3f}, obs ÷ exp 1 y {r.obs_exp_1y:.2f}"
            if v < -6:
                ax.annotate("", xy=(-6, yi), xytext=(-5.1, yi),
                            arrowprops=dict(arrowstyle="->", color=COL[name], lw=2))
                ax.text(-5.0, yi, f"{v:.0f} ({r.loglik_gain_lo:.0f} to {r.loglik_gain_hi:.0f}), off the scale; "
                        + note, va="center", fontsize=7.5, color=COL[name],
                        bbox=dict(fc=ax.get_facecolor(), ec="none", pad=1.5))
            else:
                ax.errorbar(v, yi, xerr=[[v - r.loglik_gain_lo], [r.loglik_gain_hi - v]], fmt=mk, ms=7,
                            color=COL[name], lw=2, capsize=3, mfc=COL[name] if j == 0 else "none", mew=1.8)
                ax.text(-5.8, yi, note, va="center", fontsize=7.5, color=TEXT_2)
    ref = cal[cal.model == RL].set_index("design")
    ax.axvline(0, color=COL[RL], lw=2)
    ax.text(-5.8, yb[-1] - 0.6, f"remaining-life model (0), 3-year / 1-year test: AUC 90 d {ref.loc[main_d, 'auc_90d']:.3f} / "
            f"{ref.loc['1-year test', 'auc_90d']:.3f}, obs ÷ exp {ref.loc[main_d, 'obs_exp_1y']:.2f} / "
            f"{ref.loc['1-year test', 'obs_exp_1y']:.2f}", fontsize=7.5, color=COL[RL],
            bbox=dict(fc=ax.get_facecolor(), ec="none", pad=1.5))
    ax.plot([], [], "o", color=TEXT_2, label=f"{main_d} (filled)")
    ax.plot([], [], "^", color=TEXT_2, mfc="none", mew=1.8, label="1-year test (open)")
    ax.set_yticks(yb, names)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-0.9, len(names) - 0.4)
    ax.set_xlabel("Test log-likelihood gain over the remaining-life model, per 1,000 drive-landmarks")
    ax.set_title("Score against the remaining-life model (right is better)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    # d: cost against the remaining-life model
    ax = axes[1, 1]
    for d, ls, mk in (("3-year test, 365-day link", "-", "o"), ("1-year test, 90-day link", "--", "^")):
        for kind, lw, alpha in (("life rule", 2.4, 1.0), ("best in hindsight", 1.4, 0.6)):
            a_ = res[(res.design == d) & (res.policy == f"monitoring: {NEURAL}, {kind}")].set_index("cost_ratio")
            b_ = rlt[(rlt.design == d) & (rlt.policy == f"monitoring: {RL}, {kind}")].set_index("cost_ratio")
            diff = 100 * (a_.cost_vs_rtf - b_.cost_vs_rtf.loc[a_.index]).sort_index()
            ax.plot(diff.index, diff, ls, marker=mk, ms=5, lw=lw, alpha=alpha, color=COL[NEURAL],
                    label=f"{kind}, {d.split(',')[0]}")
    ax.axhline(0, color=COL[RL], lw=2, label=f"{RL} (0 = its cost)")
    ax.axhspan(-0.5, 0.5, color=TEXT_2, alpha=0.12, lw=0)
    ax.text(2.05, -0.42, "shaded: about the run-to-run noise", fontsize=7.5, color=TEXT_2)
    ax.set_xscale("log")
    plain_log_ticks(ax, list(rp.COST_RATIOS))
    ax.set_ylim(-3.2, 3.8)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("Cost against the remaining-life model, points of run to failure")
    ax.set_title("Cost as the replacement trigger: network on the age curve", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "55_neural_survival")


if __name__ == "__main__":
    main()

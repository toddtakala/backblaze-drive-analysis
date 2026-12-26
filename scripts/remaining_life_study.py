"""Remaining life per drive with tested prediction intervals.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/remaining_life_study.py
    PYTHONPATH=src python scripts/remaining_life_study.py --figure       # redraw figure 52 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/remaining_life_study.py --figure

Models compared on the same held-out drive-landmarks (bbrel.remaining_life has the method):

    age-only Weibull    the study's Weibull by drive model, no SMART (refitted on the survival model's window)
    survival model      Weibull by drive model times SMART state held fixed (bbrel.survival)
    shared age curve    one age curve for every drive model, shrunk per-model scale, no SMART; fitted on drive-days
                        from 2015-04 to the training end, and on the survival model's window as a check
    remaining-life model  the shared age curve times SMART effects that fade over time bands since the landmark,
                        fitted on quarterly training landmarks

Designs:
    3-year test   training ends 2022-09-30; test landmarks quarterly 2022-10 to 2025-07, followed to 2026-09-30
                  (up to four years); the survival model is refitted on 2019-10 to 2022-09
    1-year test   training ends 2025-09-30; test landmarks quarterly 2025-10 to 2026-07, followed to 2026-09-30;
                  the survival model is survival_study.py's published fit

Tests: observed over expected failures (expected = cumulative hazard up to each drive's exit, so censoring counts)
at 1 to 3 years and by decile of 1-year risk; AUC of the 1-year risk; and the intervals, by Kaplan-Meier on the
probability integral transform: the share of drives that fail before their own q-quantile of remaining life should
be q. Shares come with drive-bootstrap intervals (drives resampled, every landmark of a drive together).

Writes reports/tables/remaining_life_*.csv and reports/remaining_life.json; caches landmarks in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import warnings
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import risk_policy_study as rp  # noqa: E402

from bbrel import landmark as lmk  # noqa: E402
from bbrel import remaining_life as rl  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
AGE_START = "2015-04-01"
FOLLOW_END = "2026-09-30"
DESIGNS = {
    "3-year test": {"train_end": "2022-09-30", "train_lm": ("2016-01-01", "2022-07-01"),
                    "test_lm": ("2022-10-01", "2025-07-01"), "survival_train": ("2019-10-01", "2022-09-30"),
                    "horizons_y": (1, 2, 3)},
    "1-year test": {"train_end": "2025-09-30", "train_lm": ("2016-01-01", "2025-07-01"),
                    "test_lm": ("2025-10-01", "2026-07-01"), "survival_train": None, "horizons_y": (1,)},
}
SAMPLE_FRAC = 0.25            # share of training landmark rows without a failure kept (weighted back up)
QUANTILES = (0.1, 0.5, 0.9)
PIT_GRID = np.unique(np.r_[np.round(np.geomspace(0.002, 0.9, 32), 5), QUANTILES])
MIN_AT_RISK = 200
BOOT = 100
T_GRID_D = np.arange(0, 4 * 365 + 1, 30)
GROUPS = ["clean, under 3 years", "clean, 3 years and over", "SMART counts, not growing",
          "growing in the last 28 days"]
MODELS = ["age-only Weibull", "survival model", "shared age curve", "shared age curve, survival model's window",
          "remaining-life model", "remaining-life model, survival model's window"]
INTERVAL_MODELS = ("survival model", "remaining-life model", "remaining-life model, survival model's window")


def quarterly(first: str, last: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(first, last, freq="QS")]


def landmark_rows(first: str, last: str, end: str) -> pd.DataFrame:
    dates = quarterly(first, last)
    p = rp.CACHE / f"rl_landmarks_{dates[0]}_{dates[-1]}_q_to_{end}.parquet"
    if not p.exists():
        t0 = time.time()
        sv.landmarks(rp.DAILY, rp.DRIVES, dates, end).to_parquet(p)
        print(f"  built {p.name} in {time.time() - t0:.0f}s", flush=True)
    return pd.read_parquet(p)


def follow_up(lm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(time, event) in days since the landmark, failure or exit."""
    fail, exit_ = lmk.offsets(lm)
    event = ~np.isnan(fail)
    return np.where(event, fail, exit_), event


def age_curve(start: str, end: str) -> tuple[rl.AgeCurve, pd.DataFrame]:
    d = sv.drives_in_scope(rp.DRIVES, start, end)
    first, last = pd.to_datetime(d.first_date), pd.to_datetime(d.last_date)
    d0 = np.maximum(first, pd.Timestamp(start))
    d1 = np.minimum(last, pd.Timestamp(end))
    a0 = d.entry_age_d.to_numpy(float) + (d0 - first).dt.days.to_numpy()
    a1 = d.entry_age_d.to_numpy(float) + (d1 - first).dt.days.to_numpy() + 1
    failed = (d.event.to_numpy(bool) & (last <= pd.Timestamp(end))).to_numpy()
    keep = a1 > a0
    return rl.fit_age_curve(d.model.to_numpy()[keep], a0[keep], a1[keep], failed[keep])


def groups(lm: pd.DataFrame) -> np.ndarray:
    counts = (lm[[c for c in sv.COVARIATES if c != "grew_28d"]].to_numpy() > 0).any(1)
    grew = lm.grew_28d.to_numpy() > 0
    old = lm.age.to_numpy() >= 3 * rl.YEAR
    return np.select([grew, counts, old], GROUPS[3:0:-1], GROUPS[0])


def fit_model(curve: rl.AgeCurve, tr: pd.DataFrame, time_tr, ev_tr) -> tuple[rl.RemainingLife, list[dict], int]:
    """The landmark band fits on training landmarks, failures kept and the rest sampled."""
    idx, w = lmk.sample(ev_tr, SAMPLE_FRAC, seed=0)
    sub = tr.iloc[idx].reset_index(drop=True)
    off = rl.band_offsets(curve, sub.model.to_numpy(), sub.age.to_numpy(float), time_tr[idx])
    coef, binfo = rl.fit_bands(off, rl.band_events(time_tr[idx], ev_tr[idx]), sub[sv.COVARIATES].to_numpy(float), w)
    return rl.RemainingLife(curve, coef), binfo, len(sub)


def design_model(design: str) -> tuple[rl.RemainingLife, dict]:
    """The remaining-life model of a design (age curve from AGE_START, bands on all its training landmarks)."""
    cfg = DESIGNS[design]
    end = cfg["train_end"]
    curve, _ = age_curve(AGE_START, end)
    tr = landmark_rows(*cfg["train_lm"], end)
    tr = tr[tr.landmark < pd.Timestamp(end)].reset_index(drop=True)
    t, e = follow_up(tr)
    model, _, _ = fit_model(curve, tr, t, e)
    return model, {"train_end": end, "train_landmarks": int(len(tr)), "train_failures": int(e.sum()),
                   "age_start": AGE_START}


def hazards(te: pd.DataFrame, beta, params, weib, curve, curve_w, model, model_w) -> dict:
    """Each model's H(t) since the landmark for the test rows, as callables of a vector of t."""
    s, a, X = te.model.to_numpy(), te.age.to_numpy(float), te[sv.COVARIATES].to_numpy(float)
    lp = np.exp(X @ beta)
    W = lambda p: (lambda t: sv.weibull_cumhaz(p, s, a + t) - sv.weibull_cumhaz(p, s, a))
    Wp, Ww = W(params), W(weib)
    return {"age-only Weibull": Ww,
            "survival model": lambda t: Wp(t) * lp,
            "shared age curve": lambda t: curve.cumhaz(s, a, a + t),
            "shared age curve, survival model's window": lambda t: curve_w.cumhaz(s, a, a + t),
            "remaining-life model": lambda t: model.cumhaz(s, a, X, t),
            "remaining-life model, survival model's window": lambda t: model_w.cumhaz(s, a, X, t)}


def pit_point(h, T, E, m, q) -> pd.Series:
    u = -np.expm1(-h(T))
    return pd.Series({"share": rl.km_pit(u[m], E[m], np.array([q]), min_at_risk=MIN_AT_RISK)[0]})


def boot_weights(serial: pd.Series, B: int, seed: int = 0) -> np.ndarray:
    codes, uniq = pd.factorize(serial)
    rng = np.random.default_rng(seed)
    return rng.poisson(1.0, (B, len(uniq)))[:, codes].astype(float)


def main() -> None:
    warnings.filterwarnings("ignore", message="All-NaN slice")
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 52")
    if ap.parse_args().figure:
        return figure()
    curves_t, bands_t, cal, deciles, pit, grp, surv, dm, out = [], [], [], [], [], [], [], [], {}
    for design, cfg in DESIGNS.items():
        end = cfg["train_end"]
        print(f"== {design}", flush=True)
        beta, params, weib, fitted = rp.design_models(cfg["survival_train"])
        sw = cfg["survival_train"] or fitted["train"]
        curve, ctab = age_curve(AGE_START, end)
        curve_w, ctab_w = age_curve(sw[0], sw[1])
        for lab, t in (("2015-04 to training end", ctab), ("survival model's window", ctab_w)):
            curves_t.append(t.assign(design=design, fit=lab))
        print("  shared age curve, failures per drive-year by age:",
              dict(zip(ctab.age_from_y, (ctab.rate_per_year * 100).round(2))), flush=True)

        tr = landmark_rows(*cfg["train_lm"], end)
        tr = tr[tr.landmark < pd.Timestamp(end)].reset_index(drop=True)
        time_tr, ev_tr = follow_up(tr)
        t0 = time.time()
        model, binfo, kept = fit_model(curve, tr, time_tr, ev_tr)
        # the same model on the survival model's window only: its age curve, and landmarks from its start
        inw = (tr.landmark >= pd.Timestamp(sw[0])).to_numpy()
        trw = tr[inw].reset_index(drop=True)
        tw, ew = follow_up(trw)
        model_w, binfo_w, _ = fit_model(curve_w, trw, tw, ew)
        print(f"  band fits on {len(tr):,} training drive-landmarks ({kept:,} kept, {int(ev_tr.sum()):,} "
              f"failures; {len(trw):,} in the survival model's window) in {time.time() - t0:.0f}s", flush=True)
        for fit_lab, mdl, bi in (("2016 to training end", model, binfo), ("survival model's window", model_w, binfo_w)):
            for k, (c, i) in enumerate(zip(mdl.coef, bi)):
                bands_t.append({"design": design, "fit": fit_lab, "band_from_d": rl.BANDS_D[k], **i,
                                "level": float(np.exp(c[0])),
                                **{f"hr_{v}": float(np.exp(b)) for v, b in zip(sv.COVARIATES, c[1:])}})
        print(pd.DataFrame(bands_t)[lambda d: d.design == design].round(3).to_string(index=False), flush=True)

        te = landmark_rows(*cfg["test_lm"], FOLLOW_END)
        te = te[te.model.isin(params) & te.model.isin(weib)].reset_index(drop=True)
        T, E = follow_up(te)
        g = groups(te)
        H = hazards(te, beta, params, weib, curve, curve_w, model, model_w)
        bw = boot_weights(te.serial_number, BOOT)
        print(f"  test: {len(te):,} drive-landmarks, {te.serial_number.nunique():,} drives, {int(E.sum()):,} "
              f"failures by {FOLLOW_END}", flush=True)
        info = {"train_landmarks": int(len(tr)), "train_failures": int(ev_tr.sum()), "test_drive_landmarks": int(len(te)),
                "test_drives": int(te.serial_number.nunique()), "test_failures": int(E.sum()),
                "survival_model_train": list(sw), "group_rows": {k: int((g == k).sum()) for k in GROUPS}}
        H1, kmq, by_dm = {}, {}, []
        for name in MODELS:
            h = H[name]
            HT = h(T)
            u = -np.expm1(-HT)
            r = {"design": design, "model": name, "rows_zero_hazard": int((HT <= 0).sum())}
            for hy in cfg["horizons_y"]:
                hd = hy * 365.0
                Hh = h(np.minimum(T, hd))
                obs = (E & (T <= hd)).sum()
                r[f"obs_exp_{hy}y"] = float(obs / Hh.sum())
                r[f"obs_exp_{hy}y_prob"] = float(obs / (-np.expm1(-Hh)).sum())   # each drive capped at one failure
            H1[name] = h(np.full(len(te), 365.0))
            from sklearn.metrics import roc_auc_score
            for lab, hd in (("1y", 365), ("90d", 90)):
                known = (E & (T <= hd)) | (T > hd)
                yk = E[known] & (T[known] <= hd)
                score = h(np.full(len(te), float(hd)))[known]
                r[f"auc_{lab}"] = float(roc_auc_score(yk, score)) if 0 < yk.sum() < len(yk) else np.nan
            e365 = h(np.minimum(T, 365.0))
            by_dm.append(pd.DataFrame({"drive_model": te.model, "observed": (E & (T <= 365)).astype(float),
                                       "expected": e365, "expected_prob": -np.expm1(-e365)})
                         .groupby("drive_model").sum().assign(model=name, design=design,
                                                              rows=te.groupby("model").size()))
            cal.append(r)
            dec = pd.qcut(pd.Series(H1[name]).rank(method="first"), 10, labels=False).to_numpy()
            e1 = h(np.minimum(T, 365.0))
            o1 = (E & (T <= 365)).astype(float)
            deciles.append(pd.DataFrame({"design": design, "model": name, "decile": np.arange(1, 11),
                                         "expected": np.bincount(dec, weights=e1, minlength=10),
                                         "observed": np.bincount(dec, weights=o1, minlength=10)}))
            for gname, m in [("all drives", np.ones(len(te), bool))] + [(k, g == k) for k in GROUPS]:
                F = rl.km_pit(u[m], E[m], PIT_GRID, min_at_risk=MIN_AT_RISK)
                row = pd.DataFrame({"design": design, "model": name, "group": gname, "q": PIT_GRID, "share": F})
                if name in INTERVAL_MODELS[:2]:
                    bs = np.array([rl.km_pit(u[m], E[m], PIT_GRID, bw[b][m], min_at_risk=MIN_AT_RISK)
                                   for b in range(BOOT)])
                    with np.errstate(all="ignore"):
                        row["lo"], row["hi"] = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
                    kmq[name, gname] = row.set_index("q")
                pit.append(row)
            print(f"  {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items() if k.startswith(("obs", "auc")))
                  + f"; zero-hazard rows {r['rows_zero_hazard']:,}", flush=True)

        # intervals and observed against predicted survival, by group
        for name in INTERVAL_MODELS:
            h = H[name]
            qs = {q: rl.quantile(h, len(te), q) for q in QUANTILES}
            for k in GROUPS:
                m = g == k
                rec = {"design": design, "model": name, "group": k, "rows": int(m.sum()), "failures": int(E[m].sum())}
                for q in QUANTILES:
                    tq = qs[q][m] / rl.YEAR
                    rec[f"t{int(q * 100)}_median_y"] = float(np.median(tq))
                    rec[f"t{int(q * 100)}_beyond_20y"] = float(np.isinf(tq).mean())
                    km = kmq[name, k].loc[q] if (name, k) in kmq else pit_point(H[name], T, E, m, q)
                    rec[f"fail_before_t{int(q * 100)}"] = float(km.share)
                    rec[f"fail_before_t{int(q * 100)}_lo"] = float(km.get("lo", np.nan))
                    rec[f"fail_before_t{int(q * 100)}_hi"] = float(km.get("hi", np.nan))
                grp.append(rec)
                obs = rl.km_pit(T[m].astype(float), E[m], T_GRID_D.astype(float), min_at_risk=MIN_AT_RISK)
                pred = np.array([np.mean(-np.expm1(-h(np.full(len(te), float(t)))[m])) for t in T_GRID_D])
                surv.append(pd.DataFrame({"design": design, "model": name, "group": k, "t_d": T_GRID_D,
                                          "observed_failed": obs, "predicted_failed": pred}))
            print(pd.DataFrame(grp)[lambda d: (d.design == design) & (d.model == name)].round(3)
                  .drop(columns=["design"]).to_string(index=False), flush=True)
        dm.append(pd.concat(by_dm).reset_index())
        out[design] = info | {"designs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}}

    TABLES.mkdir(exist_ok=True)
    pd.concat(curves_t).to_csv(TABLES / "remaining_life_age_curve.csv", index=False)
    pd.DataFrame(bands_t).to_csv(TABLES / "remaining_life_bands.csv", index=False)
    pd.DataFrame(cal).to_csv(TABLES / "remaining_life_calibration.csv", index=False)
    dd = pd.concat(deciles)
    dd["obs_exp"] = dd.observed / dd.expected
    dd.to_csv(TABLES / "remaining_life_deciles.csv", index=False)
    pd.concat(pit).to_csv(TABLES / "remaining_life_pit.csv", index=False)
    pd.DataFrame(grp).to_csv(TABLES / "remaining_life_groups.csv", index=False)
    pd.concat(dm).to_csv(TABLES / "remaining_life_by_drive_model.csv", index=False)
    pd.concat(surv).to_csv(TABLES / "remaining_life_survival_curves.csv", index=False)
    out |= {"age_start": AGE_START, "follow_end": FOLLOW_END, "bands_d": list(rl.BANDS_D),
            "age_edges_y": list(rl.AGE_EDGES_Y), "shrink": rl.SHRINK, "sample_frac": SAMPLE_FRAC, "boot": BOOT,
            "quantiles": list(QUANTILES), "min_at_risk": MIN_AT_RISK}
    Path("reports/remaining_life.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(pd.DataFrame(cal).round(3).to_string(index=False))
    print(dd.pivot_table(index=["design", "model"], columns="decile", values="obs_exp").round(2).to_string())


def figure() -> None:
    """52: remaining life per drive, calibration and tested intervals (3-year test)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    d = "3-year test"
    dec = pd.read_csv(TABLES / "remaining_life_deciles.csv").query("design == @d")
    sc = pd.read_csv(TABLES / "remaining_life_survival_curves.csv").query("design == @d")
    pit = pd.read_csv(TABLES / "remaining_life_pit.csv").query("design == @d")
    grp = pd.read_csv(TABLES / "remaining_life_groups.csv").query("design == @d")
    RLM, SURV = "remaining-life model", "survival model"
    MCOL = {SURV: SERIES[0], "shared age curve": NEUTRAL, RLM: SERIES[6]}
    GCOL = dict(zip(GROUPS, [SERIES[2], SERIES[5], SERIES[3], SERIES[1]]))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a: observed over expected by decile of 1-year risk
    ax = axes[0, 0]
    for name, label in ((SURV, "survival model (Weibull per drive model)"),
                        ("shared age curve", "shared age curve, no SMART"), (RLM, "remaining-life model")):
        g = dec[dec.model == name].sort_values("decile")
        ax.plot(g.decile, g.obs_exp, "-o", ms=5, lw=2.4 if name == RLM else 2, color=MCOL[name], label=label)
    ax.axhline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    ax.set_ylim(0.02, 8)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile of predicted 1-year risk (1 = lowest)")
    ax.set_ylabel("Observed ÷ expected failures within a year")
    ax.set_title("Calibration on test landmarks, first year", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")

    # b: observed against predicted cumulative failures by SMART state, over four years
    ax = axes[0, 1]
    for k in GROUPS:
        g = sc[(sc.model == RLM) & (sc.group == k)]
        ax.plot(g.t_d / 365.25, 100 * g.predicted_failed, "-", color=GCOL[k], lw=2, label=k)
        ax.plot(g.t_d / 365.25, 100 * g.observed_failed, "o", color=GCOL[k], ms=3.5)
        s_ = sc[(sc.model == SURV) & (sc.group == k)]
        ax.plot(s_.t_d / 365.25, 100 * s_.predicted_failed, ":", color=GCOL[k], lw=1.3)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    ax.set_ylim(0.2, 100)
    ax.set_xlim(0, 4)
    ax.set_xlabel("Years after the landmark")
    ax.set_ylabel("Failed, % of drives (log scale)")
    ax.set_title("Failures by SMART state: observed (dots), predicted (lines)", fontsize=10)
    h, l_ = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=TEXT_2, lw=2), Line2D([], [], color=TEXT_2, lw=1.3, ls=":"),
          Line2D([], [], color=TEXT_2, marker="o", ls="", ms=3.5)]
    l_ += ["remaining-life model", "survival model", "observed (Kaplan-Meier)"]
    ax.legend(h, l_, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)

    # c: the interval test, share failing before their own q-quantile
    ax = axes[1, 0]
    ax.plot([0.002, 0.9], [0.002, 0.9], color=TEXT_2, lw=1, ls=":")
    for k in GROUPS:
        g = pit[(pit.model == RLM) & (pit.group == k)].dropna(subset=["share"])
        ax.plot(g.q, g.share, "-", color=GCOL[k], lw=2, label=k)
        if "lo" in g:
            ax.fill_between(g.q, g.lo, g.hi, color=GCOL[k], alpha=0.18, lw=0)
    for name, ls in ((SURV, "--"),):
        g = pit[(pit.model == name) & (pit.group == "all drives")].dropna(subset=["share"])
        ax.plot(g.q, g.share, ls, color=MCOL[name], lw=1.8, label="survival model, all drives")
    g = pit[(pit.model == RLM) & (pit.group == "all drives")].dropna(subset=["share"])
    ax.plot(g.q, g.share, "-", color=MCOL[RLM], lw=2.6, label="remaining-life model, all drives")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in ("x", "y"):
        plain_log_ticks(ax, [0.003, 0.01, 0.03, 0.1, 0.3, 0.9], axis)
    ax.set_xlim(0.002, 0.95)
    ax.set_ylim(0.002, 0.95)
    ax.set_xlabel("Quantile q of each drive's predicted failure time")
    ax.set_ylabel("Share of drives failing before it (Kaplan-Meier)")
    ax.set_title("Interval test: fail before the q-quantile should be q", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left", title="remaining-life model by SMART state", title_fontsize=7.5)

    # d: the per-drive intervals, median over drives in each group
    ax = axes[1, 1]
    cap = 20.0
    for i, k in enumerate(GROUPS[::-1]):
        r = grp[(grp.model == RLM) & (grp.group == k)].iloc[0]
        t10, t50, t90 = (min(r[f"t{q}_median_y"], cap) for q in (10, 50, 90))
        ax.plot([t10, t90], [i, i], "-", color=GCOL[k], lw=7, solid_capstyle="butt", alpha=0.55)
        ax.plot([t10], [i], "|", color=GCOL[k], ms=16, mew=2.5)
        ax.plot([t50], [i], "D" if t50 < cap else ">", color=GCOL[k], ms=8)
        tested = f"{100 * r.fail_before_t10:.0f}% fail before it"
        if np.isfinite(r.fail_before_t50):
            tested += f"; {100 * r.fail_before_t50:.0f}% before the median"
        ax.text(0.09, i + 0.22, f"10th percentile {r.t10_median_y:.1f} y: {tested}", fontsize=7.5, color=TEXT_2,
                va="bottom")
    ax.axvspan(4, cap * 1.3, color=NEUTRAL, alpha=0.12, lw=0)
    ax.text(4.2, -0.6, "beyond the test's 4-year follow-up", fontsize=7.5, color=TEXT_2)
    ax.set_xscale("log")
    plain_log_ticks(ax, [0.1, 0.3, 1, 3, 10, 20])
    ax.set_xlim(0.08, cap * 1.3)
    ax.set_ylim(-0.9, len(GROUPS) - 0.3)
    ax.set_yticks(range(len(GROUPS)), GROUPS[::-1])
    ax.set_xlabel("Remaining life, years (median over drives; 20 = 20 or more)")
    ax.set_title("A drive's 80% interval: 10th percentile, median, 90th", fontsize=10)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "52_remaining_life")


if __name__ == "__main__":
    main()

"""How often to refit the remaining-life model: calibration, ranking and cost by refit cadence.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/refit_cadence_study.py
    PYTHONPATH=src python scripts/refit_cadence_study.py --figure       # redraw figure 54 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/refit_cadence_study.py --figure

Three studies ran into drift between years: the recalibrated trigger, the remaining-life intervals for drives with
growing errors, and the remaining-life trigger in the quiet 2025-26 year. This study asks how much refitting fixes.
Each cadence decides which remaining-life model (remaining_life_study.fit_model, age curve from AGE_START) is live
on a date D, using only data known on the day before D:

    fixed            trained once, to 2022-09-30
    fixed + level    the fixed model with its hazard scaled each quarter by observed / expected failures over the
                     previous year's quarterly landmarks, followed to the day before D
    yearly           refitted each October, on data to 30 September
    yearly + level   the yearly model with the quarterly level update
    quarterly        refitted every quarter, on data to the day before D

Calibration and ranking: for every quarterly landmark from 2022-10-01 to 2026-07-01, followed to 2026-09-30, the
live model's observed over expected failures within 90 days and a year (expected = cumulative hazard up to each
drive's exit, so censoring counts), for all drives and for drives whose media errors grew in the last 28 days, and
the 90-day AUC.

Cost: for the three-year test's alarm window (2022-10-01 to 2025-09-30, 365-day link), the daily alarm days of each
quarter (or year) are computed with the model live then, combined per drive, and run through the policy
simulation with the life rule at each cost ratio, as in remaining_life_trigger_study.py. A level update k changes
the threshold, not the alarm computation: 1 - exp(-k H) >= t  <=>  1 - exp(-H) >= 1 - (1 - t)^(1/k).

Writes reports/tables/cadence_*.csv and reports/cadence.json; caches in data/survival/cadence/.
"""
from __future__ import annotations

import argparse
import json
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
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import remaining_life as rl  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
CACHE = rp.CACHE / "cadence"
FIRST_TRAIN_LM = "2016-01-01"
TEST_LM = ("2022-10-01", "2026-07-01")
COST_WINDOW = ("2022-10-01", "2025-09-30")
COST_DESIGN = "3-year test, 365-day link"
LINK = 365
HORIZONS = (90, 365)
CADENCES = ["fixed", "fixed + level", "yearly", "yearly + level", "quarterly"]


def day_before(d: str) -> str:
    return (pd.Timestamp(d) - pd.Timedelta(1, "D")).strftime("%Y-%m-%d")


def live_end(cadence: str, d: str) -> str:
    """The training cutoff of the model live on date d."""
    if cadence.startswith("fixed"):
        return "2022-09-30"
    if cadence.startswith("yearly"):
        t = pd.Timestamp(d)
        y = t.year if t.month >= 10 else t.year - 1
        return f"{y}-09-30"
    return day_before(d)


class Models:
    """Remaining-life models by training cutoff, fitted on demand from one landmark set."""

    def __init__(self, lm_all: pd.DataFrame):
        self.lm_all = lm_all
        self.cache: dict[str, rl.RemainingLife] = {}

    def __call__(self, end: str) -> rl.RemainingLife:
        if end not in self.cache and end == rls.DESIGNS["3-year test"]["train_end"]:
            # the fixed model is the one remaining_life_study.py and the trigger study used, row order included
            self.cache[end], _ = rls.design_model("3-year test")
            print(f"  model to {end}: remaining_life_study.design_model('3-year test')", flush=True)
        if end not in self.cache:
            t0 = time.time()
            curve, _ = rls.age_curve(rls.AGE_START, end)
            tr = rl.censor_landmarks(self.lm_all[self.lm_all.landmark < pd.Timestamp(end)], end)
            t, e = rls.follow_up(tr)
            self.cache[end], _, _ = rls.fit_model(curve, tr, t, e)
            print(f"  fitted model to {end} on {len(tr):,} landmark rows ({int(e.sum()):,} failures) "
                  f"in {time.time() - t0:.0f}s", flush=True)
        return self.cache[end]


def hazard(m: rl.RemainingLife, lm: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    return m.cumhaz(lm.model.to_numpy(), lm.age.to_numpy(float), lm[sv.COVARIATES].to_numpy(float), t)


def level(m: rl.RemainingLife, lm_all: pd.DataFrame, d: str) -> tuple[float, int, float]:
    """Observed / expected failures of model m on the quarterly landmarks of the year before d, followed to the day
    before d: (k, observed, expected)."""
    t0 = pd.Timestamp(d) - pd.Timedelta(365, "D")
    past = lm_all[(lm_all.landmark >= t0) & (lm_all.landmark < pd.Timestamp(d))]
    past = rl.censor_landmarks(past, day_before(d))
    T, E = rls.follow_up(past)
    exp_ = hazard(m, past, T).sum()
    return float(E.sum() / exp_), int(E.sum()), float(exp_)


def windows(cadence: str) -> list[tuple[str, str]]:
    """Alarm sub-windows of the cost window, each with one live model and level."""
    s, e = COST_WINDOW
    if cadence == "fixed":
        return [(s, e)]
    if cadence == "yearly":
        starts = pd.date_range(s, e, freq="YS-OCT")
    else:
        starts = pd.date_range(s, e, freq="QS-OCT")
    out = []
    for i, st in enumerate(starts):
        en = starts[i + 1] - pd.Timedelta(1, "D") if i + 1 < len(starts) else pd.Timestamp(e)
        out.append((st.strftime("%Y-%m-%d"), en.strftime("%Y-%m-%d")))
    return out


def combine(frames: list[pd.DataFrame], n_thr: int) -> pd.DataFrame:
    """Per drive across sub-windows: first and last day observed, failed in any, earliest alarm of each kind."""
    a = pd.concat(frames)
    agg = {"model": "first", "fd": "min", "ld": "max", "event": "max", "rule_first": "min"}
    agg |= {f"rl_first_{k}": "min" for k in range(n_thr)}
    out = a.groupby("serial_number", as_index=False).agg(agg)
    out["drive_days"] = out.ld - out.fd + 1
    return out


def main() -> None:
    warnings.filterwarnings("ignore", message="All-NaN slice")
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 54")
    if ap.parse_args().figure:
        return figure()
    CACHE.mkdir(parents=True, exist_ok=True)
    lm_all = rls.landmark_rows(FIRST_TRAIN_LM, TEST_LM[1], rls.FOLLOW_END)
    # the shortcut, checked on real data: censoring the full set reproduces landmarks built to an earlier end
    ref = rls.landmark_rows(FIRST_TRAIN_LM, "2022-07-01", "2022-09-30")
    cen = rl.censor_landmarks(lm_all[lm_all.landmark <= pd.Timestamp("2022-07-01")], "2022-09-30")
    key = ["serial_number", "landmark"]
    a_, b_ = ref.sort_values(key).reset_index(drop=True), cen.sort_values(key).reset_index(drop=True)
    assert len(a_) == len(b_) and (a_.serial_number == b_.serial_number).all()
    assert (a_.exit_date == b_.exit_date).all() and a_.fail_date.equals(b_.fail_date)
    print(f"censoring check passed on {len(a_):,} landmark rows", flush=True)
    models = Models(lm_all)

    # calibration and ranking, landmark by landmark
    from sklearn.metrics import roc_auc_score
    test_dates = rls.quarterly(*TEST_LM)
    cal, levels = [], []
    for d in test_dates:
        te = lm_all[lm_all.landmark == pd.Timestamp(d)].reset_index(drop=True)
        T, E = rls.follow_up(te)
        grew = te.grew_28d.to_numpy() > 0
        for c in CADENCES:
            m = models(live_end(c, d))
            k = 1.0
            if c.endswith("level"):
                k, o, x = level(m, lm_all, d)
                levels.append({"cadence": c, "landmark": d, "k": k, "observed": o, "expected": x})
            r = {"cadence": c, "landmark": d, "model_end": live_end(c, d), "k": k, "rows": len(te)}
            for h in HORIZONS:
                Hh = k * hazard(m, te, np.minimum(T, float(h)))
                o = E & (T <= h)
                r[f"obs_{h}d"], r[f"exp_{h}d"] = int(o.sum()), float(Hh.sum())
                r[f"obs_{h}d_growing"], r[f"exp_{h}d_growing"] = int(o[grew].sum()), float(Hh[grew].sum())
                r[f"full_{h}d"] = bool((T > h).any())
            known = (E & (T <= 90)) | (T > 90)
            yk = E[known] & (T[known] <= 90)
            r["auc_90d"] = float(roc_auc_score(yk, hazard(m, te, np.full(len(te), 90.0))[known])) \
                if 0 < yk.sum() < len(yk) else np.nan
            cal.append(r)
        print(f"  {d}: " + ", ".join(f"{x['cadence']} {x['obs_90d'] / x['exp_90d']:.2f}"
                                     for x in cal[-len(CADENCES):]) + " (90-day observed / expected)", flush=True)
    cal = pd.DataFrame(cal)

    # cost in the three-year test's alarm window
    fd_ = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd_, fc.day(rp.FREEZE)))
    slots = ps.build_slots(fd_, rp.FREEZE)
    curves = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    train, window, L = rp.DESIGNS[COST_DESIGN]
    assert tuple(window) == COST_WINDOW and L == LINK
    beta, params, weib, _ = rp.design_models(train)
    pn = lt.p_new(new_curve, LINK)
    rules = [lt.life_rule(cr, pn) for cr in rp.COST_RATIOS]
    rows, picks, out = [], [], {}
    for c in CADENCES:
        frames, wins = [], []
        for s, e in windows(c):
            m = models(live_end(c, s))
            k = level(m, lm_all, s)[0] if c.endswith("level") else 1.0
            thr = [1 - (1 - t) ** (1 / k) for t in rules]
            p = CACHE / f"alarms_{c.replace(' + ', '_')}_{s}_{e}.parquet"
            if not p.exists():
                t0 = time.time()
                sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, s, e, thr, LINK, remaining=m).to_parquet(p)
                print(f"  {c}: alarms {s} to {e} in {time.time() - t0:.0f}s (model to {live_end(c, s)}, "
                      f"level {k:.3f})", flush=True)
            frames.append(pd.read_parquet(p))
            wins.append({"start": s, "end": e, "model_end": live_end(c, s), "k": k})
        a = combine(frames, len(rules))
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        rule = ps.params_from_alarms(*args, a.rule_first.to_numpy(float), LINK)
        for i, cr in enumerate(rp.COST_RATIOS):
            ts = ps.t_star_table(life, cr)
            q = ps.params_from_alarms(*args, a[f"rl_first_{i}"].to_numpy(float), LINK)
            for mon, pol, label in ((rule, "run to failure", "run to failure"),
                                    (rule, "monitoring", "monitoring: SMART rule"),
                                    (q, "monitoring", f"monitoring: remaining-life model, life rule, {c}")):
                rows.append({"cadence": c, **rp.run(slots, curves, new_curve, ts, mon, pol, label, cr)})
            picks.append({"cadence": c, "cost_ratio": cr, **rp.describe(q, c, rules[i])})
        out[c] = {"windows": wins, "drives": int(len(a))}
        r10 = next(r for r in rows if r["cadence"] == c and r["cost_ratio"] == 10 and "remaining" in r["policy"])
        print(f"  {c}: cost at 10:1, {r10['cost']:,.0f}", flush=True)

    res = pd.DataFrame(rows)
    rtf = res[res.policy == "run to failure"].groupby("cost_ratio").cost
    assert (rtf.max() - rtf.min()).abs().max() < 1e-6, "run to failure must not depend on the cadence"
    base = res[res.policy == "run to failure"].drop_duplicates("cost_ratio").set_index("cost_ratio").cost
    res["cost_vs_rtf"] = res.cost / res.cost_ratio.map(base)
    old = pd.read_csv(TABLES / "rl_trigger_summary.csv")
    old = old[old.design == COST_DESIGN]
    for pol in ("run to failure", "monitoring: SMART rule"):
        mine = res[res.policy == pol].groupby("cost_ratio").cost.agg(["min", "max"])
        theirs = old[old.policy == pol].set_index("cost_ratio").cost
        assert np.allclose(mine["min"], theirs.loc[mine.index]) and np.allclose(mine["max"], theirs.loc[mine.index]), pol
    fixed = res[res.policy == "monitoring: remaining-life model, life rule, fixed"].set_index("cost_ratio").cost
    ref_ = old[old.policy == "monitoring: remaining-life model, life rule"].set_index("cost_ratio").cost
    assert np.allclose(fixed, ref_.loc[fixed.index]), "the fixed cadence must reproduce remaining_life_trigger_study"

    TABLES.mkdir(exist_ok=True)
    cal.to_csv(TABLES / "cadence_calibration.csv", index=False)
    pd.DataFrame(levels).to_csv(TABLES / "cadence_levels.csv", index=False)
    res.to_csv(TABLES / "cadence_summary.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "cadence_thresholds.csv", index=False)
    summ = []
    for c in CADENCES:
        g = cal[cal.cadence == c]
        rec = {"cadence": c}
        for h in HORIZONS:
            oe = g[f"obs_{h}d"] / g[f"exp_{h}d"]
            rec[f"obs_exp_{h}d"] = float(g[f"obs_{h}d"].sum() / g[f"exp_{h}d"].sum())
            rec[f"mean_abs_log_oe_{h}d"] = float(np.abs(np.log(oe)).mean())
            rec[f"worst_oe_{h}d"] = float(oe.iloc[np.argmax(np.abs(np.log(oe)))])
            rec[f"obs_exp_{h}d_growing"] = float(g[f"obs_{h}d_growing"].sum() / g[f"exp_{h}d_growing"].sum())
        rec["auc_90d"] = float(g.auc_90d.mean())
        summ.append(rec)
    summ = pd.DataFrame(summ)
    summ.to_csv(TABLES / "cadence_calibration_summary.csv", index=False)
    out |= {"test_landmarks": test_dates, "cost_window": list(COST_WINDOW), "link_d": LINK,
            "models_fitted": sorted(models.cache), "life_rule_thresholds": dict(zip(map(str, rp.COST_RATIOS), rules)),
            "freeze": rp.FREEZE, "horizon_y": rp.HORIZON_Y, "seeds": rp.SEEDS, "slots": int(len(slots))}
    Path("reports/cadence.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(summ.round(3).to_string(index=False))
    print(res[res.policy.str.startswith("monitoring: remaining")].pivot_table(
        index="cadence", columns="cost_ratio", values="cost_vs_rtf").mul(100).round(1).to_string())
    print(pd.DataFrame(picks)[["cadence", "cost_ratio", "catch", "false_alarm_rate", "lead_median_d"]]
          .round(4).to_string(index=False))


def figure() -> None:
    """54: refit cadence of the remaining-life model, calibration, ranking and cost."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from bbrel.plots import SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    cal = pd.read_csv(TABLES / "cadence_calibration.csv", parse_dates=["landmark"])
    summ = pd.read_csv(TABLES / "cadence_calibration_summary.csv").set_index("cadence")
    res = pd.read_csv(TABLES / "cadence_summary.csv")
    COL = dict(zip(CADENCES, [SERIES[6], SERIES[4], SERIES[0], SERIES[2], SERIES[1]]))
    LS = {"fixed": "-", "fixed + level": "--", "yearly": "-", "yearly + level": "--", "quarterly": "-"}
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a: observed over expected within a year, by landmark quarter
    ax = axes[0, 0]
    for c in CADENCES:
        g = cal[cal.cadence == c].sort_values("landmark")
        ax.plot(g.landmark, g.obs_365d / g.exp_365d, LS[c], marker="o", ms=4, lw=2, color=COL[c], label=c)
    ax.axhline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.4, 0.5, 0.7, 1, 1.4], ["0.4", "0.5", "0.7", "1", "1.4"])
    ax.set_ylim(0.35, 1.6)
    ax.set_xlabel("Landmark (date the forecast is made)")
    ax.set_ylabel("Observed ÷ expected failures within a year")
    ax.set_title("Level: refits chase the past, level updates lag the turns", fontsize=10)
    ax.text(0.99, 0.02, "landmarks after 2025-09 have less than a year of follow-up", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=TEXT_2)
    ax.legend(fontsize=7.5, loc="lower left", title="refit cadence", title_fontsize=7.5)

    # b: 90-day AUC by landmark quarter
    ax = axes[0, 1]
    for c in ("fixed", "yearly", "quarterly"):
        g = cal[cal.cadence == c].sort_values("landmark")
        ax.plot(g.landmark, g.auc_90d, "-", marker="o", ms=4, lw=2, color=COL[c],
                label=f"{c}{' (level updates leave the ranking unchanged)' if c == 'fixed' else ''}")
    ax.set_ylim(0.74, 0.89)
    ax.set_xlabel("Landmark (date the forecast is made)")
    ax.set_ylabel("AUC, failure within 90 days")
    ax.set_title("Ranking: what refitting buys", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")

    # c: typical calibration error by cadence
    ax = axes[1, 0]
    x = np.arange(len(CADENCES))
    w = 0.38
    for j, (h, lab) in enumerate(((90, "within 90 days"), (365, "within a year"))):
        v = 100 * (np.exp(summ.loc[CADENCES, f"mean_abs_log_oe_{h}d"]) - 1)
        bars = ax.bar(x + (j - 0.5) * w, v, w, color=[COL[c] for c in CADENCES], alpha=0.55 if j == 0 else 1.0,
                      label=lab)
        for xi, vi in zip(x + (j - 0.5) * w, v):
            ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=7.5, color=TEXT_2)
    ax.set_xticks(x, CADENCES)
    ax.set_ylim(0, 58)
    ax.set_ylabel("Typical miss in observed ÷ expected, % (geometric)")
    ax.set_title("Typical quarterly miss: left bars 90 days, right bars a year", fontsize=10)

    # d: cost against the fixed model
    ax = axes[1, 1]
    rl_ = res[res.policy.str.startswith("monitoring: remaining-life")]
    fixed = rl_[rl_.cadence == "fixed"].set_index("cost_ratio").cost_vs_rtf
    for c in CADENCES[1:]:
        g = rl_[rl_.cadence == c].set_index("cost_ratio").cost_vs_rtf.sort_index()
        ax.plot(g.index, 100 * (g - fixed.loc[g.index]), LS[c], marker="o", ms=5, lw=2, color=COL[c], label=c)
    ax.axhline(0, color=COL["fixed"], lw=2, label="fixed (0 = its cost)")
    ax.axhspan(-0.5, 0.5, color=TEXT_2, alpha=0.12, lw=0)
    ax.text(2.6, -0.42, "shaded: about the run-to-run noise", fontsize=7.5, color=TEXT_2)
    ax.set_xscale("log")
    plain_log_ticks(ax, list(rp.COST_RATIOS))
    ax.set_ylim(-3, 2)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("Cost against the fixed model, points of run to failure")
    ax.set_title("Cost: refits help only at 10:1, life rule, 3-year test", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "54_refit_cadence")


if __name__ == "__main__":
    main()

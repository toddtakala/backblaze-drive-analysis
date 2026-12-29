"""The survival model's ranking with a recalibrated risk over the link, as a replacement trigger.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/recalibrated_trigger_study.py
    PYTHONPATH=src python scripts/recalibrated_trigger_study.py --figure       # redraw figure 51 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/recalibrated_trigger_study.py --figure

Follow-up to life_threshold_study.py. There the life rule (swap when P(fail within the link L) >= 1 / cost ratio
+ P_new(L)) found the best threshold on the landmark Cox model, whose risk over L is calibrated but ranks drives less
well, and fired far too often on the survival model (Weibull baseline, SMART state held fixed over L), which ranks
better but over-predicts. This study keeps the survival model's ranking and recalibrates its L-day risk p:

    logit q = a + b logit p        (logistic recalibration, fitted on the design's training landmarks)

a and b are fitted on every drive in service on each monthly training landmark with a full L days of follow-up,
the outcome being a failure within L (a drive that leaves without failing counts as no failure, as the simulation
books it). The life rule is then applied to q. The map is monotone, so it is a threshold on p:

    p* = expit((logit(1 / c + P_new(L)) - a) / b)

and the alarm days come from the same daily computation (survival.first_alarms) at p*. The best threshold in
hindsight is unchanged by a monotone map, so it is life_threshold_study.py's "survival model, best in hindsight".

Calibration is also checked out of sample, on monthly test landmarks inside the alarm window with a full L days of
follow-up: observed over expected, overall and by risk decile, and the calibration intercept and slope, for p and q.

Writes reports/tables/recal_trigger_*.csv and reports/recal_trigger.json; caches alarm days in data/survival/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).parent))
import life_threshold_study as lt  # noqa: E402
import risk_policy_study as rp  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
TEST_LANDMARKS = {   # design: first and last monthly test landmark (a full link of follow-up inside the window)
    "3-year test, 365-day link": ("2022-10-01", "2024-09-01"),
    "1-year test, 90-day link": ("2025-10-01", "2026-06-01"),
}
DECILES = 10


def landmark_rows(first: str, last: str, end: str) -> pd.DataFrame:
    dates = rp.monthly(first, last)
    p = rp.CACHE / f"landmarks_{dates[0]}_{dates[-1]}.parquet"
    if not p.exists():
        sv.landmarks(rp.DAILY, rp.DRIVES, dates, end).to_parquet(p)
    return pd.read_parquet(p)


def survival_risk(lm: pd.DataFrame, params: dict, beta: np.ndarray, L: int) -> np.ndarray:
    """The survival model's risk of failing within L days of the landmark, SMART state held at the landmark."""
    s, a = lm.model.to_numpy(), lm.age.to_numpy(float)
    H = (sv.weibull_cumhaz(params, s, a + L) - sv.weibull_cumhaz(params, s, a)) * np.exp(lm[sv.COVARIATES].to_numpy() @ beta)
    return 1 - np.exp(-H)


def known(lm: pd.DataFrame, params: dict, end: str, L: int) -> pd.DataFrame:
    """Rows of drive models the survival model covers, on landmarks with a full L days of follow-up before end."""
    keep = lm.model.isin(params) & (lm.landmark <= pd.Timestamp(end) - pd.Timedelta(L, "D"))
    return lm[keep].reset_index(drop=True)


def fit_recal(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(a, b) of logit P(y) = a + b logit p, unpenalized."""
    import statsmodels.api as sm
    x = logit(np.clip(p, 1e-9, 1 - 1e-9))
    f = sm.GLM(y.astype(float), sm.add_constant(x), family=sm.families.Binomial()).fit()
    return float(f.params[0]), float(f.params[1])


def recal(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return expit(a + b * logit(np.clip(p, 1e-9, 1 - 1e-9)))


def raw_threshold(q: float, a: float, b: float) -> float:
    """The p at which the recalibrated risk equals q."""
    return float(expit((logit(q) - a) / b))


def calibration(y: np.ndarray, p: np.ndarray, label: str) -> tuple[dict, pd.DataFrame]:
    """Observed over expected overall and by decile of p, and the calibration intercept and slope."""
    a, b = fit_recal(y, p)
    dec = pd.qcut(pd.Series(p).rank(method="first"), DECILES, labels=False).to_numpy()
    by = pd.DataFrame({"risk": label, "decile": np.arange(1, DECILES + 1),
                       "expected": np.bincount(dec, weights=p, minlength=DECILES),
                       "observed": np.bincount(dec, weights=y.astype(float), minlength=DECILES),
                       "n": np.bincount(dec, minlength=DECILES)})
    by["obs_exp"] = by.observed / by.expected
    return {"risk": label, "rows": int(len(y)), "failures": int(y.sum()), "expected": float(p.sum()),
            "obs_exp": float(y.sum() / p.sum()), "top_decile_obs_exp": float(by.obs_exp.iloc[-1]),
            "intercept": a, "slope": b}, by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 51")
    if ap.parse_args().figure:
        return figure()
    fd = fc.load_drives(rp.DRIVES)
    life = fc.fit_life_models(fc.as_of(fd, fc.day(rp.FREEZE)))
    slots = ps.build_slots(fd, rp.FREEZE)
    curves = ps.curves_from_life_models(life)
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)

    rows, picks, cal_rows, dec_rows, out = [], [], [], [], {}
    for design, (train, window, L) in rp.DESIGNS.items():
        beta, params, weib, fitted = rp.design_models(train)
        (first, last), train_end = rp.LANDMARK_FIT[design]
        tr = known(landmark_rows(first, last, train_end), params, train_end, L)
        p_tr = survival_risk(tr, params, beta, L)
        _, y_tr = sv.outcome(tr, L)
        a, b = fit_recal(y_tr, p_tr)
        print(f"{design}: recalibration on {len(tr):,} training drive-landmarks ({tr.landmark.min():%Y-%m} to "
              f"{tr.landmark.max():%Y-%m}, {int(y_tr.sum()):,} failures within {L} days, {p_tr.sum():,.0f} expected): "
              f"logit q = {a:.3f} + {b:.3f} logit p", flush=True)

        t0, t1 = TEST_LANDMARKS[design]
        te = known(landmark_rows(t0, t1, window[1]), params, window[1], L)
        p_te = survival_risk(te, params, beta, L)
        _, y_te = sv.outcome(te, L)
        q_te = recal(p_te, a, b)
        for lab, r in (("survival model", p_te), ("recalibrated", q_te)):
            c, by = calibration(y_te, r, lab)
            cal_rows.append({"design": design, "sample": "test", **c})
            dec_rows.append(by.assign(design=design))
            print(f"  test {lab}: obs/exp {c['obs_exp']:.2f}, top decile {c['top_decile_obs_exp']:.2f}, "
                  f"slope {c['slope']:.2f} ({len(te):,} drive-landmarks, {int(y_te.sum()):,} failures)", flush=True)
        c, _ = calibration(y_tr, recal(p_tr, a, b), "recalibrated")
        cal_rows.append({"design": design, "sample": "train", **c})

        pn = lt.p_new(new_curve, L)
        rules = {cr: lt.life_rule(cr, pn) for cr in rp.COST_RATIOS}
        mapped = {cr: raw_threshold(q, a, b) for cr, q in rules.items()}
        thresholds = sorted(set(mapped.values()))
        p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_recal.parquet"
        if not p.exists():
            sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, thresholds, L).to_parquet(p)
        al = pd.read_parquet(p)
        args = (al.event.to_numpy(bool), al.fd.to_numpy(), al.ld.to_numpy(), al.drive_days.to_numpy())
        rule = ps.params_from_alarms(*args, al.rule_first.to_numpy(float), L)
        mon = {t: ps.params_from_alarms(*args, al[f"risk_first_{k}"].to_numpy(float), L)
               for k, t in enumerate(thresholds)}
        for cr in rp.COST_RATIOS:
            ts = ps.t_star_table(life, cr)
            sim = lambda q, pol, label: rows.append(
                {"design": design, **rp.run(slots, curves, new_curve, ts, q, pol, label, cr)})
            sim(rule, "run to failure", "run to failure")
            sim(mon[mapped[cr]], "monitoring", "monitoring: survival model, recalibrated life rule")
            sim(mon[mapped[cr]], "age + monitoring", "age + monitoring: survival model, recalibrated life rule")
            picks.append({"design": design, "cost_ratio": cr, "life_rule_q": rules[cr],
                          **rp.describe(mon[mapped[cr]], "survival model, recalibrated", mapped[cr])})
        out[design] = {"link_d": L, "recalibration": {"a": a, "b": b, "train_drive_landmarks": int(len(tr)),
                                                       "train_failures": int(y_tr.sum()),
                                                       "train_landmarks": [f"{tr.landmark.min():%Y-%m-%d}",
                                                                           f"{tr.landmark.max():%Y-%m-%d}"]},
                       "test_landmarks": [t0, t1], "test_drive_landmarks": int(len(te)),
                       "new_drive_risk": pn, "life_rule_q": {str(k): v for k, v in rules.items()},
                       "raw_thresholds": {str(k): v for k, v in mapped.items()}}

    res = pd.DataFrame(rows)
    key = res.design + "|" + res.cost_ratio.astype(str)
    rtf = res[res.policy == "run to failure"].set_index(key[res.policy == "run to failure"])
    res["cost_vs_rtf"] = res.cost / key.map(rtf.cost)
    res["unplanned_vs_rtf"] = res.unplanned_failures / key.map(rtf.unplanned_failures)
    old = pd.read_csv(TABLES / "life_threshold_summary.csv")
    a_ = res[res.policy == "run to failure"].set_index(["design", "cost_ratio"]).cost.sort_index()
    assert np.allclose(a_, old[old.policy == "run to failure"].set_index(["design", "cost_ratio"]).cost.loc[a_.index])

    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / "recal_trigger_summary.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "recal_trigger_thresholds.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(TABLES / "recal_trigger_calibration.csv", index=False)
    pd.concat(dec_rows).to_csv(TABLES / "recal_trigger_deciles.csv", index=False)
    out |= {"freeze": rp.FREEZE, "horizon_y": rp.HORIZON_Y, "seeds": rp.SEEDS, "slots": int(len(slots)),
            "base_cost_ratio": rp.BASE_COST_RATIO, "cost_ratios": list(rp.COST_RATIOS)}
    Path("reports/recal_trigger.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    both = pd.concat([old[old.policy != "run to failure"], res[res.policy != "run to failure"]])
    print(both.pivot_table(index=["design", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())
    print(pd.DataFrame(picks)[["design", "cost_ratio", "life_rule_q", "threshold", "catch", "false_alarm_rate",
                               "lead_median_d"]].round(4).to_string(index=False))
    print(pd.DataFrame(cal_rows).round(3).to_string(index=False))
    figure()


def figure() -> None:
    """51: the survival model's risk recalibrated over the link, as a replacement trigger."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    res = pd.read_csv(TABLES / "recal_trigger_summary.csv")
    old = pd.read_csv(TABLES / "life_threshold_summary.csv")
    dec = pd.read_csv(TABLES / "recal_trigger_deciles.csv")
    picks = pd.read_csv(TABLES / "recal_trigger_thresholds.csv")
    lt_picks = pd.read_csv(TABLES / "life_threshold_thresholds.csv")
    info = json.loads(Path("reports/recal_trigger.json").read_text())
    main_d, alt_d = list(rp.DESIGNS)
    cr = np.array(rp.COST_RATIOS)
    RECAL = SERIES[3]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))

    # a: calibration by decile on the test landmarks
    ax = axes[0, 0]
    for d, ls, mk in ((main_d, "-", "o"), (alt_d, "--", "^")):
        for lab, color in (("survival model", SERIES[0]), ("recalibrated", RECAL)):
            g = dec[(dec.design == d) & (dec.risk == lab)]
            ax.plot(g.decile, g.obs_exp, ls, marker=mk, ms=5, lw=2, color=color,
                    label=f"{'survival model' if lab == 'survival model' else 'recalibrated'}, {d.split(',')[0]}")
    ax.axhline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_yscale("log")
    from matplotlib.ticker import NullFormatter
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.3, 0.5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"])
    ax.set_ylim(0.28, 6.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Risk decile (1 = lowest risk of failing within the link)")
    ax.set_ylabel("Observed ÷ expected failures within the link")
    ax.set_title("Calibration on test landmarks the fit never saw", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    # b, c: cost against the cost ratio
    lines = [(old, "monitoring: SMART rule", "SMART rule", SERIES[1], "-", "s"),
             (old, "monitoring: landmark Cox, life rule", "life rule, landmark Cox", SERIES[2], "-", "D"),
             (old, "monitoring: survival model, life rule", "life rule, survival model", SERIES[0], "-", "^"),
             (res, "monitoring: survival model, recalibrated life rule", "life rule, survival model recalibrated",
              RECAL, "-", "o"),
             (old, "monitoring: survival model, best in hindsight", "survival model, best threshold in hindsight",
              SERIES[0], ":", None)]
    for ax, d in ((axes[0, 1], main_d), (axes[1, 0], alt_d)):
        for tab, pol, label, color, ls, mk in lines:
            g = tab[(tab.design == d) & (tab.policy == pol)].sort_values("cost_ratio")
            ax.plot(g.cost_ratio, 100 * g.cost_vs_rtf, ls, color=color, marker=mk, ms=5, lw=2.4 if color == RECAL else 2,
                    label=label)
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
    axes[0, 1].legend(fontsize=7.5, loc="upper right")

    # d: the threshold on the survival model's own risk
    ax = axes[1, 1]
    for d, ls, mk in ((main_d, "-", "o"), (alt_d, "--", "^")):
        q = info[d]["life_rule_q"]
        ax.plot(cr, [q[str(c)] for c in cr], ls, color=TEXT_2, lw=1.5, label=f"life rule, uncorrected, {d.split(',')[0]}")
        g = picks[picks.design == d].sort_values("cost_ratio")
        ax.plot(g.cost_ratio, g.threshold, ls, marker=mk, ms=6, lw=2, color=RECAL,
                label=f"life rule after recalibration, {d.split(',')[0]}")
        h = lt_picks[(lt_picks.design == d) & (lt_picks.alarm == "survival") & (lt_picks.pick == "best in hindsight")]
        h = h.sort_values("cost_ratio")
        ax.plot(h.cost_ratio, h.threshold, mk, color=SERIES[0], ms=8, mfc="none", mew=1.6,
                label=f"best in hindsight, {d.split(',')[0]}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, list(rp.COST_RATIOS))
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_ylim(0.04, 1.2)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("Threshold on the survival model's risk within the link")
    ax.set_title("Where the recalibrated rule puts the threshold", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "51_recalibrated_trigger")


if __name__ == "__main__":
    main()

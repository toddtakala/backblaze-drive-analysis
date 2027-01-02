"""Does a model that reads each drive's daily history beat the one-day model?

    conda activate bbrel-dl
    PYTHONPATH=src python scripts/sequence_study.py --data data/sequences/y2025 --year 2025
    PYTHONPATH=src python scripts/sequence_study.py --data data/sequences/y2025 --year 2025 --rescore   # no training
    PYTHONPATH=src python scripts/sequence_study.py --year 2025 --figure        # redraw figure 45 from the json only
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/sequence_study.py --year 2025 --figure

Needs the sequences from bbrel.sequences.build for the year's train and test windows. Trains a GRU and a small
transformer on the same rows the logistic model uses, at 30 and 90 days of history, and scores everything on the
test year at fleet prevalence: PR-AUC with a paired bootstrap by drive against the logistic model, the same
without failure-day rows, drive models the training window never saw, and which failing drives each model alone
flags. Writes reports/tables/sequence_<year>_*.csv and reports/sequence_<year>.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

from bbrel import predict, seqmodel
from bbrel import service_model as sm

TABLES = Path("reports/tables")
NEG_RATE = predict.NEG_RATE_YEARLY
REPS = 200


def label(name: str) -> str:
    kind, L = name.rsplit("_", 1)
    return {"gru": "GRU", "transformer": "Transformer"}.get(kind, kind) + f", {L[:-1]} days"


def figure(year: int) -> None:
    """45: does reading the drive's history beat the one-day model?"""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, SURFACE, TEXT_2, save, setup
    setup()
    r = json.loads(Path(f"reports/sequence_{year}.json").read_text())
    res = {d["model"]: d for d in r["results"]}
    nets = [d["model"] for d in r["overlap"]]
    names = ["logistic"] + nets
    ticks = ["Logistic\n(one day)"] + [label(n).replace(", ", "\n") for n in nets]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    x = np.arange(len(names))

    # a: PR-AUC with drive-bootstrap intervals, with and without failure-day rows
    for k, (key, boot, color, name) in enumerate((("pr_auc", "bootstrap", SERIES[0], "all test rows"),
                                                  ("pr_auc_without_failure_day", "bootstrap_without_failure_day",
                                                   SERIES[1], "without failure-day rows"))):
        v = np.array([res[n][key] for n in names])
        ci = np.array([r[boot][n] for n in names])
        a1.errorbar(x + (k - 0.5) * 0.24, 100 * v, yerr=100 * np.abs(ci.T - v), fmt="o", color=color, ms=6,
                    capsize=3, label=name)
    rule = res["smart_rule"]["pr_auc"]
    a1.axhline(100 * rule, color=NEUTRAL, ls=":", lw=1.2)
    a1.text(-0.45, 100 * rule, "SMART rule", color=TEXT_2, fontsize=8, ha="left", va="bottom")
    a1.set_xticks(x, ticks, fontsize=8.5)
    a1.set_ylim(0, None)
    a1.set_xlim(-0.6, len(names) - 0.4)
    a1.set_ylabel("PR-AUC (%), 95% interval by drive")
    a1.set_title(f"Ranking drive-days, test year {year}–{str(year + 1)[2:]}", fontsize=10)
    a1.legend(fontsize=8, loc="lower right", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1)

    # b: paired difference from the logistic model
    xs = np.arange(len(nets))
    for k, (key, boot, color) in enumerate((("pr_auc", "bootstrap", SERIES[0]),
                                            ("pr_auc_without_failure_day", "bootstrap_without_failure_day", SERIES[1]))):
        d = np.array([res[n][key] - res["logistic"][key] for n in nets])
        ci = np.array([r[boot][f"{n}_minus_logistic"] for n in nets])
        a2.errorbar(xs + (k - 0.5) * 0.24, 100 * d, yerr=100 * np.abs(ci.T - d), fmt="s", color=color, ms=6,
                    capsize=3, label="all test rows" if k == 0 else "without failure-day rows")
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi + 0.25 * (hi - lo))
    a2.legend(fontsize=8, loc="upper right")
    a2.axhline(0, color=TEXT_2, lw=1)
    a2.set_xticks(xs, [label(n).replace(", ", "\n") for n in nets], fontsize=8.5)
    a2.set_ylabel("PR-AUC minus the logistic model's (points)")
    a2.set_xlim(-0.6, len(nets) - 0.4)
    a2.set_title("Paired difference from the logistic model", fontsize=10)

    # c: failing drives flagged before they failed, at each model's own alarm threshold
    ov = pd.DataFrame(r["overlap"]).set_index("model").loc[nets]
    tot = ov.sum(axis=1)
    bottom = np.zeros(len(nets))
    for col, color, name in (("both", SERIES[0], "both"), ("sequence_only", SERIES[1], "sequence model only"),
                             ("logistic_only", SERIES[2], "logistic only"), ("neither", NEUTRAL, "neither")):
        share = (100 * ov[col] / tot).to_numpy()
        a3.bar(xs, share, 0.55, bottom=bottom, color=color, label=name)
        for i, sh in enumerate(share):
            if sh >= 5:
                a3.text(i, bottom[i] + sh / 2, f"{sh:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bottom += share
    a3.set_xticks(xs, [label(n).replace(", ", "\n") for n in nets], fontsize=8.5)
    a3.set_ylim(0, 100)
    a3.set_xlim(-0.6, len(nets) - 0.4)
    a3.set_ylabel(f"% of {int(tot.iloc[0]):,} drives that failed")
    a3.set_title("Which failing drives each model flags in time", fontsize=10)
    a3.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False)
    for ax in (a1, a2, a3):
        ax.grid(False, axis="x")
        ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "45_sequence_model")


def ap(y, s, w):
    return float(average_precision_score(y, s, sample_weight=w))


def paired_bootstrap(serial, y, w, scores: dict, ref: str, reps: int = REPS, seed: int = 0) -> dict:
    """PR-AUC intervals for each model and for its difference from `ref`, resampling drives."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(serial)
    groups = pd.Series(np.arange(len(y))).groupby(codes).apply(np.asarray).to_numpy()
    draws = {k: [] for k in scores} | {f"{k}_minus_{ref}": [] for k in scores if k != ref}
    for _ in range(reps):
        i = np.concatenate(groups[rng.integers(0, len(uniq), len(uniq))])
        if not y[i].any():
            continue
        a = {k: ap(y[i], s[i], w[i]) for k, s in scores.items()}
        for k in scores:
            draws[k].append(a[k])
            if k != ref:
                draws[f"{k}_minus_{ref}"].append(a[k] - a[ref])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def caught_drives(te: pd.DataFrame, score: np.ndarray, threshold: float) -> pd.Series:
    """Failing drives flagged on at least one test row before their failure day."""
    lead = (pd.to_datetime(te.fail_date) - pd.to_datetime(te.date)).dt.days
    pre = te.label.to_numpy(bool) & (lead > 0).to_numpy()
    return pd.Series(score[pre] >= threshold, index=te.serial_number[pre]).groupby(level=0).max()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path)
    p.add_argument("--figure", action="store_true", help="only redraw figure 45 from reports/sequence_<year>.json")
    p.add_argument("--rescore", action="store_true", help="rerun the evaluation from --data/test_scores.parquet")
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--models", nargs="+", default=["gru", "transformer"])
    p.add_argument("--lengths", nargs="+", type=int, default=[30, 90])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--neg-frac", type=float, default=0.25, help="share of negatives in each epoch")
    p.add_argument("--no-figure", action="store_true", help="don't redraw figure 45 (it shows one year)")
    p.add_argument("--tag", default="", help="suffix for this run's output files (sequence_<year>_<tag>), "
                   "so a variant leaves the published year in place; no figure is drawn for a tagged run")
    a = p.parse_args()
    if a.figure:
        return figure(a.year)
    if a.rescore:
        return rescore(a.data, a.year, a.tag, not a.no_figure)
    torch.set_num_threads(a.threads)

    s = pd.read_parquet(a.data / "samples.parquet")
    t0 = time.time()
    X = np.load(a.data / "X.npy")                                     # into memory: random batches from disk are slow
    print(f"loaded {X.shape} in {time.time() - t0:.0f}s", flush=True)
    day = pd.to_datetime(s.date).to_numpy("datetime64[D]")
    y0 = np.datetime64(f"{a.year}-10-01")
    tr_end = y0 - np.timedelta64(predict.GAP_DAYS, "D")
    val_start = tr_end - np.timedelta64(predict.SEL_DAYS - 1, "D")
    train = np.flatnonzero(day <= tr_end)
    fit_idx = np.flatnonzero(day <= val_start - np.timedelta64(predict.GAP_DAYS, "D"))
    val_idx = np.flatnonzero((day >= val_start) & (day <= tr_end))
    test = np.flatnonzero(day >= y0)
    y, w = s.label.to_numpy(bool), s.weight.to_numpy(float)
    S = seqmodel.static_features(s.manufacturer, s.capacity_tb)
    tr, te = s.iloc[train], s.iloc[test].reset_index(drop=True)
    print(f"train {len(train):,} (fit {len(fit_idx):,}, validation {len(val_idx):,}), test {len(test):,}", flush=True)

    # the logistic model on the same rows: must reproduce the published number
    lm = sm.fit(tr)
    scores = {"logistic": sm.score(lm, te)}
    thresholds = {"logistic": lm["alarm"]["threshold"]}
    scores["smart_rule"] = sm.rule_flag(te).astype(float)
    thresholds["smart_rule"] = 0.5
    curves = {}
    mean, std = seqmodel.channel_stats(X, fit_idx, len(predict.SMART))
    for kind in a.models:
        for L in a.lengths:
            name = f"{kind}_{L}d"
            torch.manual_seed(0)
            norm = seqmodel.Norm(mean, std)
            net = (seqmodel.GRUNet(X.shape[2], S.shape[1], norm) if kind == "gru"
                   else seqmodel.TransformerNet(X.shape[2], S.shape[1], norm, L))
            t0 = time.time()
            print(f"{name}: training", flush=True)
            net, curve = seqmodel.fit(net, X, S, y, w, fit_idx, val_idx, L, epochs=a.epochs,
                                      neg_frac=a.neg_frac)
            curves[name] = curve
            prob = seqmodel.to_probability(seqmodel.logits(net, X, S, test, L), NEG_RATE * a.neg_frac)
            scores[name] = prob
            # alarm threshold from training data only, as the logistic model's: last SEL_DAYS days, healthy rows
            vp = seqmodel.to_probability(seqmodel.logits(net, X, S, val_idx, L), NEG_RATE * a.neg_frac)
            healthy = ~y[val_idx]
            thresholds[name] = float(sm._weighted_quantile(vp[healthy], w[val_idx][healthy], sm.ALARM_QUANTILE))
            torch.save(net.state_dict(), a.data / f"{name}{'_' + a.tag if a.tag else ''}.pt")
            print(f"{name}: test PR-AUC {ap(y[test], prob, w[test]):.4f} in {time.time() - t0:.0f}s", flush=True)

    pd.DataFrame({"serial_number": te.serial_number, "date": te.date, "label": y[test], "weight": w[test],
                  **{k: v for k, v in scores.items()}}).to_parquet(a.data / scores_file(a.tag))
    run = {"year": a.year, "train": [str(day[train].min()), str(tr_end)], "test": [str(y0), str(day[test].max())],
           "samples": {"train": int(len(train)), "fit": int(len(fit_idx)), "validation": int(len(val_idx)),
                       "test": int(len(test))},
           "thresholds": thresholds, "validation_curves": curves, "epochs": a.epochs, "neg_frac": a.neg_frac,
           "tag": a.tag}
    evaluate(run, te, scores, set(tr.model), draw=not a.no_figure)


def stem(year: int, tag: str = "") -> str:
    return f"sequence_{year}_{tag}" if tag else f"sequence_{year}"


def scores_file(tag: str = "") -> str:
    return f"test_scores_{tag}.parquet" if tag else "test_scores.parquet"


def rescore(data: Path, year: int, tag: str = "", draw: bool = True) -> None:
    """Rerun the evaluation from the saved test scores and thresholds, without retraining."""
    run = json.loads(Path(f"reports/{stem(year, tag)}.json").read_text())
    s = pd.read_parquet(data / "samples.parquet")
    day = pd.to_datetime(s.date)
    te = s[day >= pd.Timestamp(run["test"][0])].reset_index(drop=True)
    tr = s[day <= pd.Timestamp(run["train"][1])]
    t = pd.read_parquet(data / scores_file(tag))
    assert (t.serial_number.to_numpy() == te.serial_number.to_numpy()).all()
    if "thresholds" not in run:                                   # written before thresholds had their own key
        run["thresholds"] = {d["model"]: d["threshold"] for d in run["results"]}
    keep = ["year", "train", "test", "samples", "thresholds", "validation_curves", "epochs", "neg_frac"]
    run["tag"] = tag
    evaluate({k: run[k] for k in keep + ["tag"]}, te, {k: t[k].to_numpy() for k in run["thresholds"]}, set(tr.model), draw)


def evaluate(run: dict, te: pd.DataFrame, scores: dict, seen: set, draw: bool = True) -> None:
    """Score every model on the test rows; write the tables, the json and figure 45."""
    year, thresholds, tag = run["year"], run["thresholds"], run.get("tag", "")
    yt, wt = te.label.to_numpy(bool), te.weight.to_numpy(float)
    lead = (pd.to_datetime(te.fail_date) - pd.to_datetime(te.date)).dt.days.to_numpy()
    future = ~(yt & (lead == 0))
    unseen = ~te.model.isin(seen).to_numpy()
    rows = []
    for k, sc in scores.items():
        r = {"model": k, "pr_auc": ap(yt, sc, wt), "roc_auc": float(roc_auc_score(yt, sc, sample_weight=wt)),
             "pr_auc_without_failure_day": ap(yt[future], sc[future], wt[future])}
        if unseen.any() and yt[unseen].any():
            r["pr_auc_unseen_models"] = ap(yt[unseen], sc[unseen], wt[unseen])
        th = thresholds[k]
        c = caught_drives(te, sc, th)
        f, yf, wf = sc[future] >= th, yt[future], wt[future]
        r |= {"threshold": th, "flag_rate": float(wt[sc >= th].sum() / wt.sum()),
              "drives_caught_before_failure": float(c.mean()),
              # at the alarm threshold, failure-day rows left out
              "alarm_precision_without_failure_day": float(wf[f & yf].sum() / wf[f].sum()),
              "alarm_recall_without_failure_day": float(f[yf].mean())}
        rows.append(r)
    res = pd.DataFrame(rows)
    nets = [k for k in scores if k not in ("logistic", "smart_rule")]
    boot = paired_bootstrap(te.serial_number.to_numpy(), yt, wt, {k: scores[k] for k in ["logistic"] + nets}, "logistic")
    boot_f = paired_bootstrap(te.serial_number.to_numpy()[future], yt[future], wt[future],
                              {k: scores[k][future] for k in ["logistic"] + nets}, "logistic", seed=1)

    # which failing drives each model alone flags, against the logistic model; McNemar's exact test on the discordant
    c_log = caught_drives(te, scores["logistic"], thresholds["logistic"])
    overlap = []
    for k in nets:
        c = caught_drives(te, scores[k], thresholds[k]).reindex(c_log.index)
        so, lo = int((c & ~c_log).sum()), int((~c & c_log).sum())
        overlap.append({"model": k, "both": int((c & c_log).sum()), "sequence_only": so, "logistic_only": lo,
                        "neither": int((~c & ~c_log).sum()), "mcnemar_p": float(binomtest(so, so + lo).pvalue)})
    run["samples"] |= {"test_positives": int(yt.sum()), "test_failure_day_rows": int((~future).sum()),
                       "test_unseen_model_rows": int(unseen.sum()), "test_unseen_model_positives": int(yt[unseen].sum())}
    out = run | {"results": res.to_dict("records"), "bootstrap": boot, "bootstrap_without_failure_day": boot_f,
                 "overlap": overlap}
    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / f"{stem(year, tag)}_results.csv", index=False)
    pd.DataFrame(overlap).to_csv(TABLES / f"{stem(year, tag)}_overlap.csv", index=False)
    Path(f"reports/{stem(year, tag)}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(res.round(4).to_string(index=False))
    print(json.dumps({"bootstrap": boot, "bootstrap_without_failure_day": boot_f, "overlap": overlap}, indent=1))
    if draw and not tag:
        figure(year)


if __name__ == "__main__":
    main()

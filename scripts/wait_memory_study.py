"""The option to wait with memory, on the better ranking, and across link lengths.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/wait_memory_study.py
    PYTHONPATH=src python scripts/wait_memory_study.py --calibration  # is each risk calibrated on the test window?
    PYTHONPATH=src python scripts/wait_memory_study.py --drift        # the chain rebuilt on the test window
    PYTHONPATH=src python scripts/wait_memory_study.py --figure       # redraw figure 61 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/wait_memory_study.py --figure

Follow-up to wait_option_study.py (docs/life-threshold.md). There, the option to wait, solved on a month-to-month
chain of the landmark Cox risk, matched the best threshold in hindsight with a 90-day link and overshot with a
365-day link, and the chain was shown to forget: a drive's past risk matters beyond its current risk bin. Three
questions, one machinery:

    memory     the chain's state becomes (risk bin, memory band), the band being the drive's highest risk on the
               previous six monthly landmarks. Band edges sit at the 98th, 99.5th and 99.9th percentiles of the
               training risk, so they mean the same at every link. The stopping problem is solved on the larger
               chain, and gives one threshold per band. In the alarm, the band comes from the drive's highest daily
               risk over the previous 182 days (survival.first_alarms, memory).
    ranking    the same, on the survival model's risk recalibrated over the link (recalibrated_trigger_study.py),
               which ranks drives better than the landmark Cox model; thresholds on the recalibrated risk map back
               onto the model's own.
    link       the simulation credits an alarm with a failure within the link L. The two designs differ in both
               the test period and L; here L = 30, 90, 180 and 365 days on the 3-year test window (Oct 2022 - Sep
               2025), and 30 and 90 days on the 1-year window (Oct 2025 - Sep 2026), so the two can be told apart.

Each (window, L) gets its own landmark Cox model on an L-day window and its own recalibration, both fitted on the
design's training landmarks, and one daily pass for every alarm. Policies, each through policy_sim.simulate as in
life_threshold_study.py (same slots, 5 years, 3 seeds): the SMART rule; on each risk the life rule, the option to
wait, the option to wait with memory, and the best single threshold in hindsight.

Writes reports/tables/wait_memory_*.csv and reports/wait_memory.json; caches alarm days in data/survival/.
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
import recalibrated_trigger_study as rt  # noqa: E402
import risk_policy_study as rp  # noqa: E402
import wait_option_study as wo  # noqa: E402

from bbrel import forecast as fc  # noqa: E402
from bbrel import landmark as lmk  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import survival as sv  # noqa: E402

TABLES = rp.TABLES
MAIN, ALT = list(rp.DESIGNS)
RUNS = [(MAIN, 30), (MAIN, 90), (MAIN, 180), (MAIN, 365), (ALT, 30), (ALT, 90)]   # (design's window, link days)
MEM_LANDMARKS = 6           # memory: the previous six monthly landmarks
MEM_DAYS = 182              # the same in the daily alarm
MEM_PCT = (98, 99.5, 99.9)  # memory band edges, percentiles of the training risk
PRIOR = 100                 # pseudo-rows pulling a sparse (bin, band) cell toward its bin pooled over bands
RISKS = {"landmark": ("risk_lmk", "past_lmk", "lmk_first", "landmark Cox"),
         "recal": ("risk", "past_risk", "risk_first", "survival model, recalibrated")}


def chain_rows(lm: pd.DataFrame, risk: np.ndarray) -> pd.DataFrame:
    """wait_option_study.chain_rows for any risk on the landmark rows, with each row's memory: the highest risk on
    the drive's previous MEM_LANDMARKS landmarks (0 for none), and the next landmark's."""
    fail_off, exit_off = lmk.offsets(lm)
    out = pd.DataFrame({"serial_number": lm.serial_number, "landmark": lm.landmark, "age": lm.age, "risk": risk,
                        "fail_off": fail_off, "exit_off": exit_off})
    out = out[np.isfinite(out.risk)].sort_values(["serial_number", "landmark"]).reset_index(drop=True)
    g = out.groupby("serial_number")
    nxt = g.landmark.shift(-1)
    gap = (nxt - out.landmark).dt.days
    ok = gap.between(27, 32)
    out["next_risk"] = g.risk.shift(-1).where(ok)
    out["past"] = g.risk.transform(lambda x: x.shift(1).rolling(MEM_LANDMARKS, min_periods=1).max()).fillna(0.0)
    out["next_past"] = out.groupby("serial_number").past.shift(-1).where(ok)
    step = (out.landmark + pd.DateOffset(months=1) - out.landmark).dt.days
    out["fails"] = out.fail_off <= step
    out = out[out.landmark < out.landmark.max()]
    return out.reset_index(drop=True)


def build_memory_chain(rows: pd.DataFrame, edges: np.ndarray, bands: np.ndarray) -> dict:
    """The chain on (risk bin, memory band), state = bin * M + band. A cell's monthly failure chance and its
    transitions are its own counts plus PRIOR pseudo-rows of its bin pooled over bands."""
    K, M = len(edges) - 1, len(bands) + 1
    bin_of = lambda r: np.clip(np.searchsorted(edges, r, side="right") - 1, 0, K - 1)
    band_of = lambda p: np.searchsorted(bands, p, side="right")
    b, m = bin_of(rows.risk.to_numpy()), band_of(rows.past.to_numpy())
    s = b * M + m
    S = K * M
    fails = rows.fails.to_numpy()
    seen = fails | rows.next_risk.notna().to_numpy()
    stay = ~fails & rows.next_risk.notna().to_numpy()
    s2 = bin_of(rows.next_risk.to_numpy()[stay]) * M + band_of(rows.next_past.to_numpy()[stay])
    f_cell, n_cell = np.bincount(s[fails], minlength=S), np.bincount(s[seen], minlength=S)
    C = np.zeros((S, S))
    np.add.at(C, (s[stay], s2), 1)
    f_bin, n_bin = np.bincount(b[fails], minlength=K), np.bincount(b[seen], minlength=K)
    C_bin = np.zeros((K, S))
    np.add.at(C_bin, (b[stay], s2), 1)
    pool_fail = f_bin / np.maximum(n_bin, 1)
    pool_T = C_bin / np.maximum(C_bin.sum(1, keepdims=True), 1)
    bb = np.repeat(np.arange(K), M)
    fail = (f_cell + PRIOR * pool_fail[bb]) / (n_cell + PRIOR)
    T = (C + PRIOR * pool_T[bb]) / (C.sum(1, keepdims=True) + PRIOR)
    T = T / np.maximum(T.sum(1, keepdims=True), 1e-300)
    new = rows.age.to_numpy() < wo.NEW_AGE_D
    pi0 = np.bincount(s[new], minlength=S).astype(float)
    pi0 /= pi0.sum()
    mean_bin = np.bincount(b, weights=rows.risk.to_numpy(), minlength=K) / np.maximum(np.bincount(b, minlength=K), 1)
    return {"fail": fail, "T": T, "pi0": pi0, "n": n_cell, "mean_risk": mean_bin[bb], "bin": bb,
            "band": np.tile(np.arange(M), K), "K": K, "M": M, "n_bin": np.bincount(b, minlength=K)}


def band_thresholds(ch: dict, wdiff: np.ndarray) -> tuple[list[float], bool]:
    """One threshold per memory band: where swapping starts to beat waiting along the band's bins."""
    out, mono = [], True
    for m in range(ch["M"]):
        idx = np.flatnonzero((ch["band"] == m) & (ch["n_bin"][ch["bin"]] > 0))
        sub = {"mean_risk": ch["mean_risk"][idx], "n": np.maximum(ch["n"][idx], 1)}
        d = wdiff[idx]
        mono &= bool(np.all(np.diff((d > 0).astype(int)) >= 0))
        out.append(wo.crossing(sub, d))
    return out, mono


def rule_sql(risk_col: str, past_col: str, bands_raw: list[float], ts_raw: list[float]) -> str:
    """risk >= the threshold of the drive's memory band, on the model's own risk scale (NaN: never)."""
    t = [2.0 if not np.isfinite(x) else float(x) for x in ts_raw]
    case = " ".join(f"WHEN {past_col} >= {float(e)!r} THEN {x!r}" for e, x in zip(bands_raw[::-1], t[:0:-1]))
    return f"{risk_col} >= CASE {case} ELSE {t[0]!r} END"


def solve_run(design: str, L: int, models: dict, new_curve: np.ndarray) -> dict:
    """Chains, thresholds and alarm rules for one (window, link)."""
    beta, params, weib = models[design]
    pn = lt.p_new(new_curve, L)
    months = int(round(L / wo.MONTH_D))
    (first, last), train_end = rp.LANDMARK_FIT[design]
    lm_all = rt.landmark_rows(first, last, train_end)
    lm_model = rp.fit_landmark(design, weib, w=L)
    fit_info = lm_model.pop("fit")
    # the recalibration of the survival model's L-day risk, as in recalibrated_trigger_study.py
    tr = rt.known(lm_all, params, train_end, L)
    _, y_tr = sv.outcome(tr, L)
    a, b = rt.fit_recal(y_tr, rt.survival_risk(tr, params, beta, L))
    out = {"design": design, "link_d": L, "months": months, "new_drive_risk": pn, "recal": {"a": a, "b": b},
           "landmark_fit": fit_info, "lm_model": lm_model, "risks": {}}
    for name in RISKS:
        if name == "landmark":
            lm = lm_all[lm_all.model.isin(weib)].reset_index(drop=True)
            X = lmk.features(lm, weib, L)[lmk.FEATURES].to_numpy()
            r = 1 - np.exp(-lm_model["H0"] * np.exp(X @ np.asarray(lm_model["gamma"])))
            to_raw = lambda q: q
        else:
            lm = lm_all[lm_all.model.isin(params)].reset_index(drop=True)
            r = rt.recal(rt.survival_risk(lm, params, beta, L), a, b)
            to_raw = lambda q, a=a, b=b: rt.raw_threshold(q, a, b) if np.isfinite(q) and 0 < q < 1 else q
        rows = chain_rows(lm, r)
        edges = wo.make_bins(rows.risk.to_numpy())
        ch1 = wo.build_chain(rows, edges)
        own1 = wo.chain_risk_over(ch1, months)
        bands = np.percentile(rows.risk.to_numpy(), MEM_PCT)
        ch2 = build_memory_chain(rows, edges, bands)
        own2 = wo.chain_risk_over(ch2, months)
        info = {"drive_landmarks": int(len(rows)), "failures_in_month": int(rows.fails.sum()), "bins": len(edges) - 1,
                "bands": bands.tolist(), "bands_raw": [float(to_raw(x)) for x in bands],
                "chain_over_model_risk": float((ch1["n"] * own1).sum() / (ch1["n"] * ch1["mean_risk"]).sum()),
                "band_shares": (np.bincount(ch2["band"], weights=ch2["n"], minlength=ch2["M"]) / ch2["n"].sum()).tolist(),
                "by_cost_ratio": {}}
        for c in rp.COST_RATIOS:
            t_life = lt.life_rule(c, pn)
            _, w1 = wo.solve_stop(ch1, c, own1, pn)
            t_wait = wo.crossing(ch1, w1)
            _, w2 = wo.solve_stop(ch2, c, own2, pn)
            t_mem, mono = band_thresholds(ch2, w2)
            info["by_cost_ratio"][c] = {
                "life": t_life, "wait": t_wait, "memory": t_mem, "memory_monotone": mono,
                "wait_monotone": bool(np.all(np.diff((w1 > 0)[ch1["n"] > 0].astype(int)) >= 0)),
                "life_raw": to_raw(t_life), "wait_raw": to_raw(t_wait), "memory_raw": [to_raw(x) for x in t_mem]}
        out["risks"][name] = info
        print(f"{design.split(',')[0]}, {L}-day link, {name}: {len(rows):,} drive-landmarks, bands {np.round(bands, 4)} "
              f"(shares {np.round(info['band_shares'], 4)})", flush=True)
        for c, v in info["by_cost_ratio"].items():
            print(f"  {c}:1 life {v['life']:.3f}  wait {v['wait']:.3f}  memory by band "
                  f"{np.round(v['memory'], 3)} (monotone {v['memory_monotone']})", flush=True)
    return out


def alarms(run: dict, models: dict) -> tuple[pd.DataFrame, list[float], dict]:
    design, L = run["design"], run["link_d"]
    beta, params, weib = models[design]
    window = rp.DESIGNS[design][1]
    ths = set(lt.GRID)
    rules = {}
    for name, info in run["risks"].items():
        rc, pc = RISKS[name][:2]
        for c, v in info["by_cost_ratio"].items():
            ths |= {x for x in (v["life_raw"], v["wait_raw"]) if np.isfinite(x)}
            rules[f"{name}_{c}"] = rule_sql(rc, pc, info["bands_raw"], v["memory_raw"])
    ths = sorted(ths)
    p = rp.CACHE / f"alarms_{window[0]}_{window[1]}_{L}d_memory.parquet"
    spec = {"thresholds": ths, "rules": rules, "gamma": [float(g) for g in run["lm_model"]["gamma"]],
            "H0": run["lm_model"]["H0"]}
    meta = Path(str(p) + ".json")
    if p.exists() and json.loads(meta.read_text()) != spec:
        p.unlink()
    if not p.exists():
        sv.first_alarms(rp.DAILY, rp.DRIVES, params, beta, *window, ths, L, landmark=run["lm_model"],
                        memory={"days": MEM_DAYS, "rules": rules}).to_parquet(p)
        meta.write_text(json.dumps(spec))
    return pd.read_parquet(p), ths, rules


CAL_BANDS = [0, 0.01, 0.03, 0.1, 0.3, 1.0]   # risk bands for the calibration check
TEST_LANDMARKS = {MAIN: ("2022-10-01", "2025-06-01"), ALT: ("2025-10-01", "2026-06-01")}


def calibration() -> None:
    """Is each risk calibrated on the test window? Observed over expected failures within the link, on the
    window's monthly landmarks with a full link of follow-up, overall and by risk band (wait_memory_calibration.csv).
    The same models and recalibrations as the study."""
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    models = {d: rp.design_models(t)[:3] for d, (t, _, _) in rp.DESIGNS.items()}
    rows = []
    for design, L in RUNS:
        beta, params, weib = models[design]
        (first, last), train_end = rp.LANDMARK_FIT[design]
        m = rp.fit_landmark(design, weib, w=L)
        m.pop("fit")
        tr = rt.known(rt.landmark_rows(first, last, train_end), params, train_end, L)
        _, y_tr = sv.outcome(tr, L)
        a, b = rt.fit_recal(y_tr, rt.survival_risk(tr, params, beta, L))
        window_end = rp.DESIGNS[design][1][1]
        te = rt.known(rt.landmark_rows(*TEST_LANDMARKS[design], window_end), params, window_end, L)
        te = te[te.model.isin(weib)].reset_index(drop=True)
        _, y = sv.outcome(te, L)
        X = lmk.features(te, weib, L)[lmk.FEATURES].to_numpy()
        risks = {"landmark": 1 - np.exp(-m["H0"] * np.exp(X @ np.asarray(m["gamma"]))),
                 "recal": rt.recal(rt.survival_risk(te, params, beta, L), a, b)}
        for name, r in risks.items():
            band = np.clip(np.searchsorted(CAL_BANDS, r, side="right") - 1, 0, len(CAL_BANDS) - 2)
            for k in [-1] + list(range(len(CAL_BANDS) - 1)):
                sel = np.ones(len(r), bool) if k < 0 else band == k
                rows.append({"design": design, "link_d": L, "risk": name,
                             "band": "all" if k < 0 else f"{CAL_BANDS[k]}-{CAL_BANDS[k + 1]}",
                             "drive_landmarks": int(sel.sum()), "failures": int(y[sel].sum()),
                             "expected": float(r[sel].sum()), "obs_exp": float(y[sel].sum() / max(r[sel].sum(), 1e-9))})
        print(pd.DataFrame(rows[-2 * len(CAL_BANDS):]).round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "wait_memory_calibration.csv", index=False)


def drift() -> None:
    """Has the way risk moves changed? The option to wait from a chain built on the test window's own landmarks
    (in hindsight), against the chain from the training landmarks the study uses; same models
    (wait_memory_drift.csv)."""
    hz = pd.read_csv(TABLES / "warranty_afr_by_age_year.csv")
    new_curve = ps.cumhaz_piecewise(hz[hz.age_y < rp.NEW_DRIVE_MAX_AGE].afr.to_numpy() / 100)
    models = {d: rp.design_models(t)[:3] for d, (t, _, _) in rp.DESIGNS.items()}
    rows = []
    for design, L in RUNS:
        beta, params, weib = models[design]
        pn = lt.p_new(new_curve, L)
        months = int(round(L / wo.MONTH_D))
        (first, last), train_end = rp.LANDMARK_FIT[design]
        m = rp.fit_landmark(design, weib, w=L)
        m.pop("fit")
        window_end = rp.DESIGNS[design][1][1]
        for sample, lm in (("training", rt.landmark_rows(first, last, train_end)),
                           ("test window", rt.landmark_rows(*TEST_LANDMARKS[design], window_end))):
            lm = lm[lm.model.isin(weib)].reset_index(drop=True)
            X = lmk.features(lm, weib, L)[lmk.FEATURES].to_numpy()
            r = chain_rows(lm, 1 - np.exp(-m["H0"] * np.exp(X @ np.asarray(m["gamma"]))))
            ch = wo.build_chain(r, wo.make_bins(r.risk.to_numpy()))
            own = wo.chain_risk_over(ch, months)
            hi = r.risk >= 0.1
            seen = r.fails | r.next_risk.notna()
            row = {"design": design, "link_d": L, "sample": sample, "drive_landmarks": int(len(r)),
                   "fail_month_above_0.1": float(r.fails[hi & seen].mean()),
                   "still_above_0.1_next_month": float((r.next_risk[hi & r.next_risk.notna()] >= 0.1).mean()),
                   "chain_over_model_risk": float((ch["n"] * own).sum() / (ch["n"] * ch["mean_risk"]).sum())}
            for c in rp.COST_RATIOS:
                _, w = wo.solve_stop(ch, c, own, pn)
                row[f"wait_{c}"] = wo.crossing(ch, w)
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "wait_memory_drift.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 61")
    ap.add_argument("--calibration", action="store_true", help="only the calibration check on the test windows")
    ap.add_argument("--drift", action="store_true", help="only the chain rebuilt on the test window, in hindsight")
    a_ = ap.parse_args()
    if a_.drift:
        return drift()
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
    models = {}
    for design, (train, _, _) in rp.DESIGNS.items():
        beta, params, weib, _ = rp.design_models(train)
        models[design] = (beta, params, weib)

    rows, thr, picks, out = [], [], [], {}
    for design, L in RUNS:
        run = solve_run(design, L, models, new_curve)
        a, ths, rules = alarms(run, models)
        args = (a.event.to_numpy(bool), a.fd.to_numpy(), a.ld.to_numpy(), a.drive_days.to_numpy())
        q = lambda col: ps.params_from_alarms(*args, a[col].to_numpy(float), L)
        smart = q("rule_first")
        grid = {name: [q(f"{RISKS[name][2]}_{k}") for k in range(len(ths))] for name in RISKS}
        tag = f"{design.split(',')[0]}, {L}-day link"
        print(f"{tag}: {len(a):,} drives, {smart.failures:,} failures; SMART rule catch {smart.catch:.3f}, "
              f"false alarms {smart.false_alarm_rate:.4f}", flush=True)
        for c in rp.COST_RATIOS:
            ts = ps.t_star_table(life, c)
            res = {}

            def sim(col: str, policy: str, label: str, mon=None, pol="monitoring"):
                m_ = mon if mon is not None else q(col)
                r_ = rp.run(slots, curves, new_curve, ts, m_, pol, label, c)
                rows.append({"design": design, "link_d": L, **r_,
                             **{f"alarm_{k}": v for k, v in rp.describe(m_, label).items() if k != "alarm"}})
                picks.append({"design": design, "link_d": L, "cost_ratio": c, "policy": label, "column": col})
                res[label] = r_["cost"]

            sim("rule_first", "monitoring", "run to failure", smart, "run to failure")
            sim("rule_first", "monitoring", "SMART rule", smart)
            for name, info in run["risks"].items():
                v = info["by_cost_ratio"][c]
                col = RISKS[name][2]
                k_life = ths.index(v["life_raw"])
                sim(f"{col}_{k_life}", "monitoring", f"{name}: life rule")
                if np.isfinite(v["wait_raw"]):
                    sim(f"{col}_{ths.index(v['wait_raw'])}", "monitoring", f"{name}: option to wait")
                sim(f"mem_first_{name}_{c}", "monitoring", f"{name}: option to wait, memory")
                c1 = [ps.cost(ps.summarize(ps.simulate(slots, curves, new_curve, ts, m_, "monitoring", rp.HORIZON_Y,
                                                       seed=0), len(slots), "monitoring", rp.HORIZON_Y), c).sum()
                      for m_ in grid[name]]
                k_best = int(np.argmin(c1))
                sim(f"{col}_{k_best}", "monitoring", f"{name}: best in hindsight", grid[name][k_best])
                thr.append({"design": design, "link_d": L, "cost_ratio": c, "risk": name, "life_rule": v["life"],
                            "wait": v["wait"], "wait_monotone": v["wait_monotone"],
                            **{f"memory_band_{m}": x for m, x in enumerate(v["memory"])},
                            "memory_monotone": v["memory_monotone"], "best_in_hindsight_raw": ths[k_best],
                            "life_rule_raw": v["life_raw"], "wait_raw": v["wait_raw"],
                            **{f"memory_band_{m}_raw": x for m, x in enumerate(v["memory_raw"])}})
            rtf = res["run to failure"]
            print(f"  {c}:1 " + "  ".join(f"{k} {100 * x / rtf:.1f}" for k, x in res.items() if k != "run to failure"),
                  flush=True)
        run.pop("lm_model")
        out[f"{design}|{L}"] = run | {"drives": int(len(a)), "failures": smart.failures,
                                      "memory_rules": rules, "thresholds": len(ths)}

    res = pd.DataFrame(rows)
    key = res.design + "|" + res.link_d.astype(str) + "|" + res.cost_ratio.astype(str)
    base = res[res.policy == "run to failure"].set_index(key[res.policy == "run to failure"])
    res["cost_vs_rtf"] = res.cost / key.map(base.cost)
    res["unplanned_vs_rtf"] = res.unplanned_failures / key.map(base.unplanned_failures)
    # the two designs at their own links must reproduce the earlier studies
    old = pd.concat([pd.read_csv(TABLES / f) for f in ("life_threshold_summary.csv", "wait_option_summary.csv",
                                                      "recal_trigger_summary.csv")])
    checks = []
    for design, (_, _, L) in rp.DESIGNS.items():
        for new_p, old_p in (("SMART rule", "monitoring: SMART rule"),
                             ("landmark: life rule", "monitoring: landmark Cox, life rule"),
                             ("landmark: option to wait", "monitoring: landmark Cox, option to wait"),
                             ("recal: life rule", "monitoring: survival model, recalibrated life rule")):
            for c in rp.COST_RATIOS:
                n_ = res[(res.design == design) & (res.link_d == L) & (res.policy == new_p) & (res.cost_ratio == c)]
                o_ = old[(old.design == design) & (old.policy == old_p) & (old.cost_ratio == c)]
                checks.append({"design": design, "policy": new_p, "cost_ratio": c, "new": n_.cost_vs_rtf.iloc[0],
                               "old": o_.cost_vs_rtf.iloc[0]})
    checks = pd.DataFrame(checks)
    checks["diff_pts"] = 100 * (checks.new - checks.old)
    print("reproduction of the earlier studies (points):", checks.diff_pts.abs().max().round(2), flush=True)

    TABLES.mkdir(exist_ok=True)
    res.to_csv(TABLES / "wait_memory_summary.csv", index=False)
    pd.DataFrame(thr).to_csv(TABLES / "wait_memory_thresholds.csv", index=False)
    pd.DataFrame(picks).to_csv(TABLES / "wait_memory_picks.csv", index=False)
    checks.to_csv(TABLES / "wait_memory_checks.csv", index=False)
    out |= {"runs": [list(r) for r in RUNS], "mem_landmarks": MEM_LANDMARKS, "mem_days": MEM_DAYS,
            "mem_pct": list(MEM_PCT), "prior": PRIOR, "seeds": rp.SEEDS, "horizon_y": rp.HORIZON_Y,
            "cost_ratios": list(rp.COST_RATIOS)}
    Path("reports/wait_memory.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(res.pivot_table(index=["design", "link_d", "policy"], columns="cost_ratio", values="cost_vs_rtf")
          .mul(100).round(1).to_string())
    figure()


def figure() -> None:
    """61: waiting against the life rule across links and windows, the calibration behind it, and the recalibrated
    survival risk with the option to wait on the 1-year test."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, plain_log_ticks, save, setup
    setup()
    res = pd.read_csv(TABLES / "wait_memory_summary.csv")
    cal = pd.read_csv(TABLES / "wait_memory_calibration.csv")
    cr = list(rp.COST_RATIOS)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2))
    colors = dict(zip(cr, (SERIES[0], SERIES[2], SERIES[3], SERIES[1], SERIES[4])))

    # a, b: option to wait minus life rule, by link, window and cost ratio
    for ax, name, title in ((axes[0, 0], "landmark", "Landmark Cox: waiting pays only in the 1-year test"),
                            (axes[0, 1], "recal", "Recalibrated survival model: up to 11 points saved in the 1-year test")):
        for design, ls, filled in ((MAIN, "-", True), (ALT, "--", False)):
            g = res[res.design == design]
            for c in cr:
                w = g[(g.policy == f"{name}: option to wait") & (g.cost_ratio == c)].set_index("link_d").cost_vs_rtf
                lf = g[(g.policy == f"{name}: life rule") & (g.cost_ratio == c)].set_index("link_d").cost_vs_rtf
                d = (100 * (w - lf)).dropna()
                ax.plot(d.index, d.values, ls, marker="o", ms=6, color=colors[c], mfc=colors[c] if filled else "none",
                        label=f"{c}:1" if design == MAIN else None)
        ax.axhline(0, color=TEXT_2, lw=1, ls=":")
        ax.set_xscale("log")
        plain_log_ticks(ax, [30, 90, 180, 365])
        ax.set_xlabel("Link: days after an alarm in which a failure counts as caught")
        ax.set_ylabel("Option to wait minus life rule, points of run-to-failure cost")
        ax.set_title(title, fontsize=10)
        ax.text(0.02, 0.97, "solid: 3-year test (Oct 2022 - Sep 2025)   dashed, hollow: 1-year test (Oct 2025 - Sep 2026)",
                transform=ax.transAxes, va="top", fontsize=7.5, color=TEXT_2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.18 * (hi - lo))
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=5, title="cost ratio",
                  title_fontsize=7.5)

    # c: calibration on the test window, at each design's own link and at 90 days in the 3-year test
    ax = axes[1, 0]
    mids = {"0-0.01": 0.005, "0.01-0.03": 0.017, "0.03-0.1": 0.055, "0.1-0.3": 0.17, "0.3-1.0": 0.55}
    for (design, L), color in (((MAIN, 365), SERIES[0]), ((MAIN, 90), NEUTRAL), ((ALT, 90), SERIES[1])):
        for name, ls, mk in (("landmark", "-", "o"),):
            g = cal[(cal.design == design) & (cal.link_d == L) & (cal.risk == name) & (cal.band != "all")]
            ax.plot(g.band.map(mids), g.obs_exp, ls, marker=mk, ms=5, color=color,
                    label=f"{design.split(',')[0]}, {L}-day link")
    ax.axhline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_ticks(ax, [0.005, 0.017, 0.055, 0.17, 0.55])
    ax.set_xticks(list(mids.values()), list(mids.keys()), fontsize=8)
    from matplotlib.ticker import NullFormatter
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
    ax.set_xlabel("Predicted risk of failing within the link (band)")
    ax.set_ylabel("Observed ÷ expected failures, test window")
    ax.set_title("Above 10% risk, the 1-year test fails less than predicted", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")

    # d: the 1-year test, 90-day link, across cost ratios
    ax = axes[1, 1]
    g = res[(res.design == ALT) & (res.link_d == 90)]
    for pol, label, color, ls, mk in (("SMART rule", "SMART rule", SERIES[1], "-", "s"),
                                      ("landmark: life rule", "landmark Cox, life rule", TEXT_2, "-", None),
                                      ("landmark: option to wait", "landmark Cox, option to wait", SERIES[2], "-", "D"),
                                      ("recal: life rule", "recalibrated, life rule", SERIES[0], "--", "^"),
                                      ("recal: option to wait", "recalibrated, option to wait", SERIES[0], "-", "D"),
                                      ("recal: best in hindsight", "recalibrated, best threshold in hindsight", NEUTRAL,
                                       ":", None)):
        h = g[g.policy == pol].sort_values("cost_ratio")
        ax.plot(h.cost_ratio, 100 * h.cost_vs_rtf, ls, color=color, marker=mk, ms=5, lw=2, label=label)
    ax.axhline(100, color=TEXT_2, lw=1, ls=":")
    ax.set_xscale("log")
    plain_log_ticks(ax, cr)
    ax.set_ylim(60, 110)
    ax.set_xlabel("Cost of an unplanned failure ÷ cost of a planned swap")
    ax.set_ylabel("Cost over 5 years, % of run to failure")
    ax.set_title("1-year test, 90-day link: waiting on the better ranking", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.text(0.98, 0.97, "SMART rule off the scale at 2, 3 and 5:1", transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color=TEXT_2)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "61_wait_memory")


if __name__ == "__main__":
    main()

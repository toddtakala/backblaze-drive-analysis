"""The fault tree checked against the tomes: how often a failure found others already down, and whether the surviving
drives of a degraded tome carry more pending sectors than the fleet.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/tome_overlap.py   # after location_study.py, repair_window.py
    PYTHONPATH=src python scripts/tome_overlap.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/tome_overlap.py --figure

Overlaps. Each failure in a tome (the drives sharing a slot number across a vault's 20 pods) leaves the tome a drive
short from its failure day for the measured window until a new drive reports in the slot, plus FILL_DAYS to fill
it (a failure never replaced in the data is followed to the end of its pod or the data, at most a year). A failure
that finds j - 1 tome-mates still down takes the tome to j down. The counts of 2, 3 and 4 down are set against the
rate the fault tree's chain gives for reaching j down, with the same frailty (one batch per tome), clusters and
tome dependence kappa, over the tome-years observed; the drive failure rate is the one measured in these tomes.
Intervals: Poisson for the counts, 500 vault resamples for the ratio observed / expected.

Pending sectors. For every failure, its surviving tome-mates (in service on the failure day, not failed by then)
are looked up in the daily SMART data on the failure day and the three days after (the degraded window: mean 3.0 d
to a new drive plus a day to fill), and on days 60, 45 and 30 before it. A pending sector is SMART 197 above zero.
Each mate's expected chance is the fleet's share with a pending sector on that day for that drive model. The same
is done for the drives in the failed drive's own pod (other slots, other tomes), which share its power, cooling and
vibration but not its data. The tree's stripe branch needs the chance that at least one of the 17 drives a rebuild
reads carries a pending sector; it is measured by drawing 17 of each failure's surviving mates (hypergeometric, so
pending sectors clustered in a tome count as clustered) and set against the tree's 1 - (1 - prevalence)^17.

Writes reports/tome_overlap.json and reports/tables/tome_overlap_*.csv; figure 71.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402

from bbrel import fta, redundancy  # noqa: E402

TABLES = ls.TABLES
OUT = Path("reports/tome_overlap.json")
FILL_DAYS = 1.0
CAP_DAYS = 365
N, M_PAR = 20, 3          # 17+3
READ = 17                 # drives a rebuild with three down reads
DURING = (0, 1, 2, 3)     # days after the failure
BEFORE = (-60, -45, -30)
B = 500


# ---------------------------------------------------------------- overlaps

def down_intervals() -> pd.DataFrame:
    f = pd.read_csv(TABLES / "repair_window_failures.csv", parse_dates=["fail_day"])
    f["t"] = (f.fail_day - ls.START).dt.days.astype(float)
    f["down"] = f.days.clip(upper=CAP_DAYS) + FILL_DAYS
    return f


def count_overlaps(f: pd.DataFrame, down: str = "down") -> pd.DataFrame:
    """For each failure, the tome-mates (other pods, same vault and slot) still down at its failure: failed
    earlier, or the same day and listed first, and not yet back."""
    f = f.sort_values(["vault_id", "slot", "t", "pod_id"]).reset_index(drop=True)
    found = np.zeros(len(f), int)
    for _, g in f.groupby(["vault_id", "slot"], sort=False):
        if len(g) < 2:
            continue
        t, e, p, ix = g.t.to_numpy(), (g.t + g[down]).to_numpy(), g.pod_id.to_numpy(), g.index.to_numpy()
        for i in range(1, len(g)):
            j = np.arange(i)
            found[ix[i]] = int(((e[j] > t[i]) & (p[j] != p[i])).sum())
    f["found_down"] = found
    f["reached"] = found + 1
    return f


def tome_exposure(s: pd.DataFrame) -> tuple[float, float, pd.Series]:
    """Tome-years (drive-years / 20 in each vault's tomes) and the drive failure rate in them; and per vault."""
    s = s[(s.first_day <= ls.END) & (s.last_day >= ls.START)]
    dy = s.ndays.sum() / 365.25
    return float(dy / N), float(s.failed.sum() / dy), s.groupby("vault_id").ndays.sum() / 365.25 / N


def reach_rates(lam: float, W: float, kappa: float) -> np.ndarray:
    """Rate per tome-year of reaching j = 1..4 down: the chain of redundancy.loss_rate, kappa on every failure
    while one is down."""
    mu = 365.25 / W
    w = np.ones(M_PAR + 2)
    for i in range(M_PAR + 1):
        w[i + 1] = w[i] * (N - i) * lam * (kappa if i else 1.0) / ((i + 1) * mu)
    pi = w / w.sum()
    return np.array([pi[j - 1] * (N - j + 1) * lam * (kappa if j > 1 else 1.0) for j in range(1, M_PAR + 2)])


def expected(lam: float, W: float, kappa: float, tau2: float, rr: float, weeks: float, tome_years: float) -> dict:
    out = {}
    for j in (2, 3, 4):
        out[j] = {name: tome_years * fta.mix_environments(lambda z, j=j, k=k: reach_rates(lam * z, W, k)[j - 1], t2, r_, w_)
                  for name, (t2, r_, w_, k) in {"independent": (0, 1, 0, 1.0),
                                                "batch": (tau2, 1, 0, 1.0),
                                                "batch and clusters": (tau2, rr, weeks, 1.0),
                                                "tree": (tau2, rr, weeks, kappa)}.items()}
    return out


def model_year_rates(s: pd.DataFrame) -> pd.Series:
    """Failures per drive-year by drive model and calendar year, in the located data."""
    rows = []
    for y in range(ls.START.year, ls.END.year + 1):
        a, b = max(pd.Timestamp(f"{y}-01-01"), ls.START), min(pd.Timestamp(f"{y}-12-31"), ls.END)
        d = ((np.minimum(s.last_day, b) - np.maximum(s.first_day, a)).dt.days + 1).clip(lower=0)
        fl = s.failed & (s.fail_day >= a) & (s.fail_day <= b)
        g = pd.DataFrame({"model": s.model, "d": d, "f": fl}).groupby("model").sum()
        rows.append(g.assign(year=y).reset_index())
    r = pd.concat(rows)
    return (r.f / (r.d / 365.25)).set_axis(pd.MultiIndex.from_frame(r[["model", "year"]]))


def model_year_expected(m: pd.DataFrame, f: pd.DataFrame, rates: pd.Series) -> float:
    """Expected failures of surviving tome-mates inside each failure's down time, each at its model's rate that
    year: the pairs to expect if a tome's drives shared nothing but their model."""
    x = m.assign(year=m.fail_day.dt.year).join(rates.rename("lam"), on=["model", "year"])
    x = x.merge(f[["down"]].assign(fid=np.arange(len(f))), on="fid")
    return float((x.lam.fillna(0) * x.down / 365.25).sum())


def calibrate(observed: tuple[float, float, float], lam: float, W: float, kappa: float, rr: float, weeks: float,
              tome_years: float, tau2_tree: float) -> dict:
    """The tome frailty variance at which the tree's chain gives the observed count of 2 down (estimate and the
    Poisson bounds), and what it gives for 3 and 4 down, relative to the tree's batch variance."""
    from scipy.optimize import brentq

    def e(j, t2):
        return tome_years * fta.mix_environments(lambda z: reach_rates(lam * z, W, kappa)[j - 1], t2, rr, weeks)

    out = {}
    for name, k in zip(("est", "lo", "hi"), observed):
        t2 = brentq(lambda t: e(2, t) - k, 0.05, 10)
        out[name] = {"tau2": t2, "expected_3_down": e(3, t2), "expected_4_down": e(4, t2),
                     "ratio_3_down": e(3, t2) / e(3, tau2_tree), "ratio_4_down": e(4, t2) / e(4, tau2_tree)}
    return out


def poisson_ci(k: int) -> tuple[float, float]:
    from scipy import stats
    lo = 0.0 if k == 0 else stats.chi2.ppf(0.025, 2 * k) / 2
    return float(lo), float(stats.chi2.ppf(0.975, 2 * k + 2) / 2)


def p_at_least(k: int, mu: float) -> float:
    from scipy import stats
    return float(stats.poisson.sf(k - 1, mu))


# ---------------------------------------------------------------- pending sectors

def mates(s: pd.DataFrame, f: pd.DataFrame, by: list[str], other: str) -> pd.DataFrame:
    """Drives in service on each failure day in the same `by` group, in another `other`, not failed by then."""
    x = f[["serial_number", "vault_id", "pod_id", "slot", "fail_day"]].rename(columns={"serial_number": "failed"})
    x["fid"] = np.arange(len(x))
    y = s[["serial_number", "model", "vault_id", "pod_id", "slot", "first_day", "last_day", "fail_day"]].rename(
        columns={"fail_day": "mate_fail", other: "mate_other"})
    m = x.merge(y, on=by, how="inner")
    m = m[(m.mate_other != m[other]) & (m.first_day <= m.fail_day) & (m.last_day >= m.fail_day)
          & ~(m.mate_fail <= m.fail_day)]
    return m[["fid", "failed", "fail_day", "serial_number", "model"]].drop_duplicates(["fid", "serial_number"])


def pending_lookup(m: pd.DataFrame, offsets: tuple, label: str) -> pd.DataFrame:
    """Each mate's pending flag on the failure day + offset, and the fleet share for its model that day."""
    c = ls.con()
    rows = [m.assign(off=o, date=m.fail_day + pd.Timedelta(days=o)) for o in offsets]
    q = pd.concat(rows, ignore_index=True)[["fid", "serial_number", "model", "off", "date"]]
    q["date"] = q.date.dt.date
    c.register("q", q)
    hist = ", ".join(f"'{p}'" for p in ls.HISTORY)
    c.execute(f"""CREATE TEMP TABLE h AS SELECT serial_number, date, pending_sectors > 0 AS pend, model
                  FROM read_parquet([{hist}]) WHERE pending_sectors IS NOT NULL""")
    c.execute("CREATE TEMP TABLE prev AS SELECT model, date, avg(pend::INT) AS p FROM h GROUP BY ALL")
    r = c.execute("""SELECT q.fid, q.serial_number, q.off, h.pend::INT AS pend, prev.p AS p_exp
                     FROM q JOIN h USING (serial_number, date) JOIN prev ON prev.model = h.model AND prev.date = h.date""").df()
    r["group"] = label
    return r


def any_of(x: int, n: int, k: int = READ) -> float:
    """Chance that k drives drawn from n, x of them pending, include at least one."""
    if n < k:
        return 1 - (1 - x / n) ** k if n else np.nan
    return 1 - comb(n - x, k) / comb(n, k)


def pending_summary(r: pd.DataFrame, f: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """Prevalence observed and expected by group and window, the ratio with vault-resampled intervals, and the
    chance a 17-drive read meets a pending sector."""
    r = r.copy()
    r["window"] = np.where(r.off >= 0, "during", "before")
    r = r.merge(f[["vault_id"]].assign(fid=np.arange(len(f))), on="fid")
    rows, res = [], {}
    vaults = np.sort(r.vault_id.unique())
    vi = r.vault_id.map({v: i for i, v in enumerate(vaults)}).to_numpy()
    for (g, w), x in r.groupby(["group", "window"]):
        o, e = x.pend.to_numpy(float), x.p_exp.to_numpy(float)
        xi = vi[x.index]
        O, E = np.bincount(xi, o, len(vaults)), np.bincount(xi, e, len(vaults))
        reps = []
        for _ in range(B):
            k = rng.multinomial(len(vaults), np.full(len(vaults), 1 / len(vaults)))
            reps.append((k * O).sum() / (k * E).sum())
        rows.append({"group": g, "window": w, "mate_days": len(x), "failures": x.fid.nunique(),
                     "prevalence": o.mean(), "expected": e.mean(), "ratio": o.sum() / e.sum(),
                     "lo": np.quantile(reps, 0.025), "hi": np.quantile(reps, 0.975)})
    tab = pd.DataFrame(rows)
    # a 17-drive read on the failure day: x of the n surviving tome-mates pending
    d0 = r[(r.group == "same tome") & (r.off == 0)]
    d0 = d0.assign(log_clean=np.log1p(-d0.p_exp))
    per = d0.groupby("fid").agg(n=("pend", "size"), x=("pend", "sum"), e=("p_exp", "mean"),
                                log_clean=("log_clean", "sum"))
    per = per[per.n >= READ]
    per["q"] = [any_of(int(a), int(b)) for a, b in zip(per.x, per.n)]
    per["q_exp"] = 1 - (1 - per.e) ** READ
    per["any_exp"] = -np.expm1(per.log_clean)
    per = per.join(f[["vault_id"]].assign(fid=np.arange(len(f))).set_index("fid"))
    TABLES.mkdir(exist_ok=True)       # each failure's surviving tome-mates and how many were pending on the day
    per.reset_index()[["fid", "vault_id", "n", "x", "e", "q"]].to_csv(TABLES / "tome_overlap_read17.csv", index=False)
    reps = []
    g = per.groupby("vault_id")[["q", "q_exp"]].sum()
    cnt = per.groupby("vault_id").size()
    for _ in range(B):
        k = rng.multinomial(len(g), np.full(len(g), 1 / len(g)))
        reps.append([(k * g.q).sum() / (k * cnt).sum(), (k * g.q).sum() / (k * g.q_exp).sum()])
    reps = np.array(reps)
    res["read_17"] = {"failures": int(len(per)), "q": float(per.q.mean()), "q_lo": float(np.quantile(reps[:, 0], 0.025)),
                      "q_hi": float(np.quantile(reps[:, 0], 0.975)), "q_expected": float(per.q_exp.mean()),
                      "ratio": float(per.q.mean() / per.q_exp.mean()), "ratio_lo": float(np.quantile(reps[:, 1], 0.025)),
                      "ratio_hi": float(np.quantile(reps[:, 1], 0.975)),
                      "share_with_any_pending_mate": float((per.x > 0).mean()),
                      "share_with_any_pending_mate_expected": float(per.any_exp.mean()),
                      "pending_mates_distribution": {int(k): int(v) for k, v in per.x.value_counts().sort_index().items()}}
    return tab, res


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    M = json.loads(Path("reports/metrics.json").read_text())
    rw = json.loads(Path("reports/repair_window.json").read_text())
    kap = rw["kappa_tome"]
    tau2 = M["batches"]["install cohort"]["tau2_pooled"]
    rr, weeks = M["redundancy"]["cluster_rr"], M["redundancy"]["cluster_weeks"]
    W = rw["overall"]["mean_days"] + FILL_DAYS
    s = ls.stints()
    f = down_intervals()
    tome_years, lam, _ = tome_exposure(s)
    print(f"{len(f):,} failures, {tome_years:,.0f} tome-years, failure rate {lam:.4f}, W {W:.2f} d", flush=True)

    o = count_overlaps(f)
    o_flat = count_overlaps(f.assign(flat=W), "flat")
    E = expected(lam, W, kap["est"], tau2, rr, weeks, tome_years)
    E_lo = expected(lam, W, kap["lo"], tau2, rr, weeks, tome_years)
    E_hi = expected(lam, W, kap["hi"], tau2, rr, weeks, tome_years)
    # vault resamples of observed / expected for reaching 2 down (expected scales with the vault's tome-years)
    _, _, ty_v = tome_exposure(s)
    obs_v = o[o.reached >= 2].groupby("vault_id").size().reindex(ty_v.index, fill_value=0)
    rng = np.random.default_rng(0)
    reps = []
    for _ in range(B):
        k = rng.multinomial(len(ty_v), np.full(len(ty_v), 1 / len(ty_v)))
        reps.append((k * obs_v).sum() / ((k * ty_v).sum() / tome_years * E[2]["tree"]))
    rows = []
    for j in (2, 3, 4):
        k_ = int((o.reached >= j).sum())
        k_flat = int((o_flat.reached >= j).sum())
        lo, hi = poisson_ci(k_)
        rows.append({"reached": j, "observed": k_, "observed_lo": lo, "observed_hi": hi,
                     "observed_flat_windows": k_flat, **{f"expected_{n_}": v for n_, v in E[j].items()},
                     "expected_tree_kappa_lo": E_lo[j]["tree"], "expected_tree_kappa_hi": E_hi[j]["tree"],
                     "p_at_least_observed": p_at_least(k_, E[j]["tree"]) if k_ else 1.0,
                     "ratio": k_ / E[j]["tree"]})
    ov = pd.DataFrame(rows)
    print(ov.round(4).to_string(), flush=True)
    k2 = int(ov.observed[0])
    cal = calibrate((k2, *poisson_ci(k2)), lam, W, kap["est"], rr, weeks, tome_years, tau2)
    print(json.dumps(cal, indent=1), flush=True)
    pairs = o[o.reached >= 2][["serial_number", "model", "datacenter", "vault_raw", "vault_id", "pod_id", "slot",
                               "fail_day", "days", "found_down"]]

    # pending sectors
    fl = f.reset_index(drop=True)
    tm = mates(s, fl, ["vault_id", "slot"], "pod_id")
    pm = mates(s, fl, ["vault_id", "pod_id"], "slot")
    print(f"tome-mates {len(tm):,} ({tm.fid.nunique():,} failures), pod-mates {len(pm):,}", flush=True)
    e_my = model_year_expected(tm, fl, model_year_rates(s))
    print(f"2 down, at each mate's model-year rate: {e_my:.1f}, x kappa {e_my * kap['est']:.1f}", flush=True)
    r = pd.concat([pending_lookup(tm, DURING + BEFORE, "same tome"), pending_lookup(pm, DURING + BEFORE, "same pod")],
                  ignore_index=True)
    pt, pres = pending_summary(r, fl, np.random.default_rng(1))
    print(pt.round(4).to_string(), flush=True)
    print(json.dumps(pres, indent=1), flush=True)
    by_day = r.groupby(["group", "off"]).agg(prevalence=("pend", "mean"), expected=("p_exp", "mean"),
                                             mate_days=("pend", "size")).reset_index()

    # the tree recalibrated: whole-group loss scales with reaching 4 down, stripe loss with reaching 3 down and
    # with the chance a 17-drive read meets a pending sector (the onset term of that event is under 1% of it)
    ft = M["fault_tree"]
    F = ft.get("before_tome_check") or ft["frequency"][-1]
    q_tree = F.get("q_lse", ft["basic_events"]["pending_sector_on_a_survivor"]["q"])
    rd = pres["read_17"]
    groups = M["fault_tree"]["fleet_groups"]
    recal = {}
    for name, c_, q_ in (("tree", None, q_tree), ("tome frailty", "est", q_tree), ("tome frailty and pending", "est", rd["q"]),
                         ("low", "lo", rd["q_lo"]), ("high", "hi", rd["q_hi"])):
        r4, r3 = (1.0, 1.0) if c_ is None else (cal[c_]["ratio_4_down"], cal[c_]["ratio_3_down"])
        wg, st = F["whole_group"] * r4, F["stripe"] * r3 * q_ / q_tree
        recal[name] = {"whole_group": wg, "stripe": st, "top": wg + st, "fleet_years_between_events": 1 / ((wg + st) * groups)}
    print(json.dumps(recal, indent=1), flush=True)

    TABLES.mkdir(exist_ok=True)
    ov.to_csv(TABLES / "tome_overlap_counts.csv", index=False)
    pairs.to_csv(TABLES / "tome_overlap_events.csv", index=False)
    pt.to_csv(TABLES / "tome_overlap_pending.csv", index=False)
    by_day.to_csv(TABLES / "tome_overlap_pending_by_day.csv", index=False)
    res = {"failures": int(len(f)), "tome_years": tome_years, "failure_rate": lam, "degraded_days_mean": W,
           "fill_days": FILL_DAYS, "kappa": kap, "tau2": tau2, "cluster_rr": rr, "cluster_weeks": weeks,
           "overlaps": ov.to_dict(orient="records"),
           "ratio_2_down": {"est": float(ov.ratio[0]), "lo": float(np.quantile(reps, 0.025)),
                            "hi": float(np.quantile(reps, 0.975))},
           "expected_2_down_model_year": e_my, "expected_2_down_model_year_kappa": e_my * kap["est"],
           "calibrated": cal, "recalibrated_tree": recal, "fleet_groups": groups,
           "pending": pt.to_dict(orient="records"), **pres,
           "tree_q_lse": 1 - (1 - M["lse"]["prevalence"]) ** READ, "fleet_prevalence_tree": M["lse"]["prevalence"]}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    figure()


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    res = json.loads(OUT.read_text())
    ov = pd.DataFrame(res["overlaps"])
    bd = pd.read_csv(TABLES / "tome_overlap_pending_by_day.csv")
    fig, ax = plt.subplots(2, 2, figsize=(14.2, 10.2))
    pal = SERIES

    a = ax[0, 0]
    x = np.arange(len(ov))
    cols = [("expected_independent", "independent", NEUTRAL), ("expected_batch and clusters", "batch and clusters", pal[2]),
            ("expected_tree", "the tree (with kappa)", pal[0])]
    w = 0.2
    for i, (c, lab, col) in enumerate(cols):
        a.bar(x + (i - 1.5) * w, ov[c], w, color=col, label=f"expected: {lab}")
    obs = ov.observed.to_numpy(float)
    lo, hi = ov.observed_lo.to_numpy(), ov.observed_hi.to_numpy()
    a.bar(x + 1.5 * w, np.where(obs > 0, obs, np.nan), w, color=pal[1], label="observed (95% Poisson)")
    a.errorbar((x + 1.5 * w)[obs > 0], obs[obs > 0], yerr=[(obs - lo)[obs > 0], (hi - obs)[obs > 0]],
               fmt="none", ecolor=TEXT_2, lw=1, capsize=3)
    for xi, r in ov.iterrows():
        a.text(xi + 1.5 * w, (r.observed_hi if r.observed else 0.02) * 1.3,
               f"{int(r.observed)}" if r.observed else f"0\n(< {r.observed_hi:.1f})", ha="center", fontsize=8.5)
        a.text(xi + 0.5 * w, r.expected_tree * 1.3, f"{r.expected_tree:.2g}", ha="center", fontsize=8, color=pal[0])
    a.set_yscale("log")
    a.set_xticks(x, [f"{j} down at once" for j in ov.reached])
    rt = res["ratio_2_down"]
    a.set(ylabel=f"events in {res['tome_years']:,.0f} tome-years",
          title=f"Failures overlapping in a tome: observed / tree at 2 down\n{rt['est']:.2f} ({rt['lo']:.2f}-{rt['hi']:.2f});"
                f" at each model's own rate each year {ov.observed[0] / res['expected_2_down_model_year_kappa']:.2f}")
    a.set_ylim(3e-5, ov[[c for c, _, _ in cols]].to_numpy().max() * 30)
    a.legend(fontsize=8, loc="upper right")

    a = ax[0, 1]
    for g, col in (("same tome", pal[0]), ("same pod", pal[2])):
        d = bd[bd.group == g].sort_values("off")
        a.plot(d.off, 100 * d.prevalence, "o-", color=col, label=f"{g}: observed")
        a.plot(d.off, 100 * d.expected, "--", color=col, alpha=0.7, label=f"{g}: fleet, same model and day")
    a.axvline(0, color=TEXT_2, lw=0.8)
    pt = pd.DataFrame(res["pending"]).set_index(["group", "window"])
    a.set(xlabel="days from a tome failure", ylabel="% of surviving drives with a pending sector",
          title="Pending sectors near a failure, over the fleet's\n"
                + "; ".join(f"{g.split()[1]} {pt.ratio[(g, 'before')]:.2f} before, {pt.ratio[(g, 'during')]:.2f} during"
                            for g in ("same tome", "same pod")))
    a.set_ylim(0, bd[["prevalence", "expected"]].to_numpy().max() * 130)
    a.legend(fontsize=8, loc="lower right")

    a = ax[1, 0]
    rd = res["read_17"]
    lab = ["the tree:\n2015-26 prevalence", "fleet, same\nmodel and day", "measured on\ntome-mates"]
    v = [res["tree_q_lse"], rd["q_expected"], rd["q"]]
    a.bar(range(3), [100 * t for t in v], color=[NEUTRAL, pal[2], pal[0]], width=0.6)
    a.errorbar(2, 100 * rd["q"], yerr=[[100 * (rd["q"] - rd["q_lo"])], [100 * (rd["q_hi"] - rd["q"])]],
               fmt="none", ecolor=TEXT_2, capsize=4)
    for i, t in enumerate(v):
        a.text(i + 0.32, 100 * t, f"{100 * t:.0f}%", va="center", fontsize=9.5)
    a.set_xticks(range(3), lab, fontsize=9)
    a.set(ylabel="% of 17-drive rebuild reads that meet a pending sector",
          title=f"The stripe branch's input: measured / same model and day\n{rd['ratio']:.2f} "
                f"({rd['ratio_lo']:.2f}-{rd['ratio_hi']:.2f}), {rd['failures']:,} failures")
    a.set_ylim(0, max(v) * 100 * 1.3)

    a = ax[1, 1]
    rc = {k: dict(v) for k, v in res["recalibrated_tree"].items()}
    ft = json.loads(Path("reports/metrics.json").read_text())["fault_tree"]
    if ft.get("before_tome_check"):          # the tree run with both inputs, in place of the scaled branches
        f_ = ft["frequency"][-1]
        rc["tome frailty and pending"].update(whole_group=f_["whole_group"], stripe=f_["stripe"], top=f_["top"],
                                              fleet_years_between_events=ft["fleet_years_between_events"])
        rc["low"]["top"], rc["high"]["top"] = ft["top_at_tome_interval"]["lo"], ft["top_at_tome_interval"]["hi"]
    names = ["tree", "tome frailty", "tome frailty and pending"]
    labs = ["the tree", "+ tome frailty\n(fitted to 2 down)", "+ pending sectors\nmeasured on mates"]
    wg = np.array([rc[n]["whole_group"] for n in names]) * 1e6
    st = np.array([rc[n]["stripe"] for n in names]) * 1e6
    lo_, hi_ = rc["low"]["top"] * 1e6, rc["high"]["top"] * 1e6
    a.bar(range(3), st, color=pal[0], width=0.6, label="stripe lost (3 down and a pending sector)")
    a.bar(range(3), wg, bottom=st, color=pal[1], width=0.6, label="whole group lost (4 down)")
    top = wg + st
    a.errorbar(2, top[2], yerr=[[top[2] - lo_], [hi_ - top[2]]], fmt="none",
               ecolor=TEXT_2, capsize=4)
    for i, n in enumerate(names):
        a.text(i, (hi_ if i == 2 else top[i]) * 1.04,
               f"{top[i]:.1f} in a million\n1 in {rc[n]['fleet_years_between_events']:.0f} y", ha="center", va="bottom", fontsize=9)
    a.set_xticks(range(3), labs, fontsize=9)
    a.set(ylabel="data-loss events per million tome-years",
          title=f"The top event, recalibrated ({res['fleet_groups']:,.0f} tomes)\n"
                f"tome frailty variance {res['calibrated']['est']['tau2']:.2f} against the batch's {res['tau2']:.2f}")
    a.set_ylim(0, hi_ * 1.35)
    a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "71_tome_overlap")


if __name__ == "__main__":
    main()

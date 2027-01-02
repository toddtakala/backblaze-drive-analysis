"""Mixing drive models across a vault's pods, priced on the fault tree.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/model_mixing.py   # after run_all.py --fault-tree
    PYTHONPATH=src python scripts/model_mixing.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/model_mixing.py --figure

A tome, the 17+3 group, is one slot across a vault's 20 pods, and a pod is filled with one model (97 % of a pod's
drives on 15 January 2025), so a tome's drive models are its vault's pods' models. A vault built from pods of one
weak model gives every one of its tomes that model's failure rate and pending-sector rate. Data loss is convex in
both (four drives down, or three and a pending sector), so concentrating weak drives raises the fleet's total.

The tree, per tome. Each drive takes its model's failure rate over July 2023 to September 2026 and its model's
share of drive-days with a pending sector over the same window, both scaled so the fleet's drives in tomes average
the tree's own values. A tome's cut-set frequencies are then exact for unequal drives: whole-group loss is
sum_i w_i e_3(q without i), and the stripe branch w_p e_3(q) + q_p sum_i w_i e_2(q without i), with q a drive's
chance of being down, w its failure rate while up, and e_k the elementary symmetric polynomials. The chance that a
rebuild's read meets a pending sector is the tree's, 1 - (1 - q_lse)^r, with r the tome's mean pending rate over
the fleet's. The tome frailty, the cluster weeks and the dependence kappa are the tree's, so equal drives give the
tree's numbers exactly.

Arrangements of the same pods on the last day of the data, each pod keeping its drives and slots, among the vaults
of its datacenter with pods of the same size: as they stand; shuffled at random (20 draws); dealt so that each vault
gets as many models as possible (pods sorted by model and dealt in turn); and segregated (pods sorted by model and
filled vault by vault), the most concentrated arrangement. Only full tomes, 20 drives, are priced.

The tree's chance that a rebuild meets a pending sector, 35 %, was measured on the tome-mates of actual failures,
which fall most in the tomes of weak models; so the base chance for an average tome is the one whose failure-weighted
mean over the tomes as they stand is 35 %.

The tome frailty the tree uses (variance 1.07) was fitted to the tomes' count of two drives down with every drive at
the same rate, so it carries the spread between models too. Here it is refitted with each drive at its model's
rate: the residual frailty is the variance at which the tomes as they stand reproduce the same count (118 in 49,571
tome-years, at the tome check's failure rate). Pricing uses the residual frailty for every arrangement, so the tomes
as they stand stay calibrated to what was observed, and what mixing changes is the share of the model spread.

With a repair deadline (action 4 of the action plan, 30 days), the chance a rebuild's read meets a pending sector
falls to the value scripts/pending_deadline.py gives for that deadline, and the base chance is refitted to it in the
same failure-weighted way; each model's pending rate keeps its ratio to the fleet's. The tomes as they stand, dealt
across vaults and with the worst model replaced are priced again under the deadline.

Writes reports/model_mixing.json and reports/tables/model_mixing*.csv; figure 76.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402

from bbrel import alarms, lse, redundancy  # noqa: E402
from bbrel.paths import DATA as PROC  # noqa: E402

TABLES = Path("reports/tables")
OUT = Path("reports/model_mixing.json")
METRICS = Path("reports/metrics.json")
N, M_PAR = 20, 3
K = N - M_PAR
DRAWS = 20
NODES = 40
DEADLINE_D = 30
DEADLINE = Path("reports/pending_deadline.json")
ARRANGEMENTS = ("as they stand", "shuffled at random", "dealt across vaults", "segregated by model")


def model_rates(s: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Failure rate and pending-sector share by model over the location window."""
    days = s.assign(a=s.first_day.clip(lower=ls.START), b=s.last_day.clip(upper=ls.END))
    days["yrs"] = ((days.b - days.a).dt.days + 1).clip(lower=0) / 365.25
    g = days.groupby("model").agg(yrs=("yrs", "sum"), f=("failed", "sum"))
    afr = (g.f / g.yrs).where(g.yrs > 0)
    con = alarms.connect()
    cells, _ = lse.daily_summary(con, PROC / "drive_days.parquet", PROC / "drives.parquet",
                                 after=(ls.START - pd.Timedelta(1, "D")).date().isoformat())
    con.close()
    c = cells.groupby("model")[["days", "pos_days"]].sum()
    prev = c.pos_days / c.days
    return afr, prev


def snapshot(s: pd.DataFrame) -> pd.DataFrame:
    d = s[(s.first_day <= ls.END) & (s.last_day >= ls.END)].copy()
    d = d.sort_values("ndays").drop_duplicates(["vault_id", "pod_id", "slot"], keep="last")
    return d


def tomes(d: pd.DataFrame, place: pd.DataFrame) -> pd.DataFrame:
    """Drives by tome for an arrangement: place maps each pod (vault_id, pod_id) to a new vault and position."""
    x = d.merge(place, on=["vault_id", "pod_id"])
    x["tome"] = x.new_vault.astype(str) + ":" + x.slot.astype(str)
    n = x.groupby("tome").size()
    return x[x.tome.map(n) == N]


def arrangements(d: pd.DataFrame, rng: np.random.Generator) -> dict:
    pods = d.groupby(["vault_id", "pod_id"]).agg(datacenter=("datacenter", "first"), size=("slot", "max"),
                                                 model=("model", lambda m: m.value_counts().index[0])).reset_index()
    pods["group"] = pods.datacenter + "/" + pods["size"].astype(str)
    out = {ARRANGEMENTS[0]: [pods.assign(new_vault=pods.vault_id)[["vault_id", "pod_id", "new_vault"]]]}

    def place(order_fn) -> pd.DataFrame:
        parts = []
        for _, g in pods.groupby("group"):
            seats = g.vault_id.to_numpy()                      # the vault seats of this group, as they stand
            seats_sorted = np.sort(seats)
            moved = g.iloc[order_fn(g)]
            parts.append(pd.DataFrame({"vault_id": moved.vault_id.to_numpy(), "pod_id": moved.pod_id.to_numpy(),
                                       "new_vault": seats_sorted if order_fn is not deal else deal_seats(seats)}))
        return pd.concat(parts, ignore_index=True)

    def deal(g):
        return np.argsort(g.model.to_numpy(), kind="stable")

    def deal_seats(seats):
        """Seats in turn across vaults: vault 1's first seat, vault 2's first seat, ..., then the second seats."""
        v, cnt = np.unique(seats, return_counts=True)
        order = []
        for r in range(cnt.max()):
            order += [vv for vv, cc in zip(v, cnt) if cc > r]
        return np.array(order)

    out[ARRANGEMENTS[1]] = [place(lambda g: rng.permutation(len(g))) for _ in range(DRAWS)]
    out[ARRANGEMENTS[2]] = [place(deal)]
    out[ARRANGEMENTS[3]] = [place(lambda g: np.argsort(g.model.to_numpy(), kind="stable"))]
    return out, pods


def tree_by_tome(lam: np.ndarray, rel: np.ndarray, ft: dict, onset: float, rr: float, wk: float,
                 t2: float | None = None, q_base: float | None = None, rel_q: np.ndarray | None = None,
                 down: float = 1.0, fail: float = 1.0) -> np.ndarray:
    """Whole-group, stripe and two-down frequency per tome (rows of lam: the tome's 20 drives' failure rates per
    year; rel: each tome's pending rate over the fleet's), mixed over a shared frailty of variance t2 (the tree's
    tome frailty when None) and the cluster as the tree is. rel_q, when given, is the tome's pending prevalence for
    the rebuild's read (after a repair deadline), while rel keeps setting the onsets during a rebuild. down and fail
    scale the rate at which drives go down (every removal that takes the slot out) and the rate of the failures that
    can't be deferred, when the two differ."""
    kw = dict(rel_q=rel_q, down=down, fail=fail)
    W, kap, q_lse = ft["rebuild_days"], ft["kappa"], ft["basic_events"]["pending_sector_on_a_survivor"]["q"]
    q_lse = q_lse if q_base is None else q_base
    t2 = ft["tau2"] if t2 is None else t2
    qp = 1 - (1 - q_lse) ** (rel if rel_q is None else rel_q)
    wp = K * onset * rel * (1 - qp)
    share = wk * 7 / 365.25

    def at(z: float) -> np.ndarray:
        L = lam * z
        xx = L * down * W / 365.25
        q = xx / (1 + xx)
        w = L * fail * (1 - q)
        e = [np.ones(len(q)), np.zeros(len(q)), np.zeros(len(q)), np.zeros(len(q))]
        for j in range(q.shape[1]):
            for k_ in (3, 2, 1):
                e[k_] = e[k_] + q[:, j] * e[k_ - 1]
        # e_k without drive i: e_k(-i) = e_k - q_i e_{k-1}(-i)
        e1 = e[1][:, None] - q
        e2 = e[2][:, None] - q * e1
        e3 = e[3][:, None] - q * e2
        whole = (w * e3).sum(1) * kap ** M_PAR
        stripe = (wp * e[3] + qp * (w * e2).sum(1)) * kap ** (M_PAR - 1)
        two = (w * e1).sum(1) * kap
        three = (w * e2).sum(1) * kap ** 2
        return np.stack([whole, stripe, two, three], 1)

    if t2 <= 1e-9:
        return (1 - share) * at(1.0) + share * at(rr)
    if t2 < 0.05:                  # below 0.05 the quadrature fails; linear between no frailty and 0.05
        lo = tree_by_tome(lam, rel, ft, onset, rr, wk, 0.0, q_base, **kw)
        hi = tree_by_tome(lam, rel, ft, onset, rr, wk, 0.05, q_base, **kw)
        return lo + (hi - lo) * t2 / 0.05
    a = 1 / t2
    x, wt = special.roots_genlaguerre(NODES, a - 1)
    tot = np.zeros((lam.shape[0], 4))
    for xi, wi in zip(x, wt):
        z = xi / a
        tot += wi * ((1 - share) * at(z) + (share * at(z * rr) if share > 0 else 0))
    return tot / special.gamma(a)


def setup(rng: np.random.Generator) -> dict:
    """The snapshot, the arrangements and the calibration (residual frailty and base chance), shared with
    scripts/plan_pricing.py."""
    M = json.loads(METRICS.read_text())
    ft = M["fault_tree"]
    r = M["redundancy"]
    onset = M["lse"]["onsets_per_100_drive_years"] / 100
    s = ls.stints()
    s["model"] = s.model.str.replace(r"^(WDC|HGST|TOSHIBA|Hitachi) +", "", regex=True)   # as bbrel.prep names them
    afr, prev = model_rates(s)
    d = snapshot(s)
    d["afr"] = d.model.map(afr)
    d["prev"] = d.model.map(prev)
    d["afr"] = d.afr.fillna(np.nanmean(afr))
    d["prev"] = d.prev.fillna(np.nanmean(prev))
    arr, pods = arrangements(d, rng)
    base = tomes(d, arr[ARRANGEMENTS[0]][0])
    lam_scale = ft["afr"] / base.afr.mean()
    prev_mean = base.prev.mean()
    print(f"{len(d):,} drives on {ls.END.date()}, {len(pods):,} pods, {base.tome.nunique():,} full tomes; "
          f"afr scale {lam_scale:.3f}", flush=True)

    # check: equal drives give the tree's own numbers
    eq = tree_by_tome(np.full((1, N), ft["afr"]), np.ones(1), ft, onset, r["cluster_rr"], r["cluster_weeks"])[0]
    full = ft["frequency"][-1]
    check = {"whole_group": float(eq[0]), "tree_whole_group": full["whole_group"], "stripe": float(eq[1]),
             "tree_stripe": full["stripe"]}
    print(check, flush=True)

    # the frailty left once each drive has its own model's rate: the variance at which the tomes as they stand,
    # at the tome check's measured failure rate, give its observed count of two down
    from scipy.optimize import brentq
    to = json.loads(Path("reports/tome_overlap.json").read_text())
    target = to["overlaps"][0]["observed"] / to["tome_years"]
    tb = base.sort_values(["tome", "slot"]).groupby("tome")
    lam_tome = np.stack(tb.afr.apply(lambda v: v.to_numpy()).to_numpy()) * (to["failure_rate"] / base.afr.mean())
    rel_b = tb.prev.mean().to_numpy() / prev_mean
    two = lambda t2: float(tree_by_tome(lam_tome, rel_b, ft, onset, r["cluster_rr"], r["cluster_weeks"], t2)[:, 2].mean())  # noqa: E731
    flat = float(tree_by_tome(np.full((1, N), to["failure_rate"]), np.ones(1), ft, onset, r["cluster_rr"],
                              r["cluster_weeks"])[0, 2])
    # the gamma quadrature fails below a variance of about 0.05; between 0 and 0.05 the count is taken as linear
    t0, t5 = two(0.0), two(0.05)
    if t0 >= target:
        t2_res = 0.0
    elif t5 >= target:
        t2_res = 0.05 * (target - t0) / (t5 - t0)
    else:
        t2_res = brentq(lambda t: two(t) - target, 0.05, 10)
    # the tree's chance of meeting a pending sector was measured on the mates of actual failures, which fall most in
    # the tomes of weak models; the base chance is the one whose failure-weighted mean over the tomes is that value
    q_lse = ft["basic_events"]["pending_sector_on_a_survivor"]["q"]
    wts = lam_tome.sum(1)
    q_base = brentq(lambda c: float((wts * (1 - (1 - c) ** rel_b)).sum() / wts.sum()) - q_lse, 1e-6, 0.99)
    f_cal = tree_by_tome(lam_tome, rel_b, ft, onset, r["cluster_rr"], r["cluster_weeks"], t2_res)
    check3 = {"observed_3_down": to["overlaps"][1]["observed"],
              "tree_expected_3_down": to["calibrated"]["est"]["expected_3_down"],
              "models_expected_3_down": float(f_cal[:, 3].mean() * to["tome_years"]),
              "models_expected_2_down": float(f_cal[:, 2].mean() * to["tome_years"])}
    print(check3, flush=True)
    calib = {**check3, "q_lse_failure_weighted": q_lse, "q_base_average_tome": q_base,
             "target_two_down_per_tome_year": target, "equal_drives_at_tree_frailty": flat,
             "models_alone": two(0.0), "tau2_residual": t2_res, "tau2_tree": ft["tau2"]}
    print(calib, flush=True)
    return dict(M=M, ft=ft, r=r, onset=onset, afr=afr, prev=prev, d=d, arr=arr, pods=pods, base=base,
                lam_scale=lam_scale, prev_mean=prev_mean, t2_res=t2_res, q_base=q_base, q_lse=q_lse, wts=wts,
                rel_b=rel_b, check=check, calib=calib)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    rng = np.random.default_rng(0)
    c = setup(rng)
    ft, r, onset, afr, prev, d, arr, pods, base = (c[k] for k in ("ft", "r", "onset", "afr", "prev", "d", "arr",
                                                                  "pods", "base"))
    lam_scale, prev_mean, t2_res, q_base, wts, rel_b = (c[k] for k in ("lam_scale", "prev_mean", "t2_res", "q_base",
                                                                        "wts", "rel_b"))
    check, calib = c["check"], c["calib"]
    from scipy.optimize import brentq

    rows, per_model = [], []
    for name, places in arr.items():
        res = []
        for pl in places:
            t = tomes(d, pl).sort_values(["tome", "slot"])
            g = t.groupby("tome")
            lam = np.stack(g.afr.apply(lambda v: v.to_numpy() * lam_scale).to_numpy())
            rel = g.prev.mean().to_numpy() / prev_mean
            f = tree_by_tome(lam, rel, ft, onset, r["cluster_rr"], r["cluster_weeks"], t2_res, q_base)
            top = f[:, :2].sum(1)
            modal = g.model.agg(lambda m: m.value_counts().iloc[0] / len(m))
            nmod = g.model.nunique()
            res.append({"tomes": len(top), "whole_group": float(f[:, 0].mean()), "stripe": float(f[:, 1].mean()),
                        "top": float(top.mean()), "fleet_events_per_year": float(top.sum()),
                        "top5pct_share": float(np.sort(top)[::-1][: max(1, len(top) // 20)].sum() / top.sum()),
                        "modal_share": float(modal.mean()), "models_per_tome": float(nmod.mean()),
                        "single_model_tomes": float((nmod == 1).mean())})
            if pl is places[0]:
                dom = g.model.agg(lambda m: m.value_counts().index[0])
                per_model.append(pd.DataFrame({"arrangement": name, "model": dom.to_numpy(), "top": top})
                                 .groupby(["arrangement", "model"]).agg(tomes=("top", "size"), top=("top", "mean"),
                                                                        total=("top", "sum")).reset_index())
        R = pd.DataFrame(res)
        row = {"arrangement": name, **R.mean().to_dict()}
        if len(R) > 1:
            row.update(top_lo=float(R.top.quantile(0.025)), top_hi=float(R.top.quantile(0.975)))
        rows.append(row)
    # the alternative to mixing: replace the worst model's drives, as they stand, with drives at the fleet's mean rates
    pm = pd.concat(per_model, ignore_index=True)
    worst = pm[pm.arrangement == ARRANGEMENTS[0]].sort_values("total").model.iloc[-1]
    t = tomes(d, arr[ARRANGEMENTS[0]][0]).sort_values(["tome", "slot"])
    t.loc[t.model == worst, ["afr", "prev"]] = [base.afr.mean(), prev_mean]
    g = t.groupby("tome")
    lam = np.stack(g.afr.apply(lambda v: v.to_numpy() * lam_scale).to_numpy())
    f = tree_by_tome(lam, g.prev.mean().to_numpy() / prev_mean, ft, onset, r["cluster_rr"], r["cluster_weeks"], t2_res,
                     q_base)
    top = f[:, :2].sum(1)
    rows.append({"arrangement": f"as they stand, {worst} replaced", "tomes": len(top),
                 "whole_group": float(f[:, 0].mean()), "stripe": float(f[:, 1].mean()), "top": float(top.mean()),
                 "fleet_events_per_year": float(top.sum()), "modal_share": rows[0]["modal_share"],
                 "replaced_drives": int((d.model == worst).sum())})
    # the same under a repair deadline: the read's chance of a pending sector at the deadline's value
    with_deadline = []
    if DEADLINE.exists():
        dl = pd.DataFrame(json.loads(DEADLINE.read_text())["deadlines"]).dropna(subset=["deadline_d"])
        q_d = float(dl.loc[dl.deadline_d == DEADLINE_D, "q"].iloc[0])
        qb_d = brentq(lambda c: float((wts * (1 - (1 - c) ** rel_b)).sum() / wts.sum()) - q_d, 1e-9, 0.99)

        def price(t_: pd.DataFrame, qb: float) -> np.ndarray:
            g_ = t_.sort_values(["tome", "slot"]).groupby("tome")
            lam_ = np.stack(g_.afr.apply(lambda v: v.to_numpy() * lam_scale).to_numpy())
            f_ = tree_by_tome(lam_, g_.prev.mean().to_numpy() / prev_mean, ft, onset, r["cluster_rr"],
                              r["cluster_weeks"], t2_res, qb)
            return f_[:, :2].sum(1)

        stand_t = tomes(d, arr[ARRANGEMENTS[0]][0])
        dealt_t = tomes(d, arr[ARRANGEMENTS[2]][0])
        for name, t_ in (("as they stand", stand_t), ("dealt across vaults", dealt_t),
                         (f"as they stand, {worst} replaced", stand_t), (f"dealt, {worst} replaced", dealt_t)):
            t_ = t_.copy()
            if worst in name:
                t_.loc[t_.model == worst, ["afr", "prev"]] = [base.afr.mean(), prev_mean]
            for D, qb in ((None, q_base), (DEADLINE_D, qb_d)):
                top_ = price(t_, qb)
                with_deadline.append({"arrangement": name, "deadline_d": D, "top": float(top_.mean()),
                                      "fleet_events_per_year": float(top_.sum()),
                                      "fleet_years_between_events": float(1 / top_.sum()),
                                      "worst_share": float(top_[t_.groupby("tome").model.agg(
                                          lambda m: m.value_counts().index[0]).to_numpy() == worst].sum() / top_.sum())})
        wd = pd.DataFrame(with_deadline)
        wd["vs_as_they_stand_no_deadline"] = wd.top / wd.top.iloc[0]
        print(f"deadline {DEADLINE_D} d: q {q_d:.4f}, base {qb_d:.4f}", flush=True)
        print(wd.to_string(), flush=True)
        wd.to_csv(TABLES / "model_mixing_deadline.csv", index=False)
        with_deadline = {"deadline_d": DEADLINE_D, "q_failure_weighted": q_d, "q_base_average_tome": qb_d,
                         "rows": wd.to_dict(orient="records")}
    tab = pd.DataFrame(rows)
    tab["vs_as_they_stand"] = tab.top / tab.top.iloc[0]
    tab["fleet_years_between_events"] = 1 / tab.fleet_events_per_year
    print(tab.round(8).to_string(), flush=True)
    pm = pd.concat(per_model, ignore_index=True)
    stand = pm[pm.arrangement == ARRANGEMENTS[0]].sort_values("total", ascending=False)
    print(stand.head(10).to_string(), flush=True)

    TABLES.mkdir(exist_ok=True)
    tab.to_csv(TABLES / "model_mixing.csv", index=False)
    pm.to_csv(TABLES / "model_mixing_by_model.csv", index=False)
    rates = pd.DataFrame({"afr": afr, "prevalence": prev}).rename_axis("model").reset_index()
    rates.to_csv(TABLES / "model_mixing_rates.csv", index=False)
    res = {"date": str(ls.END.date()), "drives": int(len(d)), "pods": int(len(pods)), "full_tomes": int(base.tome.nunique()),
           "afr_scale": lam_scale, "check": check, "calibration": calib, "draws": DRAWS, "arrangements": tab.to_dict(orient="records"),
           "by_model_as_they_stand": stand.head(15).to_dict(orient="records"), "with_deadline": with_deadline}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    r = json.loads(OUT.read_text())
    t = pd.DataFrame(r["arrangements"])
    bm = pd.DataFrame(r["by_model_as_they_stand"]).head(10)
    fig, ax = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.1]})
    a = ax[0]
    cols = [NEUTRAL, SERIES[0], SERIES[2], SERIES[7], SERIES[3]][: len(t)]
    y = np.arange(len(t))[::-1]
    a.barh(y, 1e6 * t.top, color=cols, height=0.6)
    for yi, (_, row) in zip(y, t.iterrows()):
        a.text(1e6 * row.top + 0.1, yi, f"{1e6 * row.top:.1f} ({row.vs_as_they_stand:.0%})\n"
               f"{100 * row.modal_share:.0f}% of a tome one model", va="center", fontsize=8.5)
    a.set_yticks(y, t.arrangement)
    a.set_xlim(0, 1e6 * t.top.max() * 1.6)
    a.set(xlabel="data-loss events per million tome-years (the tree)",
          title=f"The same pods arranged four ways,\nand the worst model replaced ({r['full_tomes']:,} full tomes)")
    a = ax[1]
    y = np.arange(len(bm))[::-1]
    a.barh(y, 100 * bm.total / pd.DataFrame(r["arrangements"]).fleet_events_per_year.iloc[0], color=SERIES[3], height=0.6)
    for yi, (_, row) in zip(y, bm.iterrows()):
        a.text(100 * row.total / t.fleet_events_per_year.iloc[0] + 0.4, yi,
               f"{row.tomes:,} tomes, {1e6 * row.top:.1f} per million", va="center", fontsize=8.5)
    a.set_yticks(y, bm.model, fontsize=8.5)
    a.set_xlim(0, 100 * (bm.total / t.fleet_events_per_year.iloc[0]).max() * 1.6)
    a.set(xlabel="% of the fleet's data-loss frequency, as they stand",
          title="Where the risk sits today\ntomes by their main model")
    fig.tight_layout()
    save(fig, "76_model_mixing")


if __name__ == "__main__":
    main()

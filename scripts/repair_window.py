"""How long a tome runs short a drive: the measured repair window, and what it does to the 17+3 loss rate.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/repair_window.py      # after location_study.py
    PYTHONPATH=src python scripts/repair_window.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/repair_window.py --figure

The redundancy model (bbrel.redundancy) took the rebuild time as a scenario: 1, 3 or 7 days. From July 2023 the
data says where each drive sat, so for every failed drive the window until a new drive starts reporting in the same
(datacenter, vault, pod, slot) is measured. The new drive then has to be filled from the other 19 drives of the
tome, which the data doesn't show: writing a whole 16-24 TB drive at its sustained rate takes about a day at the
least, so that is added as a scenario (0, 1 and 3 days).

A failure whose slot never gets a new drive in the data is censored where the pod stops reporting or the data ends,
and the windows are summarized by Kaplan-Meier: quantiles, and the mean restricted to 365 days.

Only the mean matters for the loss rate. A tome is a finite-source loss system (each drive up for an exponential
time at its failure rate, then down for a window drawn from any distribution); its stationary distribution, and so
the rate at which a failure finds m drives already down, depends on the window only through its mean (Engset
insensitivity; it still holds with the dependence factor kappa, which makes the failure rate depend on the number
down). That is checked here by simulation, at failure rates high enough to count the events, with the windows drawn
from the measured distribution against exponential windows of the same mean.

Writes reports/repair_window.json and reports/tables/repair_window_*.csv; figure 68.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import location_study as ls  # noqa: E402

from bbrel import redundancy  # noqa: E402

TABLES = ls.TABLES
HORIZON = 365                 # days: the Kaplan-Meier mean is restricted to a year
SLACK = 2                     # a new drive starting up to 2 days before the failed one's last day still replaces it
FILL_DAYS = (0, 1, 3)         # writing the new drive from the rest of the tome, on top of the window
ASSUMED = (1, 3, 7)           # the rebuild scenarios of the redundancy study
CHECK_DAY = "2026-06-15"      # the day the fleet's tomes are counted


def windows(s: pd.DataFrame) -> pd.DataFrame:
    """One row per failure: days until a new drive starts in its slot (window), or the days it was followed with
    none (censored), with what it is grouped by."""
    key = ["vault_id", "pod_id", "slot"]
    f = s[s.failed].copy()
    pod_end = s.groupby(["vault_id", "pod_id"]).last_day.max().rename("pod_end")
    f = f.join(pod_end, on=["vault_id", "pod_id"])
    # pod refreshes: arrivals in a pod-week, to tell a single replacement from a slot refilled in a refresh
    a = s[["vault_id", "pod_id", "first_day"]].assign(week=s.first_day.dt.to_period("W"))
    wk = a.groupby(["vault_id", "pod_id", "week"]).size().rename("pod_arrivals_week")
    nxt = s[key + ["first_day", "serial_number"]].rename(columns={"first_day": "next_first",
                                                                  "serial_number": "next_serial"})
    f["probe"] = f.fail_day - pd.Timedelta(SLACK, "D")
    f = pd.merge_asof(f.sort_values("probe"), nxt.sort_values("next_first"), left_on="probe", right_on="next_first",
                      by=key, direction="forward", allow_exact_matches=True)
    # merge_asof can land on the failed drive itself if it started within the slack of its own failure
    own = f.next_serial == f.serial_number
    if own.any():
        later = nxt.merge(f.loc[own, key + ["serial_number", "fail_day"]], on=key)
        later = later[(later.next_serial != later.serial_number) & (later.next_first >= later.fail_day - pd.Timedelta(SLACK, "D"))]
        first = later.sort_values("next_first").drop_duplicates("serial_number").set_index("serial_number")
        f.loc[own, "next_first"] = f.loc[own, "serial_number"].map(first.next_first).to_numpy()
        f.loc[own, "next_serial"] = f.loc[own, "serial_number"].map(first.next_serial).to_numpy()
    f["replaced"] = f.next_first.notna()
    end = np.minimum(f.pod_end, ls.END)
    f["days"] = np.where(f.replaced, (f.next_first - f.fail_day).dt.days.clip(lower=0), (end - f.fail_day).dt.days)
    f["week"] = f.next_first.dt.to_period("W")
    f = f.join(wk, on=["vault_id", "pod_id", "week"])
    f["in_refresh"] = f.replaced & (f.pod_arrivals_week >= ls.REFRESH)
    f["k_pod"] = f.groupby(["vault_id", "pod_id", "fail_day"]).serial_number.transform("size")
    f["year"] = f.fail_day.dt.year
    f["weekday"] = np.where(f.fail_day.dt.dayofweek >= 4, "Fri-Sun", "Mon-Thu")
    f["pod_event"] = np.where(f.k_pod >= 2, "with others in the pod that day", "alone")
    return f[["serial_number", "model", "datacenter", "vault_id", "vault_raw", "pod_id", "slot", "pod_size", "fail_day",
              "replaced", "days", "in_refresh", "k_pod", "year", "weekday", "pod_event"]].reset_index(drop=True)


def km(days: np.ndarray, event: np.ndarray, horizon: int = HORIZON) -> pd.DataFrame:
    """Kaplan-Meier on whole days: S(t) = P(window > t), t = 0..horizon, with Greenwood standard errors."""
    t = np.arange(horizon + 1)
    d = np.bincount(np.minimum(days[event], horizon + 1), minlength=horizon + 2)[: horizon + 1]
    c = np.bincount(np.minimum(days[~event], horizon + 1), minlength=horizon + 2)[: horizon + 1]
    n_at = len(days) - np.concatenate([[0], np.cumsum(d + c)[:-1]])
    h = np.where(n_at > 0, d / np.maximum(n_at, 1), 0)
    S = np.cumprod(1 - h)
    gw = np.cumsum(np.where(n_at > d, d / np.maximum(n_at * (n_at - d), 1), 0))
    return pd.DataFrame({"day": t, "at_risk": n_at, "events": d, "censored": c, "S": S, "se": S * np.sqrt(gw)})


def summary(k: pd.DataFrame) -> dict:
    """Restricted mean (days, to the horizon), quantiles and the share replaced within a few days."""
    S = k.S.to_numpy()
    q = lambda p: int(np.argmax(S <= 1 - p)) if (S <= 1 - p).any() else None  # noqa: E731
    return {"mean_days": float(S[:-1].sum()), "median_days": q(0.5), "p90_days": q(0.9), "p99_days": q(0.99),
            **{f"replaced_within_{d}d": float(1 - S[d]) for d in (0, 1, 3, 7, 14, 30)},
            "not_replaced_by_horizon": float(S[-1])}


def by_group(f: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for g, x in f.groupby(col):
        sm = summary(km(x.days.to_numpy(int), x.replaced.to_numpy(bool)))
        rows.append({"group": col, "value": str(g), "failures": len(x), "replaced": int(x.replaced.sum()), **sm})
    return pd.DataFrame(rows)


def draw_windows(k: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
    """Windows (days) drawn from the Kaplan-Meier distribution, with the mass past the horizon at the horizon;
    uniform within the day, so a same-day replacement is 0-1 days."""
    F = 1 - k.S.to_numpy()
    u = rng.random(n)
    day = np.searchsorted(F, u, side="left").astype(float)
    return np.minimum(day, HORIZON) + rng.random(n)


def insensitivity_check(k: pd.DataFrame, n: int = 20, rho: float = 0.02, cycles: int = 200_000, seed: int = 0) -> dict:
    """Simulated rate at which a failure finds j drives down, with the measured windows and with exponential ones
    of the same mean, against the Engset formula. Up times are exponential with mean U = W / rho days."""
    rng = np.random.default_rng(seed)
    W = float(draw_windows(k, 2_000_000, np.random.default_rng(seed + 1)).mean())
    U = W / rho
    out = {"drives": n, "mean_window_days": W, "mean_up_days": U, "cycles_per_drive": cycles}
    for name in ("measured", "exponential"):
        up = rng.exponential(U, (n, cycles))
        dn = draw_windows(k, n * cycles, rng).reshape(n, cycles) if name == "measured" else rng.exponential(W, (n, cycles))
        start = np.cumsum(up + dn, axis=1) - dn            # each failure's time
        t = np.concatenate([start.ravel(), (start + dn).ravel()])
        step = np.concatenate([np.ones(start.size, int), -np.ones(start.size, int)])
        o = np.argsort(t, kind="stable")
        T = float(start[:, -1].min())                      # all drives still being followed
        t, step = t[o], step[o]
        down = np.cumsum(step) - step                      # number down just before each event
        arr = (step == 1) & (t < T)
        out[name] = {f"found_{j}_down_per_drive_year": float((down[arr] == j).sum() / (n * T / 365.25))
                     for j in (1, 2, 3)}
    # Engset: pi_j proportional to C(n, j) rho^j; a failure arrives at rate (n - j) / U in state j
    w = np.array([np.prod([(n - i) * rho / (i + 1) for i in range(j)]) for j in range(n + 1)])
    pi = w / w.sum()
    out["engset"] = {f"found_{j}_down_per_drive_year": float(pi[j] * (n - j) / U * 365.25 / n) for j in (1, 2, 3)}
    return out


def tomes_in_service(s: pd.DataFrame, day: str = CHECK_DAY) -> int:
    d = s[(s.first_day <= day) & (s.last_day >= day)]
    t = d.groupby(["vault_id", "slot"]).pod_id.nunique()
    return int((t >= 17).sum())


def loss(afr: float, kappa: dict, mean_days: float, by_dc: pd.DataFrame, n_tomes: int) -> pd.DataFrame:
    k, m = redundancy.LAYOUTS["17+3"]
    rows = []
    cases = [("assumed", f"{W} day{'s' if W > 1 else ''}", float(W)) for W in ASSUMED]
    cases += [("measured", f"window + {x} d fill", mean_days + x) for x in FILL_DAYS]
    cases += [("measured, by datacenter", f"{r.value}, window + 1 d fill", r.mean_days + 1) for r in by_dc.itertuples()]
    for kind, label, W in cases:
        base = redundancy.loss_rate(k + m, m, afr, W)
        for kn in ("est", "lo", "hi"):
            r = redundancy.loss_rate(k + m, m, afr, W, dependence=kappa[kn])
            rows.append({"case": kind, "label": label, "degraded_days": W, "kappa": kn, "kappa_value": kappa[kn],
                         "loss_per_tome_year": r, "independent": base, "fleet_tomes": n_tomes,
                         "fleet_losses_per_year": r * n_tomes, "years_per_fleet_loss": 1 / (r * n_tomes)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    s = ls.stints()
    f = windows(s)
    k = km(f.days.to_numpy(int), f.replaced.to_numpy(bool))
    overall = summary(k)
    print(f"{len(f):,} failures, {f.replaced.sum():,} replaced in the slot; " + json.dumps(overall), flush=True)
    groups = pd.concat([by_group(f, c) for c in ("datacenter", "year", "weekday", "pod_event", "pod_size")])
    print(groups.round(3).to_string(), flush=True)
    single = f[~f.in_refresh | ~f.replaced]
    k_single = km(single.days.to_numpy(int), single.replaced.to_numpy(bool))
    loc = json.loads(Path("reports/location.json").read_text())
    afr = loc["data_loss"]["afr"]
    kappa = loc["common_cause"]["kappa_tome"]
    n_tomes = tomes_in_service(s)
    dl = loss(afr, kappa, overall["mean_days"], groups[groups.group == "datacenter"], n_tomes)
    print(dl[dl.kappa == "est"].to_string(), flush=True)
    chk = insensitivity_check(k)
    print(json.dumps(chk, indent=1), flush=True)
    TABLES.mkdir(exist_ok=True)
    f.to_csv(TABLES / "repair_window_failures.csv", index=False)
    k.to_csv(TABLES / "repair_window_km.csv", index=False)
    groups.to_csv(TABLES / "repair_window_groups.csv", index=False)
    dl.to_csv(TABLES / "repair_window_loss.csv", index=False)
    res = {"failures": int(len(f)), "replaced_in_slot": int(f.replaced.sum()),
           "replaced_in_a_refresh": int(f.in_refresh.sum()), "slack_days": SLACK, "horizon_days": HORIZON,
           "overall": overall, "without_refresh_refills": summary(k_single), "afr": afr, "kappa_tome": kappa,
           "tomes_in_service": n_tomes, "tomes_counted_on": CHECK_DAY, "fill_days": list(FILL_DAYS),
           "insensitivity": chk,
           "loss_at_measured_window_plus_1d": dl[(dl.case == "measured") & (dl.label == "window + 1 d fill")]
           .set_index("kappa").loss_per_tome_year.to_dict()}
    Path("reports/repair_window.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    figure()


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT, TEXT_2, save, setup
    setup()
    k = pd.read_csv(TABLES / "repair_window_km.csv")
    g = pd.read_csv(TABLES / "repair_window_groups.csv")
    dl = pd.read_csv(TABLES / "repair_window_loss.csv")
    res = json.loads(Path("reports/repair_window.json").read_text())
    fig, ax = plt.subplots(2, 2, figsize=(13.6, 9.6))
    pal = SERIES

    a = ax[0, 0]
    kk = k[k.day <= 60]
    a.step(kk.day, 100 * (1 - kk.S), where="post", color=pal[0], lw=2)
    a.fill_between(kk.day, 100 * (1 - kk.S - 1.96 * kk.se), 100 * (1 - kk.S + 1.96 * kk.se), step="post",
                   color=pal[0], alpha=0.2, lw=0)
    o = res["overall"]
    for d in (1, 3, 7, 14):
        v = 100 * o[f"replaced_within_{d}d"]
        a.annotate(f"{v:.0f}% by day {d}", (d, v), xytext=(d + 3, v - 9), fontsize=9,
                   arrowprops=dict(arrowstyle="-", lw=0.6, color=TEXT_2))
    a.set(xlabel="days from the failure", ylabel="% of failed drives replaced in the slot", ylim=(0, 100),
          title=f"A new drive in the slot: median {o['median_days']} d, mean {o['mean_days']:.1f} d "
                f"(to {res['horizon_days']} d)")

    a = ax[0, 1]
    gd = g[g.group == "datacenter"].sort_values("mean_days")
    gy = g[g.group == "year"]
    gw = g[g.group == "weekday"]
    gp = g[g.group == "pod_event"]
    lab = [f"{v}" for v in gd.value] + [""] + [f"failed {v}" for v in gy.value] + [""] + \
          [f"failed {v}" for v in gw.value] + [""] + [f"{v}" for v in gp.value]
    vals = list(gd.mean_days) + [np.nan] + list(gy.mean_days) + [np.nan] + list(gw.mean_days) + [np.nan] + \
        list(gp.mean_days)
    meds = list(gd.median_days) + [np.nan] + list(gy.median_days) + [np.nan] + list(gw.median_days) + [np.nan] + \
        list(gp.median_days)
    y = np.arange(len(vals))[::-1]
    a.barh(y, vals, color=pal[1], alpha=0.85)
    for yi, v, md in zip(y, vals, meds):
        if np.isfinite(v):
            a.text(v + 0.3, yi, f"{v:.1f} d (median {md:.0f})", va="center", fontsize=8.5)
    a.set_yticks(y, lab, fontsize=8.5)
    a.set(xlabel="mean days to a new drive (Kaplan-Meier, to 365 d)", title="By datacenter, year, weekday, pod event",
          xlim=(0, max(v for v in vals if np.isfinite(v)) * 1.45))

    a = ax[1, 0]
    ins = res["insensitivity"]
    j = np.arange(1, 4)
    w = 0.27
    for i, (name, col) in enumerate((("measured", pal[0]), ("exponential", pal[2]), ("engset", NEUTRAL))):
        v = [ins[name][f"found_{x}_down_per_drive_year"] for x in j]
        a.bar(j + (i - 1) * w, v, w, color=col, label={"measured": "simulated, measured windows",
                                                        "exponential": "simulated, exponential windows",
                                                        "engset": "Engset formula (mean only)"}[name])
    a.set_yscale("log")
    a.set_xticks(j, [f"{x} already down" for x in j])
    a.set(ylabel="failures per drive-year that find them",
          title=f"Only the mean window matters ({ins['drives']} drives, windows {ins['mean_window_days']:.1f} d, "
                f"up {ins['mean_up_days']:.0f} d)")
    a.legend(fontsize=8.5, loc="upper right")

    a = ax[1, 1]
    d = dl[dl.case.isin(["assumed", "measured"])]
    e = d[d.kappa == "est"].reset_index(drop=True)
    lo = d[d.kappa == "lo"].reset_index(drop=True)
    hi = d[d.kappa == "hi"].reset_index(drop=True)
    x = np.arange(len(e))
    cols = [NEUTRAL if c == "assumed" else pal[0] for c in e.case]
    a.bar(x, e.loss_per_tome_year, color=cols)
    a.errorbar(x, e.loss_per_tome_year, yerr=[e.loss_per_tome_year - lo.loss_per_tome_year,
                                             hi.loss_per_tome_year - e.loss_per_tome_year],
               fmt="none", ecolor=TEXT, lw=1, capsize=3)
    a.set_yscale("log")
    a.set_xticks(x, [f"measured\n{l_.replace('window ', '')}\n= {w_:.1f} d" if c == "measured" else f"assumed\n{l_}"
                     for l_, w_, c in zip(e.label, e.degraded_days, e.case)], fontsize=8.5)
    for xi, r in e.iterrows():
        a.text(xi, hi.loss_per_tome_year[xi] * 1.3, f"{r.loss_per_tome_year:.1e}\n1 in {r.years_per_fleet_loss:,.0f} y",
               ha="center", va="bottom", fontsize=7.8)
    a.set(ylabel="17+3 data-loss events per tome-year (with kappa)",
          title=f"Loss with the measured window ({res['tomes_in_service']:,} tomes in the fleet)")
    a.set_ylim(top=e.loss_per_tome_year.max() * 30)
    fig.tight_layout()
    save(fig, "68_repair_window")


if __name__ == "__main__":
    main()

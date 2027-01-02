"""Where drives sit: the pod slot as a repairable system, and common-cause failures in the vault.

    PYTHONPATH=src python -m bbrel.location                              # load vault, pod and slot (about 20 min)
    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/location_study.py
    PYTHONPATH=src python scripts/location_study.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/location_study.py --figure

Data: every data drive's stints at a (vault, pod, slot), 1 July 2023 to 30 September 2026 (bbrel.location). A vault
is 20 pods; a tome, the 20 drives sharing a slot number across them, holds a file's 17+3 shards. On the day a drive
fails its slot is often blank, so a slotless stint is folded into the same drive's slotted stint at that pod.
Vault ids are reused across datacenters, so a vault is (datacenter, vault_id) throughout (rekey).

Common cause. Pairs of failures are counted by how many days apart they are (the lag), for drives in the same slot
(consecutive occupants), the same tome in other pods, the same pod in other slots, and the same vault elsewhere, and
for a control: the same drive model and datacenter in another vault. A shared frailty (one batch failing more
often) raises the pair density at every lag; a shared shock or a failure during a rebuild raises it only at short
lags. So each group's density is divided by its own density at lags of 31 to 180 days (after the window's
triangle correction), and the short-lag ratio of the tome over the control's is the dependence factor kappa: how
much more likely a tome drive is to fail in the days after another one did, beyond the batch frailty and the
fleet-wide clusters the redundancy model already has. Intervals: 500 replicates resampling vaults.

Repairable slot. Each drive that arrives in a slot after the start (a stint starting after 7 July 2023) is matched
to the slot's previous occupant. Replacements after a failure are compared with those after a drive left without
failing, with a Poisson model of failures on drive-days adjusted for drive model, age and datacenter, and with
standard errors clustered by vault. Pod refreshes (10 or more arrivals in a pod within a week) are left out. The
expected failures of each drive come from the model x age-year rates of the same data; with them, slot position
and pod differences are tested, and a Laplace trend test runs on each pod's failure times on the scale of its own
expected failures.

Writes reports/location.json and reports/tables/location_*.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bbrel import location, redundancy  # noqa: E402

TABLES = Path("reports/tables")
MERGED = location.OUT / "stints_merged.parquet"
START, END = pd.Timestamp("2023-07-01"), pd.Timestamp("2026-09-30")
LAG_BINS = [0, 1, 2, 4, 8, 15, 31, 61, 121, 181]
LAG_LABELS = ["0", "1", "2-3", "4-7", "8-14", "15-30", "31-60", "61-120", "121-180"]
BASE = ["31-60", "61-120", "121-180"]
SHORT = ["0", "1", "2-3", "4-7"]
GROUPS = ["same slot", "same tome", "same pod", "same vault", "control"]
B = 500
REFRESH = 10            # arrivals in one pod within a week that make a refresh
ARRIVAL_AFTER = START + pd.Timedelta(6, "D")
REBUILD_DAYS = (1, 3, 7)
HISTORY = sorted(Path("data/history").glob("data_Q*_202[3-6].parquet"))


def con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute(f"SET threads={os.environ.get('BBREL_DUCKDB_THREADS', 16)}; "
              f"SET memory_limit='{os.environ.get('BBREL_DUCKDB_MEMORY', '32GB')}'")
    return c


def merge() -> None:
    """Fold each slotless stint into the same drive's slotted stint at the same pod nearest in time."""
    c = con()
    c.execute(f"""COPY (
    WITH raw AS (SELECT * FROM '{location.source('stints.parquet')}'),
    slotted AS (SELECT row_number() OVER () AS id, * FROM raw WHERE slot IS NOT NULL),
    nul AS (SELECT * FROM raw WHERE slot IS NULL),
    m AS (SELECT n.*, t.id, row_number() OVER (PARTITION BY n.serial_number, n.vault_id, n.pod_id, n.first_day
            ORDER BY least(abs(date_diff('day', t.last_day, n.first_day)), abs(date_diff('day', n.last_day, t.first_day)))) rk
          FROM nul n JOIN slotted t USING (serial_number, vault_id, pod_id)),
    agg AS (SELECT id, min(first_day) f, max(last_day) l, sum("days") d, min(fail_day) fd FROM m WHERE rk = 1 GROUP BY id)
    SELECT s.serial_number, s.model, s.capacity_bytes, s.datacenter, s.cluster_id, s.vault_id, s.pod_id, s.slot,
           least(s.first_day, coalesce(a.f, s.first_day)) AS first_day, greatest(s.last_day, coalesce(a.l, s.last_day)) AS last_day,
           s."days" + coalesce(a.d, 0) AS ndays, coalesce(least(s.fail_day, a.fd), s.fail_day, a.fd) AS fail_day,
           CASE WHEN s.first_poh > 0 AND s.first_poh < 15 * 8766 THEN s.first_poh / 8766 END AS age0
    FROM slotted s LEFT JOIN agg a USING (id)) TO '{MERGED}' (FORMAT parquet, COMPRESSION zstd)""")
    raw = c.execute(f"SELECT count(*) FILTER (WHERE fail_day IS NOT NULL) FROM '{location.source('stints.parquet')}'").fetchone()[0]
    kept = c.execute(f"SELECT count(*) FILTER (WHERE fail_day IS NOT NULL) FROM '{MERGED}'").fetchone()[0]
    print(f"merged: {kept:,} of {raw:,} failures keep a slot", flush=True)


def stints() -> pd.DataFrame:
    s = con().sql(f"SELECT * FROM '{MERGED}'").df()
    for col in ("first_day", "last_day", "fail_day"):
        s[col] = pd.to_datetime(s[col])
    s["failed"] = s.fail_day.notna()
    s = rekey(s)
    s["pod_size"] = s.groupby(["vault_id", "pod_id"]).slot.transform("max") + 1
    return s


def rekey(s: pd.DataFrame) -> pd.DataFrame:
    """Vault ids are reused across datacenters (vault 1000 runs in iad1, sac0 and yyz1 at once), so the vault is
    (datacenter, vault_id). A stint without a datacenter takes its drive's, or else its pod's. vault_id becomes a
    key unique across datacenters; the published id stays in vault_raw."""
    s = s.copy()
    s["datacenter"] = s.datacenter.fillna(s.groupby("serial_number").datacenter.transform("first"))
    s["datacenter"] = s.datacenter.fillna(s.groupby(["cluster_id", "vault_id", "pod_id"]).datacenter.transform("first"))
    s = s[s.datacenter.notna()].copy()
    s["vault_raw"] = s.vault_id
    dc = {d: i for i, d in enumerate(sorted(s.datacenter.unique()))}
    s["vault_id"] = s.datacenter.map(dc) * 10_000 + s.vault_id
    return s


def structure(s: pd.DataFrame) -> dict:
    d = s[(s.first_day <= "2025-01-15") & (s.last_day >= "2025-01-15")]
    modal = lambda keys: float(d.groupby(keys + ["model"]).size().groupby(level=list(range(len(keys)))).agg(  # noqa: E731
        lambda x: x.max() / x.sum()).mean())
    pods = d.groupby(["vault_id", "pod_id"]).size()
    return {"date": "2025-01-15", "vaults": int(d.vault_id.nunique()), "pods": int(len(pods)),
            "pods_per_vault": d.groupby("vault_id").pod_id.nunique().value_counts().to_dict(),
            "drives_per_pod": {int(k): int(v) for k, v in pods.value_counts().head(6).items()},
            "drives_per_tome_median": float(d.groupby(["vault_id", "slot"]).size().median()),
            "modal_model_share": {"tome": modal(["vault_id", "slot"]), "pod": modal(["vault_id", "pod_id"]),
                                  "vault": modal(["vault_id"])},
            "stints": int(len(s)), "drives": int(s.serial_number.nunique()), "failures": int(s.failed.sum()),
            "drive_years": float(s.ndays.sum() / 365.25)}


# ---------------------------------------------------------------- common cause

def pairs(f: pd.DataFrame) -> pd.DataFrame:
    """All pairs of failures of the same model and datacenter up to 180 days apart, with their relation."""
    c = con()
    c.register("f", f[["serial_number", "model", "datacenter", "vault_id", "pod_id", "slot", "t"]])
    p = c.execute("""SELECT a.vault_id AS va, b.vault_id AS vb, abs(a.t - b.t) AS lag,
                        a.vault_id = b.vault_id AS sv, a.pod_id = b.pod_id AS sp, a.slot = b.slot AS ss
                 FROM f a JOIN f b ON a.model = b.model AND a.datacenter IS NOT DISTINCT FROM b.datacenter
                                  AND a.serial_number < b.serial_number AND abs(a.t - b.t) < 181""").df()
    p["grp"] = np.select([p.sv & p.sp & p.ss, p.sv & p.ss, p.sv & p.sp, p.sv],
                         ["same slot", "same tome", "same pod", "same vault"], "control")
    p["bin"] = pd.cut(p.lag, LAG_BINS, right=False, labels=LAG_LABELS).cat.codes
    return p


def lag_ratios(counts: np.ndarray, T: int) -> np.ndarray:
    """counts: (groups, bins). Density per lag-day after the triangle correction, over the base lags' density."""
    width = np.diff(LAG_BINS)
    mid = np.array([(lo + hi - 1) / 2 for lo, hi in zip(LAG_BINS[:-1], LAG_BINS[1:])])
    dens = counts / (width * (T - mid) / T)
    base = dens[:, [LAG_LABELS.index(b) for b in BASE]].mean(axis=1, keepdims=True)
    return dens / base


def short_ratio(r: np.ndarray) -> np.ndarray:
    """Each group's ratio over lags 0-7 days, averaged per lag-day."""
    k = [LAG_LABELS.index(b) for b in SHORT]
    width = np.diff(LAG_BINS)[k]
    return (r[:, k] * width).sum(axis=1) / width.sum()


def common_cause(s: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    f = s[s.failed].copy()
    f["t"] = (f.fail_day - START).dt.days
    T = int((END - START).days) + 1
    p = pairs(f)
    gi = {g: i for i, g in enumerate(GROUPS)}
    p["g"] = p.grp.map(gi)

    cell = p.g.to_numpy() * len(LAG_LABELS) + p.bin.to_numpy()
    sv = p.sv.to_numpy()

    def table(pp: pd.DataFrame, w_same: np.ndarray | None = None, w_ctrl: np.ndarray | None = None) -> np.ndarray:
        wt = None if w_same is None else np.where(sv, w_same, w_ctrl)
        return np.bincount(cell, wt, minlength=len(GROUPS) * len(LAG_LABELS)).reshape(len(GROUPS), len(LAG_LABELS))

    counts = table(p)
    ratio = lag_ratios(counts, T)
    sr = short_ratio(ratio)
    # vault bootstrap: a vault drawn k times weights its within-vault pairs by k and a cross-vault pair by k_a * k_b
    rng = np.random.default_rng(seed)
    vaults = np.sort(f.vault_id.unique())
    vi = {v: i for i, v in enumerate(vaults)}
    ia, ib = p.va.map(vi).to_numpy(), p.vb.map(vi).to_numpy()
    reps_r, reps_s = [], []
    for _ in range(B):
        k = rng.multinomial(len(vaults), np.full(len(vaults), 1 / len(vaults)))
        c_ = table(p, k[ia].astype(float), (k[ia] * k[ib]).astype(float))
        r_ = lag_ratios(c_, T)
        reps_r.append(r_)
        reps_s.append(short_ratio(r_))
    reps_r, reps_s = np.array(reps_r), np.array(reps_s)
    rows = []
    for g, i in gi.items():
        for j, lb in enumerate(LAG_LABELS):
            rows.append({"group": g, "lag": lb, "pairs": int(counts[i, j]), "ratio": ratio[i, j],
                         "lo": np.nanquantile(reps_r[:, i, j], 0.025), "hi": np.nanquantile(reps_r[:, i, j], 0.975)})
    lag = pd.DataFrame(rows)
    kappa = reps_s[:, gi["same tome"]] / reps_s[:, gi["control"]]
    pod_k = reps_s[:, gi["same pod"]] / reps_s[:, gi["control"]]
    out = {"lag_days_short": "0-7", "base_lags": "31-180",
           "short_ratio": {g: {"est": float(sr[i]), "lo": float(np.quantile(reps_s[:, i], 0.025)),
                               "hi": float(np.quantile(reps_s[:, i], 0.975))} for g, i in gi.items()},
           "kappa_tome": {"est": float(sr[gi["same tome"]] / sr[gi["control"]]), "lo": float(np.quantile(kappa, 0.025)),
                          "hi": float(np.quantile(kappa, 0.975))},
           "kappa_pod": {"est": float(sr[gi["same pod"]] / sr[gi["control"]]), "lo": float(np.quantile(pod_k, 0.025)),
                         "hi": float(np.quantile(pod_k, 0.975))},
           "same_day_ratio": {g: float(ratio[i, 0]) for g, i in gi.items()}}
    return lag, out


def second_failure(s: pd.DataFrame) -> pd.DataFrame:
    """Per failure: the chance another drive of its tome (other pods) fails within w days after it, observed,
    against the same drives' background from the base lags."""
    c = con()
    f = s[s.failed][["serial_number", "vault_id", "pod_id", "slot", "fail_day"]]
    c.register("f", f.assign(fail_day=f.fail_day.dt.date))
    rows = []
    n = len(f)
    for w in (1, 3, 7, 14):
        obs = c.execute(f"""SELECT count(*) FROM f a WHERE EXISTS (SELECT 1 FROM f b WHERE b.vault_id = a.vault_id
                         AND b.slot = a.slot AND b.pod_id <> a.pod_id AND b.fail_day > a.fail_day
                         AND b.fail_day <= a.fail_day + INTERVAL {w} DAY)""").fetchone()[0]
        bg = c.execute(f"""SELECT count(*) FROM f a JOIN f b ON b.vault_id = a.vault_id AND b.slot = a.slot
                        AND b.pod_id <> a.pod_id AND b.fail_day > a.fail_day + INTERVAL 30 DAY
                        AND b.fail_day <= a.fail_day + INTERVAL 180 DAY""").fetchone()[0]
        # background events per failure over the w days after it, from the 31-180-day lags, triangle-corrected
        T = (END - START).days + 1
        dens = bg / (150 * (T - 105) / T)
        exp_ = dens * w * (T - w / 2) / T / n
        afr = s.failed.sum() / (s.ndays.sum() / 365.25)
        rows.append({"window_days": w, "failures": n, "followed_by_tome_failure": obs, "observed_share": obs / n,
                     "background_share": 1 - np.exp(-exp_), "ratio": (obs / n) / (1 - np.exp(-exp_)),
                     "independent_fleet_share": 1 - np.exp(-19 * afr * w / 365.25)})
    return pd.DataFrame(rows)


def pod_events(s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Same-pod same-day failures: sizes, the share silent before, SMART warnings a week before, weekday."""
    c = con()
    f = s[s.failed][["serial_number", "model", "vault_id", "pod_id", "slot", "fail_day"]].copy()
    f["k_pod"] = f.groupby(["vault_id", "pod_id", "fail_day"]).serial_number.transform("size")
    c.register("f", f.assign(fail_day=f.fail_day.dt.date))
    lst = "[" + ", ".join(f"'{p}'" for p in HISTORY) + "]"
    h = c.sql(f"""SELECT f.serial_number,
                    max(h.date) FILTER (WHERE h.date < f.fail_day) AS last_before,
                    arg_max(coalesce(h.reallocated_sectors, 0) > 0 OR coalesce(h.pending_sectors, 0) > 0
                            OR coalesce(h.offline_uncorrectable, 0) > 0 OR coalesce(h.reported_uncorrectable, 0) > 0,
                            h.date) FILTER (WHERE h.date <= f.fail_day - 7) AS warned_week_before
                  FROM f JOIN read_parquet({lst}, union_by_name=true) h
                    ON h.serial_number = f.serial_number AND h.date BETWEEN f.fail_day - 60 AND f.fail_day
                  GROUP BY 1""").df()
    f = f.merge(h, on="serial_number", how="left")
    f["silent"] = (f.fail_day - pd.to_datetime(f.last_before)).dt.days.sub(1).fillna(60)
    f["multi"] = f.k_pod >= 2
    f["dow"] = f.fail_day.dt.dayofweek
    tab = f.groupby("multi").agg(failures=("serial_number", "size"), silent_3d=("silent", lambda x: (x >= 3).mean()),
                                 warned_week_before=("warned_week_before", "mean"),
                                 weekend=("dow", lambda x: (x >= 5).mean())).reset_index()
    sizes = f.drop_duplicates(["vault_id", "pod_id", "fail_day"]).k_pod.value_counts().sort_index()
    # independence: pod-days x C(drives, 2) x daily failure probability squared
    pd_ = con().sql(f"SELECT drives FROM '{location.source('pod_days.parquet')}'").df().drives.to_numpy(float)
    p_day = len(f) / s.ndays.sum()
    exp_pairs = float((pd_ * (pd_ - 1) / 2).sum() * p_day ** 2)
    obs_pairs = int(sum(k * (k - 1) / 2 * v for k, v in sizes.items()))
    return tab, {"events_by_size": {int(k): int(v) for k, v in sizes.items()}, "same_day_pairs": obs_pairs,
                 "same_day_pairs_if_independent": exp_pairs}


def data_loss(afr: float, kappa: dict) -> pd.DataFrame:
    rows = []
    k, m = redundancy.LAYOUTS["17+3"]
    for W in REBUILD_DAYS:
        base = redundancy.loss_rate(k + m, m, afr, W)
        for name in ("est", "lo", "hi"):
            r = redundancy.loss_rate(k + m, m, afr, W, dependence=kappa[name])
            rows.append({"layout": "17+3", "afr": afr, "rebuild_days": W, "kappa": name, "kappa_value": kappa[name],
                         "loss_per_group_year": r, "independent": base, "ratio": r / base})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- repairable slot

def expected(s: pd.DataFrame) -> pd.DataFrame:
    """Expected failures per stint from model x age-year rates of the same data (internal standardization)."""
    s = s.copy()
    s["age_known"] = s.age0.notna()
    s["age0"] = s.age0.fillna(s.groupby("model").age0.transform("median")).fillna(s.age0.median())
    span = ((s.last_day - s.first_day).dt.days + 1).clip(lower=1)
    s["scale"] = s.ndays / span
    pieces = []
    for b in range(0, 15):
        lo = np.clip(b - s.age0, 0, None) * 365.25
        hi = np.clip(b + 1 - s.age0, 0, None) * 365.25
        exp_days = (np.minimum(hi, span) - np.minimum(lo, span)).clip(lower=0) * s.scale
        fail_age = s.age0 + (s.fail_day - s.first_day).dt.days / 365.25
        pieces.append(pd.DataFrame({"i": s.index, "model": s.model, "band": b, "days": exp_days,
                                    "fail": (s.failed & (fail_age >= b) & (fail_age < b + 1)).astype(int)}))
    x = pd.concat(pieces)
    x = x[x.days > 0]
    rate = x.groupby(["model", "band"]).agg(f=("fail", "sum"), d=("days", "sum"))
    rate["r"] = rate.f / rate.d
    x = x.join(rate.r, on=["model", "band"])
    s["E"] = (x.days * x.r).groupby(x.i).sum().reindex(s.index).fillna(0)
    return s


TYPES = ["after a failure", "after a drive left", "refresh or new pod"]
PIECES = [0, 30, 90, 365, 10_000]
PIECE_LABELS = ["0-29 d", "30-89 d", "90-364 d", "365+ d"]
NEW_DRIVE_Y = 0.1       # under about five weeks of power-on time at arrival


def arrivals(s: pd.DataFrame) -> pd.DataFrame:
    """Drives that arrive in a slot during the window, by what came before them there. A refresh is 10 or more
    arrivals in one pod within a week, or a pod's first fill; single replacements follow a drive that failed or
    one that left without failing (within 60 days)."""
    s = s.sort_values(["vault_id", "pod_id", "slot", "first_day"]).copy()
    g = s.groupby(["vault_id", "pod_id", "slot"])
    s["prev_failed"] = g.failed.shift()
    s["prev_last"] = g.last_day.shift()
    s["prev_model"] = g.model.shift()
    pod_start = s.groupby(["vault_id", "pod_id"]).first_day.transform("min")
    a = s[s.first_day > ARRIVAL_AFTER].copy()
    a["new_pod"] = a.prev_last.isna() & (pod_start > ARRIVAL_AFTER).loc[a.index]
    a = a[a.prev_last.notna() | a.new_pod]
    a["gap_days"] = (a.first_day - a.prev_last).dt.days
    a["week"] = a.first_day.dt.to_period("W")
    a["pod_arrivals_week"] = a.groupby(["vault_id", "pod_id", "week"]).serial_number.transform("size")
    a["refresh"] = (a.pod_arrivals_week >= REFRESH) | a.new_pod
    ok_gap = a.gap_days.between(-2, 60)       # the earlier drive gone by the new one's arrival (2 days' slack)
    a["type"] = np.select([a.refresh, a.prev_failed.astype("boolean").fillna(False).astype(bool) & ok_gap, ok_gap],
                          ["refresh or new pod", "after a failure", "after a drive left"], "other")
    a["half"] = a.first_day.dt.year.astype(str) + "H" + ((a.first_day.dt.month > 6) + 1).astype(str)
    a["dc"] = a.datacenter.fillna("unknown")
    return a[a.type != "other"]


def split_by_time(x: pd.DataFrame) -> pd.DataFrame:
    """Each arrival's follow-up in the PIECES bands of days since arrival (scaled to reported days), with its
    failure in the band it fell in."""
    span = ((x.last_day - x.first_day).dt.days + 1).clip(lower=1)
    scale = x.ndays / span
    tf = (x.fail_day - x.first_day).dt.days
    out = []
    for lo, hi, lab in zip(PIECES[:-1], PIECES[1:], PIECE_LABELS):
        d = (np.minimum(span, hi) - lo).clip(lower=0) * scale
        out.append(x.assign(piece=lab, exposure=d, y=(x.failed & (tf >= lo) & (tf < hi)).astype(int)))
    out = pd.concat(out)
    return out[out.exposure > 0]


BAD_SLOT = 3            # failures in one slot over the window that make it a bad slot (sensitivity only)


def slot_counts(s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Failures per slot against a Poisson with each slot's own expected failures."""
    from scipy import stats
    g = s.groupby(["vault_id", "pod_id", "slot"]).agg(O=("failed", "sum"), E=("E", "sum"),
                                                     datacenter=("datacenter", "first"), pod_size=("pod_size", "first"))
    g.insert(2, "models", s[s.failed.astype(bool)].groupby(["vault_id", "pod_id", "slot"]).model.nunique())      # the models that failed there
    g["models"] = g.models.fillna(0).astype(int)
    lam = (g.E * g.O.sum() / g.E.sum()).to_numpy()
    ks = range(0, int(g.O.max()) + 1)
    dist = pd.DataFrame({"failures_in_slot": list(ks), "slots": [int((g.O == k).sum()) for k in ks],
                         "expected_slots": [float(stats.poisson.pmf(k, lam).sum()) for k in ks]})
    return dist, g.reset_index()


def slot_design(a: pd.DataFrame, s: pd.DataFrame, bad: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """New drives' arrivals with the rest of their pod's observed / expected failures (lpod), and their follow-up
    split into bands of days since arrival (exposure, y, logx), for slot_memory's Poisson model."""
    pod = s.groupby(["vault_id", "pod_id"]).agg(PO=("failed", "sum"), PE=("E", "sum"))
    slot = s.groupby(["vault_id", "pod_id", "slot"]).agg(SO=("failed", "sum"), SE=("E", "sum"))
    x = a[a.age_known & (a.age0 < NEW_DRIVE_Y)].join(pod, on=["vault_id", "pod_id"]).join(
        slot, on=["vault_id", "pod_id", "slot"])
    x["pod_oe_other"] = (x.PO - x.SO) / (x.PE - x.SE).clip(lower=1e-6)
    x["lpod"] = np.log(x.pod_oe_other + 0.25)
    if bad is not None:
        x = x.merge(bad[["vault_id", "pod_id", "slot"]].assign(_bad=True), how="left",
                    on=["vault_id", "pod_id", "slot"])
        x = x[x._bad.isna()]
    d = split_by_time(x)
    d = d[d.groupby("model").y.transform("sum") > 0]
    d["logx"] = np.log(d.exposure)
    return x, d


def slot_memory(a: pd.DataFrame, s: pd.DataFrame, bad: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """New drives only. Poisson on failures per band of days since arrival, adjusted for drive model, datacenter,
    half-year of arrival and the rest of the pod's observed / expected failures (log, +0.25), standard errors
    clustered by vault; the same without the pod term beside it. With `bad`, slots listed there are left out."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    x, d = slot_design(a, s, bad)
    fit = lambda f_: smf.glm(f_, data=d, family=sm.families.Poisson(), offset=d.logx).fit(  # noqa: E731
        cov_type="cluster", cov_kwds={"groups": d.vault_id.to_numpy()})
    rhs = "C(type, Treatment('refresh or new pod')) + C(piece) + C(model) + C(dc) + C(half)"
    m0 = fit("y ~ " + rhs)
    m = fit("y ~ lpod + " + rhs)
    out = {"new_drive_years_max": NEW_DRIVE_Y, "arrivals": {t: int((x.type == t).sum()) for t in TYPES},
           "failures": {t: int(x[x.type == t].failed.sum()) for t in TYPES},
           "pod_oe_other_median": {t: float(g.pod_oe_other.median()) for t, g in x.groupby("type")},
           "pod_term_rr_per_log": float(np.exp(m.params["lpod"])), "rate_ratio_vs_refresh": {},
           "rate_ratio_vs_refresh_without_pod_term": {}}
    for t in TYPES[:2]:
        key = f"C(type, Treatment('refresh or new pod'))[T.{t}]"
        b, se = m0.params[key], m0.bse[key]
        out["rate_ratio_vs_refresh_without_pod_term"][t] = {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
                                                           "hi": float(np.exp(b + 1.96 * se))}
    for t in TYPES[:2]:
        key = f"C(type, Treatment('refresh or new pod'))[T.{t}]"
        b, se = m.params[key], m.bse[key]
        out["rate_ratio_vs_refresh"][t] = {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
                                          "hi": float(np.exp(b + 1.96 * se)), "p": float(m.pvalues[key])}
    # after a failure against after a drive left
    L = np.zeros(len(m.params))
    names = list(m.params.index)
    L[names.index(f"C(type, Treatment('refresh or new pod'))[T.{TYPES[0]}]")] = 1
    L[names.index(f"C(type, Treatment('refresh or new pod'))[T.{TYPES[1]}]")] = -1
    t_ = m.t_test(L)
    b, se = float(np.asarray(t_.effect).ravel()[0]), float(np.asarray(t_.sd).ravel()[0])
    out["failure_vs_left"] = {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)),
                              "hi": float(np.exp(b + 1.96 * se)), "p": float(np.asarray(t_.pvalue).ravel()[0])}
    rows = []
    for (t, pc), g in d.groupby(["type", "piece"]):
        rows.append({"type": t, "piece": pc, "drive_years": g.exposure.sum() / 365.25, "failures": int(g.y.sum()),
                     "afr": g.y.sum() / (g.exposure.sum() / 365.25)})
    tab = pd.DataFrame(rows)
    tab = tab.merge(x.groupby("type").agg(arrivals=("serial_number", "size"),
                                          median_age_days=("age0", lambda v: 365.25 * v.median())).reset_index(), on="type")
    out["same_model_as_before"] = {t: float((g.model == g.prev_model)[g.prev_model.notna()].mean())
                                   for t, g in x.groupby("type")}
    out["all_arrivals"] = int(len(a))
    return tab, out


def mcf_after_arrival(a: pd.DataFrame) -> pd.DataFrame:
    """Cumulative failures per new drive against days since arrival, by arrival type (a drive fails once, so this
    is the Nelson-Aalen estimate of the slot's first cycle after the arrival)."""
    x = a[a.age_known & (a.age0 < NEW_DRIVE_Y)]
    rows = []
    grid = np.arange(0, 1081, 15)
    for t, g in x.groupby("type"):
        span = ((g.last_day - g.first_day).dt.days + 1).to_numpy()
        tf = np.where(g.failed, (g.fail_day - g.first_day).dt.days, np.inf)
        for lo in grid:
            at = (span > lo).sum()
            ev = ((tf >= lo) & (tf < lo + 15)).sum()
            rows.append({"type": t, "day": int(lo), "at_risk": int(at), "events": int(ev)})
    m = pd.DataFrame(rows)
    m["hazard"] = m.events / m.at_risk.clip(lower=1)
    m["var"] = m.events / m.at_risk.clip(lower=1) ** 2
    m["mcf"] = m.groupby("type").hazard.cumsum()
    m["se"] = np.sqrt(m.groupby("type")["var"].cumsum())
    return m[m.at_risk >= 200]


def slot_position(s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from scipy import stats
    x = s[s.pod_size == 60].groupby("slot").agg(O=("failed", "sum"), E=("E", "sum"), drive_years=("ndays", "sum"))
    x["drive_years"] /= 365.25
    x["obs_exp"] = x.O / x.E
    x = x.reset_index()
    chi2 = float(((x.O - x.E) ** 2 / x.E).sum())
    # the slot's position: the row within the pod, if pods fill slots row by row in 4 rows of 15
    x["row"] = x.slot // 15
    rows = x.groupby("row")[["O", "E"]].sum()
    # pods resampled: each pod's O and E by row of 15 slots
    y = s[s.pod_size == 60].assign(row=lambda d: d.slot // 15, pod=lambda d: d.vault_id * 1000 + d.pod_id)
    po = y.pivot_table(index="pod", columns="row", values="failed", aggfunc="sum", fill_value=0).to_numpy(float)
    pe = y.pivot_table(index="pod", columns="row", values="E", aggfunc="sum", fill_value=0).to_numpy(float)
    rng = np.random.default_rng(1)
    reps = []
    for _ in range(B):
        k = rng.integers(0, len(po), len(po))
        oe = po[k].sum(0) / pe[k].sum(0)
        reps.append(oe / oe.mean())
    reps = np.array(reps)
    oe = rows.O / rows.E
    rel = oe / oe.mean()
    row_ci = {int(r): {"obs_exp": float(oe[r]), "relative": float(rel[r]), "lo": float(np.quantile(reps[:, r], 0.025)),
                       "hi": float(np.quantile(reps[:, r], 0.975))} for r in rows.index}
    back_front = reps[:, 3] / reps[:, 0]
    return x, {"pods": "60-slot", "chi2": chi2, "df": int(len(x) - 1), "p": float(stats.chi2.sf(chi2, len(x) - 1)),
               "obs_exp_range": [float(x.obs_exp.min()), float(x.obs_exp.max())], "by_row_of_15": row_ci,
               "row3_over_row0": {"est": float(rel[3] / rel[0]), "lo": float(np.quantile(back_front, 0.025)),
                                  "hi": float(np.quantile(back_front, 0.975))}}


def pods(s: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Pod frailty (method of moments on O/E) and a Laplace trend test on each pod's expected-failure clock."""
    from scipy import stats
    p = s.groupby(["vault_id", "pod_id"]).agg(O=("failed", "sum"), E=("E", "sum"), model=("model", lambda m: m.mode()[0]),
                                             models=("model", "nunique"), size=("pod_size", "first")).reset_index()
    q = p[p.E >= 2]
    r = q.O / q.E
    tau2 = float(max(((q.O - q.E) ** 2 - q.O).sum() / (q.E ** 2).sum(), 0))
    # Laplace test: each failure's time on the pod's cumulative expected scale (monthly), uniform under the null
    s = s.copy()
    months = pd.period_range(START, END, freq="M")
    m0 = s.first_day.dt.to_period("M")
    m1 = s.last_day.dt.to_period("M")
    rate = (s.E / s.ndays.clip(lower=1)).to_numpy()
    E_pm = np.zeros((len(p), len(months)))
    pi = pd.MultiIndex.from_frame(p[["vault_id", "pod_id"]])
    idx = pi.get_indexer(pd.MultiIndex.from_frame(s[["vault_id", "pod_id"]]))
    mstart = np.array([mm.start_time for mm in months])
    mend = np.array([mm.end_time.normalize() for mm in months])
    for j in range(len(months)):
        live = (m0 <= months[j]) & (m1 >= months[j])
        if not live.any():
            continue
        lo = np.maximum(s.first_day[live].to_numpy(), mstart[j])
        hi = np.minimum(s.last_day[live].to_numpy(), mend[j])
        days = ((hi - lo) / np.timedelta64(1, "D") + 1).clip(min=0)
        np.add.at(E_pm[:, j], idx[live.to_numpy()], rate[live.to_numpy()] * days)
    cumE = np.cumsum(E_pm, axis=1)
    f = s[s.failed].drop_duplicates(["vault_id", "pod_id", "fail_day"])   # one event per pod-day: removals batch
    fi = pi.get_indexer(pd.MultiIndex.from_frame(f[["vault_id", "pod_id"]]))
    fm = np.searchsorted(np.array([mm.start_time for mm in months]), f.fail_day.to_numpy(), side="right") - 1
    frac = ((f.fail_day - pd.to_datetime([months[j].start_time for j in fm])).dt.days + 0.5).to_numpy() / \
        np.array([months[j].days_in_month for j in fm])
    before = np.where(fm > 0, cumE[fi, np.maximum(fm - 1, 0)], 0)
    u = (before + frac * E_pm[fi, fm]) / cumE[fi, -1].clip(min=1e-12)
    lap = pd.DataFrame({"pod": fi, "u": u}).groupby("pod").u.agg(["sum", "size"])
    lap = lap[lap["size"] >= 3]
    z = (lap["sum"] / lap["size"] - 0.5) / np.sqrt(1 / (12 * lap["size"]))
    p["laplace_z"] = z.reindex(range(len(p))).to_numpy()
    out = {"pods": int(len(p)), "pods_E_ge_2": int(len(q)), "tau2_pod": tau2,
           "obs_exp_quantiles": {k: float(v) for k, v in r.quantile([0.1, 0.5, 0.9]).items()},
           "laplace_pods": int(z.notna().sum()), "laplace_mean_z": float(z.mean()), "laplace_sd_z": float(z.std()),
           "laplace_share_abs_gt_1_96": float((z.abs() > 1.96).mean()),
           "laplace_share_gt_1_96": float((z > 1.96).mean()), "laplace_share_lt_minus_1_96": float((z < -1.96).mean()),
           "laplace_pooled_z": float(z.sum() / np.sqrt(len(z))),
           "laplace_ks_p": float(stats.kstest(z.dropna(), "norm").pvalue)}
    return p, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--remerge", action="store_true")
    a_ = ap.parse_args()
    if a_.figure:
        return figure()
    if a_.remerge or not MERGED.exists():
        merge()
    s = expected(stints())
    res = {"structure": structure(s)}
    print(json.dumps(res["structure"], indent=1, default=str), flush=True)
    lag, cc = common_cause(s)
    lag.to_csv(TABLES / "location_lag_profile.csv", index=False)
    res["common_cause"] = cc
    print(json.dumps(cc, indent=1), flush=True)
    sf = second_failure(s)
    sf.to_csv(TABLES / "location_second_failure.csv", index=False)
    print(sf.to_string(), flush=True)
    pe, pev = pod_events(s)
    pe.to_csv(TABLES / "location_pod_events.csv", index=False)
    res["pod_events"] = pev
    print(pe.to_string(), json.dumps(pev), flush=True)
    afr = float(s.failed.sum() / (s.ndays.sum() / 365.25))
    dl = data_loss(afr, cc["kappa_tome"])
    dl.to_csv(TABLES / "location_data_loss.csv", index=False)
    res["data_loss"] = {"afr": afr, "rows": dl.to_dict("records")}
    print(dl.to_string(), flush=True)
    a = arrivals(s)
    sm_tab, sm = slot_memory(a, s)
    sm_tab.to_csv(TABLES / "location_slot_memory.csv", index=False)
    res["slot_memory"] = sm
    print(sm_tab.to_string(), json.dumps(sm, indent=1), flush=True)
    dist, per_slot = slot_counts(s)
    dist.to_csv(TABLES / "location_slot_counts.csv", index=False)
    bad = per_slot[per_slot.O >= BAD_SLOT]
    bad.sort_values("O", ascending=False).to_csv(TABLES / "location_bad_slots.csv", index=False)
    x = a[a.age_known & (a.age0 < NEW_DRIVE_Y)].merge(bad[["vault_id", "pod_id", "slot"]].assign(bad=True), how="left",
                                                     on=["vault_id", "pod_id", "slot"])
    res["bad_slots"] = {"threshold": BAD_SLOT, "slots": int(len(bad)), "failures": int(bad.O.sum()),
                        "expected": float(bad.E.sum()),
                        "slots_ge_threshold_expected": float(dist[dist.failures_in_slot >= BAD_SLOT].expected_slots.sum()),
                        "new_replacements_in_bad_slots": int(x[(x.type == "after a failure") & x.bad.notna()].shape[0]),
                        "their_failures": int(x[(x.type == "after a failure") & x.bad.notna()].failed.sum()),
                        "new_replacement_failures": int(x[x.type == "after a failure"].failed.sum())}
    _, res["slot_memory_without_bad_slots"] = slot_memory(a, s, bad)
    print(dist.to_string(), json.dumps(res["bad_slots"]), json.dumps(res["slot_memory_without_bad_slots"]["rate_ratio_vs_refresh"]),
          json.dumps(res["slot_memory_without_bad_slots"]["failure_vs_left"]), flush=True)
    mcf_after_arrival(a).to_csv(TABLES / "location_mcf.csv", index=False)
    pos, posr = slot_position(s)
    pos.to_csv(TABLES / "location_slot_position.csv", index=False)
    res["slot_position"] = posr
    print(json.dumps(posr), flush=True)
    pp, ppr = pods(s)
    pp.to_csv(TABLES / "location_pods.csv", index=False)
    res["pods"] = ppr
    print(json.dumps(ppr, indent=1), flush=True)
    Path("reports/location.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    figure()


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    from scipy import stats
    setup()
    res = json.loads(Path("reports/location.json").read_text())
    lag = pd.read_csv(TABLES / "location_lag_profile.csv")
    sf = pd.read_csv(TABLES / "location_second_failure.csv")
    dl = pd.read_csv(TABLES / "location_data_loss.csv")
    pe = res["pod_events"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    ax = axes[0, 0]
    x = np.arange(len(LAG_LABELS))
    for g, color, label in (("same pod", SERIES[1], "same pod, other slots"),
                            ("same tome", SERIES[0], "same tome, other pods"),
                            ("same vault", SERIES[2], "same vault, other pods and tomes"),
                            ("control", TEXT_2, "control: same model and datacenter, other vault")):
        d = lag[lag.group == g].set_index("lag").reindex(LAG_LABELS)
        ax.errorbar(x, d.ratio, yerr=[d.ratio - d.lo, d.hi - d.ratio], fmt="-o", color=color, ms=5, lw=2, capsize=0,
                    label=label)
    ax.axhline(1, color=NEUTRAL, lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_yticks([0.8, 1, 1.5, 2, 3, 5, 10])
    ax.set_yticklabels(["0.8", "1", "1.5", "2", "3", "5", "10"])
    ax.set_xticks(x, LAG_LABELS)
    ax.set_xlabel("Days between two failures")
    ax.set_ylabel("Pairs per lag-day ÷ the same group's at 31-180 days")
    ax.set_title("Pods fail together on the same day; tomes barely more than the fleet", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[0, 1]
    sizes = {int(k): v for k, v in pe["events_by_size"].items() if int(k) >= 2}
    ks = sorted(sizes)
    ax.bar([str(k) for k in ks], [sizes[k] for k in ks], color=SERIES[1], width=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("Failures in one pod on one day")
    ax.set_ylabel("Pod-days")
    tab = pd.read_csv(TABLES / "location_pod_events.csv").set_index("multi")
    ax.text(0.97, 0.95, f"{pe['same_day_pairs']} same-pod same-day pairs; {pe['same_day_pairs_if_independent']:.0f} if "
            "independent\n"
            f"SMART warning a week before: {100 * tab.loc[True, 'warned_week_before']:.0f}% of these, "
            f"{100 * tab.loc[False, 'warned_week_before']:.0f}% of single failures\n"
            f"silent 3+ days before: {100 * tab.loc[True, 'silent_3d']:.0f}% and {100 * tab.loc[False, 'silent_3d']:.0f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT_2)
    ax.set_title("Most same-day pod clusters were warned drives pulled together", fontsize=10)

    ax = axes[1, 0]
    w = sf.window_days.astype(str)
    xx = np.arange(len(sf))
    for k, (col, color, label) in enumerate((("independent_fleet_share", NEUTRAL, "independent, at the fleet's rate"),
                                             ("background_share", SERIES[2], "the same tomes at 31-180 days apart"),
                                             ("observed_share", SERIES[0], "observed"))):
        ax.bar(xx + (k - 1) * 0.27, 100 * sf[col], width=0.26, color=color, label=label)
    ax.set_xticks(xx, [f"{v} day" + ("s" if v != "1" else "") for v in w])
    ax.set_xlabel("Window after a failure")
    ax.set_ylabel("Failures followed by another in the same tome, %")
    ax.set_title("A second tome failure: twice the fleet rate, mostly from which tomes fail", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1, 1]
    k_ = res["common_cause"]["kappa_tome"]
    for j, W in enumerate(REBUILD_DAYS):
        g = dl[dl.rebuild_days == W].set_index("kappa")
        ax.errorbar([j], [g.loc["est", "ratio"]], yerr=[[g.loc["est", "ratio"] - g.loc["lo", "ratio"]],
                                                        [g.loc["hi", "ratio"] - g.loc["est", "ratio"]]],
                    fmt="o", color=SERIES[0], ms=7, lw=2.2, capsize=0)
        ax.text(j + 0.08, g.loc["est", "ratio"], f"{g.loc['est', 'loss_per_group_year']:.1e} per tome-year\n"
                f"(independent {g.loc['est', 'independent']:.1e})", fontsize=7.5, va="center", color=TEXT_2)
    ax.axhline(1, color=NEUTRAL, lw=1, ls=":")
    ax.set_xticks(range(len(REBUILD_DAYS)), [f"{W}-day rebuild" for W in REBUILD_DAYS])
    ax.set_xlim(-0.4, len(REBUILD_DAYS) - 0.1)
    ax.set_ylabel("17+3 data-loss rate ÷ independent")
    ax.set_title(f"Measured tome dependence: κ = {k_['est']:.2f} ({k_['lo']:.2f}-{k_['hi']:.2f}), loss × κ³",
                 fontsize=10)
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "66_common_cause")

    # 67: the slot as a repairable system
    mcf = pd.read_csv(TABLES / "location_mcf.csv")
    sc = pd.read_csv(TABLES / "location_slot_counts.csv")
    pos = pd.read_csv(TABLES / "location_slot_position.csv")
    pods_ = pd.read_csv(TABLES / "location_pods.csv")
    sm = res["slot_memory"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    ax = axes[0, 0]
    for t, color in zip(TYPES, (SERIES[1], SERIES[0], TEXT_2)):
        g = mcf[mcf.type == t]
        ax.plot(g.day + 15, 100 * g.mcf, color=color, lw=2,
                label=f"{t} ({sm['arrivals'][t]:,} new drives, {sm['failures'][t]} failures)")
        ax.fill_between(g.day + 15, 100 * (g.mcf - 1.96 * g.se), 100 * (g.mcf + 1.96 * g.se), color=color, alpha=0.15,
                        lw=0)
    rr = sm["rate_ratio_vs_refresh"]["after a failure"]
    ax.set_xlabel("Days since the new drive arrived in its slot")
    ax.set_ylabel("Cumulative failures per 100 new drives")
    ax.set_title(f"New drives in a failed drive's slot: {rr['rr']:.1f}× ({rr['lo']:.1f}-{rr['hi']:.1f}) refresh installs",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[0, 1]
    ax.bar(sc.failures_in_slot - 0.18, sc.slots, width=0.36, color=SERIES[0], label="observed")
    ax.bar(sc.failures_in_slot + 0.18, sc.expected_slots.clip(lower=1e-3), width=0.36, color=NEUTRAL,
           label="Poisson, each slot's own expected failures")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1e6)
    ax.set_xlabel("Failures in one slot, July 2023 to September 2026")
    ax.set_ylabel("Slots")
    b_ = res["bad_slots"]
    ax.set_title(f"{b_['slots']} slots with 3+ failures against {b_['slots_ge_threshold_expected']:.0f} expected",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1, 0]
    ax.bar(pos.slot, pos.obs_exp, color=SERIES[2], width=0.8)
    rows = res["slot_position"]["by_row_of_15"]
    for r, v in rows.items():
        r = int(r)
        ax.hlines(v["obs_exp"], 15 * r - 0.5, 15 * r + 14.5, color=TEXT_2, lw=2)
    ax.axhline(1, color=NEUTRAL, lw=1, ls=":")
    ax.set_ylim(0.7, 1.3)
    ax.set_xlabel("Slot number in a 60-slot pod (lines: slots 0-14, 15-29, 30-44, 45-59)")
    ax.set_ylabel("Observed ÷ expected failures")
    rf = res["slot_position"]["row3_over_row0"]
    ax.set_title(f"Slots 45-59 fail {rf['est']:.2f}× ({rf['lo']:.2f}-{rf['hi']:.2f}) as often as slots 0-14",
                 fontsize=10)

    ax = axes[1, 1]
    z = pods_.laplace_z.dropna()
    ax.hist(z, bins=np.linspace(-5, 5, 41), density=True, color=SERIES[0], alpha=0.7,
            label=f"{len(z):,} pods with 3+ failure days")
    xs = np.linspace(-5, 5, 200)
    ax.plot(xs, stats.norm.pdf(xs), color=TEXT_2, lw=2, label="no trend: standard normal")
    pr = res["pods"]
    ax.set_xlabel("Laplace trend statistic on the pod's own expected-failure clock")
    ax.set_ylabel("Density")
    ax.set_title(f"Pods: frailty τ² = {pr['tau2_pod']:.2f}; trends spread wider than chance (sd {pr['laplace_sd_z']:.2f})",
                 fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    for a_, tag in zip(axes.flat, "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "67_repairable_slot")


if __name__ == "__main__":
    main()

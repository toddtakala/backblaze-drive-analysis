"""The Crucial MX500 cluster of 2025-26: a special cause, or wear? (docs/ssd.md)

    PYTHONPATH=src python -m bbrel.ssd --extended        # first: data/ssd/extended/ and data/ssd/pods/
    PYTHONPATH=src python scripts/mx500_cluster.py
    PYTHONPATH=src python scripts/mx500_cluster.py --figure     # figure 59 from the tables

From December 2025 to August 2026 the MX500 boot SSDs failed (were swapped) at about ten times their earlier pace,
20 of 37 in vaults 1163 to 1170. This asks what those drives share and whether the study would have seen it coming.

Two things about the data come first.
- SMART 202 raw, the MX500's percent of rated life used, is one byte: past 255 it wraps to 0. SMART 173, the
  average block erase count, keeps counting (about 13.4 erases per 1%), so the wraps are counted from it and the
  true share used is 202 raw + 256 x wraps. Counting the drops in 202 gives the same answer on every drive-day.
- Power-on hours don't keep calendar time for every drive. Some 60 drives gain under 22 hours a day in their first
  90 days here, and later about 10 (the "slow-counter" drives; one lot, 2128E5B7, is over half of them). Age here
  is the power-on hours on the drive's first day in the data plus the calendar days since.

Then:
1. Each drive's lot (the first 8 characters of its serial), vault (from the pod data, its last one), datacenter,
   first day, power-on hours per calendar day, wear per calendar year, temperature (`mx500_drives.csv`), and the
   same by group (`mx500_profile.csv`).
2. A Poisson GLM on drive-days by age band and unwrapped wear band, then with the cluster vaults and the
   slow-counter drives added: do they still matter at the same wear (`mx500_glm.csv`)? And the window against the
   years before, at the same age and wear.
3. Out of time: the age-and-wear model fitted to November 2025, expected against observed failures from December
   2025, by group, with the unwrapped and the wrapped counter.
4. Two prospective CUSUMs on weekly MX500 failures: the main study's (trailing baseline rate, rr 2, h 3), and one
   whose expected count comes from the age-and-wear model refitted each quarter on the data before it
   (`mx500_cusum.csv`).
5. Warning: on 30 November 2025, how many of the next nine months' failures were among the drives most worn, by the
   unwrapped counter and by the raw one; and how long before a failure each SMART error count first rose
   (`mx500_signals.csv`).
6. The MX500 Weibull on power-on ages and on fleet ages.
Writes reports/mx500_cluster.json and reports/tables/mx500_*.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).parent))

from bbrel import spc, ssd  # noqa: E402
import ssd_study as st  # noqa: E402

MODEL = "CT250MX500SSD1"
UNWRAPPED = st.MX500_WEAR
CLUSTER_VAULTS = tuple(range(1163, 1171))
LOT = "2128E5B7"
SLOW_POH = 22.0                # power-on hours a calendar day, first 90 days: under it, a slow-counter drive
WINDOW = "2025-12-01"          # the cluster's first month
SNAPSHOT = "2025-11-30"
AGE_EDGES = [0, 1, 2, 3, 4, 99]
AGE_EDGES_OOT = [0, 1, 2, 3, 99]   # out of time: almost no drive-days past four years before the window
WEAR_EDGES = [50, 100, 150, 200, 300]
WEAR_BANDS = ["under 50", "50-100", "100-150", "150-200", "200-300", "300 and over"]
CUSUM_RR, CUSUM_H = 2.0, 3.0   # the main study's (run_all.py)
TABLES = st.TABLES
OUT_JSON = Path("reports/mx500_cluster.json")


def band_sql(col: str, edges, names) -> str:
    return "CASE " + " ".join(f"WHEN {col} < {e} THEN '{n}'" for e, n in zip(edges, names)) + f" ELSE '{names[-1]}' END"


def load(con) -> None:
    pods = f"read_parquet('{ssd.PODS}/data_*.parquet')"
    con.execute(f"""CREATE TEMP TABLE loc AS
        SELECT b.serial_number, arg_max(vault_id, date) AS vault, count(DISTINCT vault_id) AS vaults
        FROM (SELECT date, vault_id, unnest(boot) AS b FROM {pods}) WHERE b.model = '{MODEL}' GROUP BY 1""")
    con.execute("CREATE TEMP TABLE vault_n AS SELECT vault, count(*) AS vault_n FROM loc GROUP BY 1")
    con.execute(f"""CREATE TEMP TABLE x AS
        WITH r AS (SELECT serial_number, date, coalesce(failure, false) AS failure, datacenter,
                          power_on_hours AS poh, temperature_c AS temp, smart_202_raw AS raw, ({UNWRAPPED}) AS wu
                   FROM '{st.DAILY}' WHERE model = '{MODEL}' AND date BETWEEN DATE '{ssd.START}' AND DATE '{st.END}'),
             f AS (SELECT serial_number, min(date) AS d0, arg_min(poh, date) AS poh0 FROM r GROUP BY 1),
             -- the power-on counter's pace over a drive's first 90 days here (30 at least)
             v AS (SELECT r.serial_number, (max(r.poh) - min(r.poh)) / (max(r.date) - min(r.date)) AS poh90
                   FROM r JOIN f USING (serial_number) WHERE r.date <= f.d0 + 90 AND r.poh > 0
                   GROUP BY 1 HAVING max(r.date) - min(r.date) >= 30)
        SELECT r.*, (coalesce(f.poh0, 0) / 24.0 + (r.date - f.d0)) / 365.25 AS age_y, v.poh90,
               coalesce(v.poh90 < {SLOW_POH}, false) AS variant,
               last_value(r.wu IGNORE NULLS) OVER (PARTITION BY r.serial_number ORDER BY r.date) AS w,
               last_value(r.raw IGNORE NULLS) OVER (PARTITION BY r.serial_number ORDER BY r.date) AS w_raw,
               coalesce(l.vault IN {CLUSTER_VAULTS}, false) AS cluster, r.date >= DATE '{WINDOW}' AS in_window
        FROM r JOIN f USING (serial_number) LEFT JOIN loc l USING (serial_number) LEFT JOIN v USING (serial_number)""")


def unwrap_check(con) -> dict:
    """The wraps from 173 against the wraps counted from drops of 202 (a fall of more than 128 in a day)."""
    a, n, k = con.execute("""
        WITH l AS (SELECT serial_number, date, raw, wu,
                          lag(raw) OVER (PARTITION BY serial_number ORDER BY date) AS prev
                   FROM x WHERE raw IS NOT NULL),
             y AS (SELECT *, sum(CASE WHEN raw < prev - 128 THEN 1 ELSE 0 END)
                                 OVER (PARTITION BY serial_number ORDER BY date) AS k FROM l)
        SELECT count(*) FILTER (WHERE wu = raw + 256 * k), count(*), count(DISTINCT serial_number) FILTER (WHERE k > 0)
        FROM y""").fetchone()
    return {"drive_days_agree": int(a), "drive_days": int(n), "drives_that_wrapped": int(k),
            "max_unwrapped_pct": float(con.execute("SELECT max(wu) FROM x").fetchone()[0])}


def per_drive(con) -> pd.DataFrame:
    d = con.execute(f"""
        SELECT serial_number, substr(serial_number, 1, 8) AS lot, min(date) AS first_day, max(date) AS last_day,
               bool_or(failure) AS failed, bool_or(failure AND in_window) AS failed_in_window,
               any_value(datacenter) FILTER (WHERE datacenter IS NOT NULL) AS datacenter,
               any_value(cluster) AS cluster, any_value(variant) AS slow_counter, any_value(poh90) AS poh_per_day_90d,
               (arg_max(poh, date) - arg_min(poh, date)) / greatest(max(date) - min(date), 1) AS poh_per_day,
               arg_max(w, date) AS wear_pct, max(w_raw) AS wear_raw_max,
               (arg_max(w, date) - arg_min(w, date)) / greatest((max(date) - min(date)) / 365.25, 0.25) AS wear_per_year,
               median(temp) AS temp_c, max(age_y) AS age_y
        FROM x GROUP BY 1, 2""").df()
    loc = con.execute("SELECT loc.*, vault_n FROM loc JOIN vault_n USING (vault)").df()
    d = d.merge(loc, on="serial_number", how="left")
    d["group"] = np.select([d.cluster, d.vault_n >= 15, d.vault.notna()],
                           ["vaults 1163-1170", "other vaults of 15 or more", "other vaults"], "left before 2023-07")
    d["counter"] = np.where(d.slow_counter, "slow counter", "normal counter")
    return d.sort_values("serial_number").reset_index(drop=True)


def profile(d: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        return pd.Series({"drives": len(g), "failed": int(g.failed.sum()), "failed_in_window": int(g.failed_in_window.sum()),
                          "median_first_day": g.first_day.sort_values().iloc[len(g) // 2],
                          "poh_per_day": g.poh_per_day.median(), "wear_pct": g.wear_pct.median(),
                          "wear_per_year": g.wear_per_year.median(), "temp_c": g.temp_c.median(),
                          "share_lot": (g.lot == LOT).mean(), "made_by": g.serial_number.str[:4].max()})
    rows = [agg(g).rename((k, "all")) for k, g in d.groupby("group")]
    rows += [agg(g).rename(k) for k, g in d.groupby(["group", "counter"])]
    rows += [agg(g).rename(("all", k)) for k, g in d.groupby("counter")]
    rows += [agg(g).rename(("all", f"slow counter, lot {LOT}")) for _, g in [(0, d[d.slow_counter & (d.lot == LOT)])]]
    rows += [agg(g).rename(("all", "slow counter, other lots")) for _, g in [(0, d[d.slow_counter & (d.lot != LOT)])]]
    p = pd.DataFrame(rows)
    p.index = pd.MultiIndex.from_tuples(p.index, names=["vaults", "counter"])
    return p.reset_index()


def age_sql(edges) -> str:
    return band_sql("age_y", edges[1:-1], [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:])])


def cells(con, wear_col: str = "w", by: str = "", edges=AGE_EDGES) -> pd.DataFrame:
    """Drive-years and failures by age band and wear band; age_m and wear_m are the cell means, for the smooth
    model (wear in 10% steps, age in quarter years)."""
    wear = band_sql(wear_col, WEAR_EDGES, WEAR_BANDS)
    return con.execute(f"""
        SELECT {age_sql(edges)} AS age, {wear} AS wear, floor({wear_col} / 10) AS wbin, floor(age_y * 4) AS abin,
               cluster, variant, in_window {by},
               count(*) / 365.25 AS drive_years, sum(failure::INT) AS failures,
               avg({wear_col}) / 100 AS wear_m, avg(age_y) AS age_m
        FROM x WHERE {wear_col} IS NOT NULL GROUP BY ALL""").df()


FORMULA = "failures ~ C(age) + C(wear, Treatment('under 50'))"


def glm(c: pd.DataFrame, rhs: str = "") -> sm.GLM:
    c = c[c.drive_years > 0]
    return smf.glm(FORMULA + rhs, data=c, family=sm.families.Poisson(), offset=np.log(c.drive_years)).fit()


def rr(m, key: str) -> list[float | None]:
    ci = m.conf_int()
    v = np.exp(np.clip([m.params[key], ci.loc[key, 0], ci.loc[key, 1]], -700, 700))
    return [float(x) if np.isfinite(x) and 1e-12 < x < 1e12 else None for x in v]   # None: a band with no failures


def lr_p(big, small) -> float:
    return float(chi2.sf(2 * (big.llf - small.llf), big.df_model - small.df_model))


def models(c: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    c = c.groupby(["age", "wear", "cluster", "variant"], as_index=False)[["drive_years", "failures"]].sum()
    c["cluster"], c["variant"] = c.cluster.astype(int), c.variant.astype(int)
    c = c[c.drive_years > 0]
    base = glm(c)
    age_only = smf.glm("failures ~ C(age)", data=c[c.drive_years > 0], family=sm.families.Poisson(),
                       offset=np.log(c[c.drive_years > 0].drive_years)).fit()
    wear_only = smf.glm("failures ~ C(wear, Treatment('under 50'))", data=c[c.drive_years > 0],
                        family=sm.families.Poisson(), offset=np.log(c[c.drive_years > 0].drive_years)).fit()
    with_cl, with_var, both = glm(c, " + cluster"), glm(c, " + variant"), glm(c, " + cluster + variant")
    raw = {}
    for v in ("cluster", "variant"):      # without age and wear
        cc = c.groupby(v, as_index=False)[["drive_years", "failures"]].sum()
        r = (cc.failures[cc[v] == 1].sum() / cc.drive_years[cc[v] == 1].sum()) / \
            (cc.failures[cc[v] == 0].sum() / cc.drive_years[cc[v] == 0].sum())
        raw[v] = float(r)
    rows = []
    for name, m in (("age and wear", base), ("+ cluster vaults", with_cl), ("+ slow counter", with_var), ("+ both", both)):
        for k in m.params.index:
            if k == "Intercept":
                continue
            term = k.replace("C(wear, Treatment('under 50'))[T.", "wear ").replace("C(age)[T.", "age ").rstrip("]")
            rows.append({"model": name, "term": term, **dict(zip(["rr", "lo", "hi"], rr(m, k)))})
    out = {"failures": int(c.failures.sum()), "drive_years": float(c.drive_years.sum()),
           "p_wear_given_age": lr_p(base, age_only), "p_age_given_wear": lr_p(base, wear_only),
           "rate_ratio_unadjusted": raw,
           "cluster_given_age_wear": {"rr": rr(with_cl, "cluster"), "p": lr_p(with_cl, base)},
           "slow_counter_given_age_wear": {"rr": rr(with_var, "variant"), "p": lr_p(with_var, base)},
           "both": {"cluster": rr(both, "cluster"), "slow_counter": rr(both, "variant"),
                    "p_cluster_given_slow_counter": lr_p(both, with_var),
                    "p_slow_counter_given_cluster": lr_p(both, with_cl)}}
    return pd.DataFrame(rows), out


def poisson_ci(o: float, e: float) -> list[float]:
    lo = chi2.ppf(0.025, 2 * o) / 2 if o > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (o + 1)) / 2
    return [o / e, lo / e, hi / e]


SMOOTH = "failures ~ age_m + wear_m"     # log-linear in age (years) and wear (per 100% used)


def smooth(c: pd.DataFrame, rhs: str = "") -> sm.GLM:
    c = c[c.drive_years > 0]
    return smf.glm(SMOOTH + rhs, data=c, family=sm.families.Poisson(), offset=np.log(c.drive_years)).fit()


def calendar_shift(c: pd.DataFrame) -> dict:
    """The window's rate against the years before, at the same age and wear (age capped at 3 and over)."""
    out = {}
    g = c.groupby(["age", "wear", "in_window"], as_index=False)[["drive_years", "failures"]].sum()
    g["in_window"] = g.in_window.astype(int)
    m0, m1 = glm(g), glm(g, " + in_window")
    out["banded"] = {"rr": rr(m1, "in_window"), "p": lr_p(m1, m0)}
    s = c.groupby(["wbin", "abin", "in_window"], as_index=False).apply(
        lambda x: pd.Series({"drive_years": x.drive_years.sum(), "failures": x.failures.sum(),
                             "wear_m": np.average(x.wear_m, weights=x.drive_years),
                             "age_m": np.average(x.age_m, weights=x.drive_years)}), include_groups=False)
    s["in_window"] = s.in_window.astype(int)
    m0, m1 = smooth(s), smooth(s, " + in_window")
    out["smooth"] = {"rr": rr(m1, "in_window"), "p": lr_p(m1, m0),
                     "rr_per_100pct_wear": rr(m1, "wear_m"), "rr_per_year_age": rr(m1, "age_m")}
    return out


def out_of_time(c: pd.DataFrame) -> list[dict]:
    """Fitted to the drive-days before the window, by age band (capped at 3 and over) and wear band, and smooth;
    expected against observed in the window."""
    fit = c[~c.in_window].groupby(["age", "wear"], as_index=False)[["drive_years", "failures"]].sum()
    m = glm(fit)
    sm_fit = smooth(c[~c.in_window])
    t = c[c.in_window].copy()
    t["expected"] = m.predict(t, offset=np.log(t.drive_years))
    t["expected_smooth"] = sm_fit.predict(t, offset=np.log(t.drive_years))
    rows = []
    for name, g in (("all", t), ("vaults 1163-1170", t[t.cluster]), ("other vaults", t[~t.cluster]),
                    ("slow counter", t[t.variant]), ("normal counter", t[~t.variant]),
                    ("normal counter, other vaults", t[~t.variant & ~t.cluster])):
        o, e, e2 = float(g.failures.sum()), float(g.expected.sum()), float(g.expected_smooth.sum())
        rows.append({"group": name, "observed": int(o), "expected": e, "o_e": poisson_ci(o, e),
                     "expected_smooth": e2, "o_e_smooth": poisson_ci(o, e2)})
    return rows


def weekly(con) -> pd.DataFrame:
    """Complete Monday weeks: drive-days, failures, and cells for the adjusted chart."""
    wear = band_sql("w", WEAR_EDGES, WEAR_BANDS)
    c = con.execute(f"""
        SELECT date_trunc('week', date) AS week, {age_sql(AGE_EDGES_OOT)} AS age, {wear} AS wear,
               count(*) AS drive_days, sum(failure::INT) AS failures
        FROM x WHERE w IS NOT NULL GROUP BY ALL""").df()
    last = pd.Timestamp(st.END)
    c = c[c.week + pd.Timedelta(days=6) <= last]
    return c


def cusums(c: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    wk = c.groupby("week", as_index=False)[["drive_days", "failures"]].sum().sort_values("week")
    plain = spc.prospective_cusum(wk.rename(columns={"week": "date", "drive_days": "drives"}),
                                  rr=CUSUM_RR, h=CUSUM_H)
    # adjusted: expected from the age-and-wear model refitted each quarter on the weeks ending 4 weeks before it
    c = c.assign(drive_years=c.drive_days / 365.25)
    wk["expected_adj"] = np.nan
    starts = pd.date_range("2022-01-01", wk.week.max(), freq="QS")
    for q0, q1 in zip(starts, list(starts[1:]) + [wk.week.max() + pd.Timedelta(days=1)]):
        fit = c[c.week < q0 - pd.Timedelta(weeks=4)].groupby(["age", "wear"], as_index=False)[
            ["drive_years", "failures"]].sum()
        if fit.failures.sum() < 5:
            continue
        m = glm(fit)
        t = c[(c.week >= q0) & (c.week < q1)].copy()
        # a band not yet seen in the fit takes the nearest band below it that was
        for col, order in (("wear", WEAR_BANDS),
                           ("age", [f"{a}-{b}" for a, b in zip(AGE_EDGES_OOT[:-1], AGE_EDGES_OOT[1:])])):
            seen = [b for b in order if b in set(fit[fit.drive_years > 0][col])]
            t[col] = [v if v in seen else [b for b in seen if order.index(b) < order.index(v)][-1] for v in t[col]]
        t["mu"] = m.predict(t, offset=np.log(t.drive_years))
        e = t.groupby("week").mu.sum()
        wk.loc[wk.week.isin(e.index), "expected_adj"] = wk.week.map(e)
    s, S, alarm = 0.0, [], []
    for f, mu in zip(wk.failures, wk.expected_adj):
        if np.isnan(mu):
            S.append(np.nan), alarm.append(False)
            continue
        s = max(0.0, s + f * np.log(CUSUM_RR) - (CUSUM_RR - 1) * mu)
        a = s > CUSUM_H
        alarm.append(a)
        s = 0.0 if a else s
        S.append(s)
    wk["cusum_adj"], wk["alarm_adj"] = S, alarm
    wk["expected_plain"], wk["cusum_plain"], wk["alarm_plain"] = (plain.expected.to_numpy(), plain.cusum.to_numpy(),
                                                                  plain.alarm.to_numpy())

    def alarms(col):
        a = wk[wk[col]]
        return [str(d.date()) for d in a.week]

    first_in = lambda col: next((d for d in alarms(col) if d >= "2025-11-24"), None)  # noqa: E731
    out = {"rr": CUSUM_RR, "h": CUSUM_H,
           "plain_alarms": alarms("alarm_plain"), "adjusted_alarms": alarms("alarm_adj"),
           "plain_first_alarm_in_cluster": first_in("alarm_plain"),
           "adjusted_first_alarm_in_cluster": first_in("alarm_adj")}
    for k in ("plain", "adjusted"):
        f = out[f"{k}_first_alarm_in_cluster"]
        if f:
            out[f"failures_from_{WINDOW}_by_{k}_alarm_week_end"] = int(
                wk[(wk.week >= WINDOW) & (wk.week <= f)].failures.sum())
    w = wk[wk.week >= WINDOW]
    out["window_observed"] = int(w.failures.sum())
    out["window_expected_adjusted"] = float(w.expected_adj.sum())
    out["window_expected_plain"] = float(w.expected_plain.sum())
    return wk, out


def warning(con) -> dict:
    """Drives in service on the snapshot day, ranked by wear that day; failures in the window after."""
    s = con.execute(f"""
        WITH snap AS (SELECT serial_number, w, w_raw, age_y, variant FROM x WHERE date = DATE '{SNAPSHOT}'),
             later AS (SELECT serial_number, bool_or(failure) AS fails FROM x WHERE in_window GROUP BY 1)
        SELECT snap.*, coalesce(later.fails, false) AS fails FROM snap LEFT JOIN later USING (serial_number)""").df()
    n, f = len(s), int(s.fails.sum())
    out = {"snapshot": SNAPSHOT, "drives": n, "failures_after": f}
    for col, name in (("w", "unwrapped"), ("w_raw", "raw 202"), ("age_y", "age")):
        r = s.sort_values(col, ascending=False)
        out[name] = {f"top_{p}pct": int(r.head(int(round(n * p / 100))).fails.sum()) for p in (5, 10, 20)}
        from sklearn.metrics import roc_auc_score
        out[name]["roc_auc"] = float(roc_auc_score(s.fails, s[col]))
    for t in (200, 250, 300):
        sel = s[s.w >= t]
        out[f"unwrapped_at_least_{t}"] = {"drives": int(len(sel)), "failures_after": int(sel.fails.sum())}
    for name, sel in (("slow counter", s[s.variant]), ("slow counter or unwrapped at least 200", s[s.variant | (s.w >= 200)]),
                      ("normal counter, under 200", s[~s.variant & (s.w < 200)])):
        out[name] = {"drives": int(len(sel)), "failures_after": int(sel.fails.sum())}
    return out


SIGNALS = {"reallocated blocks (5)": "reallocated_sectors", "reported uncorrectable (187)": "reported_uncorrectable",
           "offline uncorrectable (198)": "offline_uncorrectable", "erase fails (172)": "smart_172_raw",
           "pending sectors (197)": "pending_sectors"}


def signals(con) -> pd.DataFrame:
    """For each SMART count, the first day above zero, and how long before the drive's failure it came (a drive
    flagged and then put back counts at its flag)."""
    firsts = ", ".join(f"min(date) FILTER (WHERE {c} > 0) AS \"{k}\"" for k, c in SIGNALS.items())
    s = con.execute(f"""
        SELECT serial_number, coalesce(max(date) FILTER (WHERE failure), max(date)) AS last_day,
               bool_or(coalesce(failure, false)) AS failed, {firsts}
        FROM '{st.DAILY}' WHERE model = '{MODEL}' AND date BETWEEN DATE '{ssd.START}' AND DATE '{st.END}'
        GROUP BY 1""").df()
    s["period"] = np.select([~s.failed, s.last_day >= pd.Timestamp(WINDOW)],
                            ["in service or left unfailed", f"failed from {WINDOW}"], "failed before")
    rows = []
    for k in SIGNALS:
        for p, g in s.groupby("period"):
            lead = (g.last_day - g[k]).dt.days
            rows.append({"signal": k, "drives": p, "n": len(g), "ever": int(g[k].notna().sum()),
                         "within_30d": int(lead.between(0, 30).sum()), "within_90d": int(lead.between(0, 90).sum()),
                         "median_lead_d": float(lead.median()) if lead.notna().any() else None})
    return pd.DataFrame(rows)


def weibull_ages(con) -> dict:
    """The MX500 Weibull on power-on ages (as ssd_study --extended) and on fleet ages (first-day hours plus
    calendar days), the same drives."""
    from bbrel.weibull import fit_weibull_ltrc
    d, _ = st.drives(con)
    d = d[d.age_used & (d.model == MODEL)]
    f = con.execute("SELECT serial_number, min(age_y) AS e, max(age_y) + 1 / 365.25 AS x FROM x GROUP BY 1").df()
    m = d.merge(f, on="serial_number")
    out = {}
    for name, e, x in (("power-on hours", m.entry_age_d / 365.25, m.exit_age_d / 365.25), ("fleet age", m.e, m.x)):
        w = fit_weibull_ltrc(e, x, m.event).summary()
        out[name] = {k: w[k] for k in ("beta", "beta_lo", "beta_hi", "eta") if k in w} | {"drives": int(len(m)),
                                                                                         "failures": int(m.event.sum())}
    return out


def past_200(con) -> pd.DataFrame:
    """Failures by time since the drive first reached 200% used, before the window and in it."""
    return con.execute(f"""
        WITH p AS (SELECT serial_number, min(date) FILTER (WHERE w >= 200) AS d200 FROM x GROUP BY 1)
        SELECT CASE WHEN p.d200 IS NULL OR x.date < p.d200 THEN 'not yet'
                    WHEN x.date - p.d200 < 182 THEN 'under 0.5 years' WHEN x.date - p.d200 < 365 THEN '0.5-1 years'
                    WHEN x.date - p.d200 < 730 THEN '1-2 years' ELSE '2 years and over' END AS since_200,
               in_window, count(*) / 365.25 AS drive_years, sum(failure::INT) AS failures
        FROM x JOIN p USING (serial_number) GROUP BY ALL ORDER BY 1, 2""").df()


def other_ssds(con) -> pd.DataFrame:
    """Failures a drive-year by quarter for the boot SSDs other than the MX500 (the Dell BOSS mirrors left out)."""
    q = con.execute(f"""
        SELECT date_trunc('quarter', date) AS quarter, model, count(*) / 365.25 AS drive_years,
               sum(coalesce(failure, false)::INT) AS failures
        FROM '{st.DAILY}' WHERE date >= DATE '2024-07-01' AND date <= DATE '{st.END}' AND model <> '{MODEL}'
          AND NOT starts_with(model, 'DELLBOSS') GROUP BY ALL""").df()
    q = q[q.model.map(ssd.is_ssd)]
    g = q.groupby("quarter", as_index=False)[["drive_years", "failures"]].sum()
    g["afr_pct"] = 100 * g.failures / g.drive_years
    top = q[q.model == "Seagate BarraCuda SSD ZA250CM10002"].set_index("quarter").failures
    g["of_which_ZA250CM10002"] = g.quarter.map(top).fillna(0).astype(int)
    return g


def trajectories(con) -> pd.DataFrame:
    """Each drive's age and unwrapped wear on the first day of each month it reports, and on its last day."""
    return con.execute("""
        SELECT serial_number, date, round(age_y, 3) AS age_y, w AS wear_pct, w_raw AS wear_raw, failure
        FROM (SELECT *, max(date) OVER (PARTITION BY serial_number) AS l FROM x)
        WHERE w IS NOT NULL AND (day(date) = 1 OR date = l OR failure) ORDER BY 1, 2""").df()


def main() -> None:
    st.DAILY, st.DRIVES, st.END = ssd.EXT / "drive_days.parquet", ssd.EXT / "drives.parquet", ssd.EXT_END
    con = st.connect()
    load(con)
    out = {"model": MODEL, "window": [ssd.START, ssd.EXT_END], "cluster_window_from": WINDOW,
           "cluster_vaults": list(CLUSTER_VAULTS), "lot": LOT, "unwrapped_sql": UNWRAPPED,
           "wear_bands_pct": WEAR_BANDS, "age_edges_y": AGE_EDGES}
    out["unwrap_check"] = unwrap_check(con)
    print(json.dumps(out["unwrap_check"]), flush=True)
    d = per_drive(con)
    d.to_csv(TABLES / "mx500_drives.csv", index=False)
    p = profile(d)
    p.to_csv(TABLES / "mx500_profile.csv", index=False)
    print(p.round(2).to_string(), flush=True)
    sv = d[d.slow_counter]
    out["slow_counter"] = {"threshold_poh_per_day_first_90d": SLOW_POH, "drives": int(len(sv)),
                           f"lot {LOT}": int((sv.lot == LOT).sum()), "lots": int(sv.lot.nunique()),
                           "made_from_to": [sv.serial_number.str[:4].min(), sv.serial_number.str[:4].max()],
                           "first_day_from_to": [str(sv.first_day.min().date()), str(sv.first_day.max().date())],
                           "by_vault_group": {k: int(v) for k, v in sv.group.value_counts().items()},
                           "lot_drives_slow": f"{int(sv.lot.eq(LOT).sum())} of {int(d.lot.eq(LOT).sum())}",
                           "poh_per_day_whole_period_median": float(sv.poh_per_day.median())}
    out["window_failures"] = {"all": int(d.failed_in_window.sum()),
                              "vaults 1163-1170": int(d[d.cluster].failed_in_window.sum()),
                              f"lot {LOT}": int(d[d.lot == LOT].failed_in_window.sum()),
                              "slow counter": int(sv.failed_in_window.sum()),
                              "slow counter, vaults 1163-1170": int(sv[sv.cluster].failed_in_window.sum()),
                              "normal counter, other vaults": int(d[~d.slow_counter & ~d.cluster].failed_in_window.sum())}

    c = cells(con)
    tab, out["glm"] = models(c)
    out["glm_flagged_years_only"] = models(cells(con, by=f", date < DATE '{ssd.SWAP_FROM}' AS flagged")
                                           .query("flagged"))[1]
    out["glm_before_window"] = models(c[~c.in_window])[1]
    tab.to_csv(TABLES / "mx500_glm.csv", index=False)
    print(json.dumps(out["glm"], indent=1), flush=True)
    c3 = cells(con, edges=AGE_EDGES_OOT)
    out["calendar_shift"] = calendar_shift(c3)
    print(json.dumps(out["calendar_shift"], indent=1), flush=True)
    out["out_of_time"] = {"unwrapped": out_of_time(c3),
                          "raw 202": out_of_time(cells(con, "w_raw", edges=AGE_EDGES_OOT))}
    print(json.dumps(out["out_of_time"], indent=1), flush=True)
    wk, out["cusum"] = cusums(weekly(con))
    wk.to_csv(TABLES / "mx500_cusum.csv", index=False)
    print(json.dumps(out["cusum"], indent=1), flush=True)
    out["warning"] = warning(con)
    print(json.dumps(out["warning"], indent=1), flush=True)
    sg = signals(con)
    sg.to_csv(TABLES / "mx500_signals.csv", index=False)
    print(sg.to_string(), flush=True)
    trajectories(con).to_csv(TABLES / "mx500_wear_monthly.csv", index=False)
    p2 = past_200(con)
    p2.to_csv(TABLES / "mx500_past_200.csv", index=False)
    print(p2.round(1).to_string(), flush=True)
    o = other_ssds(con)
    o.to_csv(TABLES / "mx500_other_ssds.csv", index=False)
    print(o.round(2).to_string(), flush=True)
    out["weibull"] = weibull_ages(con)
    print(json.dumps(out["weibull"], indent=1), flush=True)
    OUT_JSON.write_text(json.dumps(out, indent=1, default=str) + "\n")


def figure() -> None:
    """59: the MX500 cluster: wear and the slow-counter drives, not the place."""
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    j = json.loads(OUT_JSON.read_text())
    d = pd.read_csv(TABLES / "mx500_drives.csv", parse_dates=["first_day", "last_day"])
    tr = pd.read_csv(TABLES / "mx500_wear_monthly.csv", parse_dates=["date"])
    glm_t = pd.read_csv(TABLES / "mx500_glm.csv")
    wk = pd.read_csv(TABLES / "mx500_cusum.csv", parse_dates=["week"])
    c_var, c_oth, c_cl = SERIES[4], NEUTRAL, SERIES[1]
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.6))
    (a1, a2), (a3, a4) = axs

    # a: wear by age, every drive; the slow-counter drives in colour; failures marked
    var = set(d[d.slow_counter].serial_number)
    win = set(d[d.failed_in_window].serial_number)
    for sn, g in tr.groupby("serial_number"):
        a1.plot(g.age_y, g.wear_pct, lw=0.8 if sn in var else 0.5, alpha=0.9 if sn in var else 0.35,
                color=c_var if sn in var else c_oth, zorder=3 if sn in var else 2)
    f = tr[tr.failure]
    for in_w, mk, name in ((False, "o", "failed before December 2025"), (True, "X", "failed December 2025 to August 2026")):
        x = f[f.serial_number.isin(win) == in_w]
        a1.scatter(x.age_y, x.wear_pct.clip(upper=640), marker=mk, s=34 if in_w else 22, zorder=5,
                   facecolor=SERIES[7] if in_w else "none", edgecolor=SERIES[7], lw=1.2, label=name)
    a1.plot([], [], color=c_var, lw=1.5, label=f"slow power-on counter ({len(var)} drives)")
    a1.plot([], [], color=c_oth, lw=1.5, label=f"normal counter ({len(d) - len(var)})")
    a1.axhline(200, color=TEXT_2, lw=1, ls=":")
    a1.text(0.05, 207, "200% of rated endurance", fontsize=7.5, color=TEXT_2)
    a1.set_ylim(0, 650)
    a1.set_xlim(0, 5)
    a1.set_xlabel("Age in the fleet, years")
    a1.set_ylabel("Rated endurance used, % (SMART 202 unwrapped)")
    a1.set_title("The failures are the most worn drives, mostly slow-counter ones", fontsize=10)
    a1.legend(fontsize=7.5, loc="upper left")
    n_clip = int((d.wear_pct > 650).sum())
    if n_clip:
        a1.text(0.98, 0.02, f"{n_clip} drive above 650% not shown", transform=a1.transAxes, ha="right",
                fontsize=7, color=TEXT_2)

    # b: the variant's fingerprint, power-on hours per day in the first 90 days against wear per year
    x = d[d.wear_per_year.notna() & d.poh_per_day_90d.notna() & (d.last_day - d.first_day).dt.days.gt(180)]
    for is_var, col, name in ((False, c_oth, "normal counter"), (True, c_var, "slow counter")):
        g = x[x.slow_counter == is_var]
        for cl, mk in ((False, "o"), (True, "s")):
            h = g[g.cluster == cl]
            a2.scatter(h.poh_per_day_90d, h.wear_per_year.clip(upper=190), s=16, marker=mk, alpha=0.75, color=col,
                       label=f"{name}, {'vaults 1163–1170' if cl else 'other vaults'}")
        f = g[g.failed_in_window]
        a2.scatter(f.poh_per_day_90d, f.wear_per_year.clip(upper=190), s=40, marker="o", facecolor="none",
                   edgecolor=SERIES[7], lw=1.1, label="failed December 2025 to August 2026" if is_var else None)
    a2.axvline(SLOW_POH, color=TEXT_2, lw=1, ls=":")
    a2.set_xlabel("Power-on hours gained per calendar day, first 90 days")
    a2.set_ylabel("Rated endurance used per year, % (clipped at 190)")
    a2.set_xlim(0, 26)
    a2.set_ylim(0, 200)
    a2.set_title("Slow-counter drives wear out about twice as fast in the same vaults", fontsize=10)
    a2.legend(fontsize=7.5, loc="upper left")

    # c: rate ratios at the same age and wear
    base = glm_t[glm_t.model == "age and wear"].set_index("term")
    rows = [(f"wear {b}%", base.loc[f"wear {b}"]) for b in ("50-100", "100-150", "150-200", "200-300")]
    rows.append(("wear 300% and over", base.loc["wear 300 and over"]))
    g = j["glm"]
    rows += [("vaults 1163–1170", dict(zip(["rr", "lo", "hi"], g["cluster_given_age_wear"]["rr"]))),
             ("slow counter", dict(zip(["rr", "lo", "hi"], g["slow_counter_given_age_wear"]["rr"]))),
             ("Dec 2025 to Aug 2026", dict(zip(["rr", "lo", "hi"], j["calendar_shift"]["banded"]["rr"])))]
    y = np.arange(len(rows))[::-1]
    for yi, (name, r) in zip(y, rows):
        col = SERIES[0] if name.startswith("wear") else (c_var if name.startswith("slow") else
                                                         (c_cl if name.startswith("vaults") else SERIES[7]))
        a3.errorbar(r["rr"], yi, xerr=[[r["rr"] - r["lo"]], [r["hi"] - r["rr"]]], fmt="o", ms=7, capsize=3,
                    color=col, lw=1.8)
    a3.axvline(1, color=TEXT_2, lw=1, ls=":")
    a3.set_xscale("log")
    a3.set_xticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    a3.set_yticks(y, [r[0] for r in rows])
    a3.set_xlabel("Failure rate ratio at the same age and wear (95% interval); wear against under 50%")
    a3.set_title("Wear explains the vaults, not the slow-counter drives or the timing", fontsize=10)
    a3.grid(axis="y", visible=False)

    # d: weekly failures against the prospective expectation, CUSUM alarms
    w = wk[wk.week >= "2024-01-01"]
    a4.bar(w.week, w.failures, width=6, color=NEUTRAL, label="MX500 failures a week", zorder=3)
    a4.plot(w.week, w.expected_adj, color=SERIES[0], lw=1.6,
            label="expected from age and wear, refitted each quarter", zorder=4)
    for k, (col, name, off) in enumerate((("alarm_plain", "CUSUM alarm, trailing rate", 3.6),
                                          ("alarm_adj", "CUSUM alarm, age and wear", 3.2))):
        a = w[w[col].astype(bool)]
        a4.scatter(a.week, np.full(len(a), off), marker="v", s=40, color=[SERIES[7], SERIES[1]][k], label=name,
                   zorder=5)
    a4.axvline(pd.Timestamp("2025-01-01"), color=TEXT_2, lw=1, ls=":")
    a4.text(pd.Timestamp("2024-12-20"), 2.6, "flags ", ha="right", fontsize=7.5, color=TEXT_2)
    a4.text(pd.Timestamp("2025-01-10"), 2.6, " pod swaps", ha="left", fontsize=7.5, color=TEXT_2)
    a4.set_ylim(0, 4.3)
    a4.set_ylabel("Failures a week")
    a4.set_axisbelow(True)
    ticks = pd.date_range("2024-01-01", "2026-07-01", freq="6MS")
    a4.set_xticks(ticks, [f"{t.year}" if t.month == 1 else "Jul" for t in ticks])
    a4.set_title("A CUSUM on the MX500 alone alarms within a month", fontsize=10)
    a4.legend(fontsize=7.5, loc="upper left")
    for ax, tag in zip((a1, a2, a3, a4), "abcd"):
        ax.text(-0.02, 1.02, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, "59_mx500_cluster")


if __name__ == "__main__":
    figure() if "--figure" in sys.argv else main()

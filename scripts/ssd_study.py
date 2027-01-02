"""Boot SSDs against boot HDDs: do the study's methods carry over to solid-state drives?

    PYTHONPATH=src python -m bbrel.ssd && PYTHONPATH=src python -m bbrel.ssd --combine     # data/ssd/
    PYTHONPATH=src BBREL_DUCKDB_MEMORY=64GB BBREL_DUCKDB_THREADS=16 python scripts/ssd_study.py
    PYTHONPATH=src python scripts/ssd_study.py --figure          # redraw figure 56 from the tables
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/ssd_study.py --figure

Window 2019-07-01 to 2024-12-31 (bbrel.ssd explains both ends). Groups: SSDs; the HP S700 batch (110 drives that
failed within months in 2021) and the mirrored Dell BOSS cards (two M.2 SSDs behind one controller, no SMART) are
kept apart; boot HDDs, the 2.5-inch drives the SSDs replace, are the comparison. A model's ages are used only if
its power-on counter advances at calendar rate in the window (median ratio 0.9 to 1.1) and prep's age checks pass.

    1. failure rates by model and by age, with exact Poisson intervals
    2. LTRC Weibull fits (bbrel.weibull), pooled and by model with 10 or more failures
    3. wear: for the models whose SMART carries the share of rated endurance used, its rise with age, and the
       failure rate before and after the drive passes its rated endurance (exact conditional rate ratio)
    4. SMART alarms: the study's HDD rule, and a flash-error rule (program, erase or runtime bad-block counts),
       first alarm per drive; caught = failed within 30 days of the first alarm (policy_sim.params_from_alarms)
    5. out of time: the shared age curve with shrunk model scales (bbrel.remaining_life) fitted on 2019-07 to
       2022-12, expected failures in 2023-24 against observed, beside a constant rate per model

Writes reports/tables/ssd_*.csv and reports/ssd.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from bbrel import DUCKDB_MEMORY, DUCKDB_THREADS  # noqa: E402
from bbrel import afr  # noqa: E402
from bbrel import policy_sim as ps  # noqa: E402
from bbrel import remaining_life as rl  # noqa: E402
from bbrel import ssd  # noqa: E402
from bbrel.weibull import fit_weibull_ltrc  # noqa: E402

TABLES = Path("reports/tables")
DAILY, DRIVES = ssd.OUT / "drive_days.parquet", ssd.OUT / "drives.parquet"
END, SUFFIX = ssd.END, ""              # --extended: ssd.EXT_END, "_ext"
GROUPS = ["SSD", "boot HDD", "HP S700 batch", "mirrored SSD (Dell BOSS)"]
AGE_EDGES_Y = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 8])
CURVE_EDGES_Y = (0, 0.5, 1, 2, 3, 4, 5)
SPLIT = "2022-12-31"                 # out-of-time: fit to here, test on the two years after
LINK_D = 30
# share of rated endurance used, as SQL on the daily rows, for the models that report it
# The MX500's 202 raw is one byte and wraps past 255%; 173 (average block erases, about 13.4 per 1%) counts the wraps
MX500_WEAR = "smart_202_raw + 256 * round((smart_173_raw / 13.4 - smart_202_raw) / 256)"
WEAR = {"CT250MX500SSD1": MX500_WEAR,                                       # percent lifetime used, unwrapped
        "Seagate BarraCuda 120 SSD ZA250CM10003": "100 - smart_231_raw",     # SSD life left, percent
        "Seagate IronWolf ZA250NM10002": "100 - smart_231_raw",
        "MTFDDAV240TCB": "100 - smart_202_normalized"}                      # percent lifetime remaining
HDD_RULE = """(coalesce(pending_sectors, 0) + coalesce(offline_uncorrectable, 0) > 0)
              OR (coalesce(reported_uncorrectable, 0) > 0)
              OR (coalesce(reallocated_sectors, 0) > min(coalesce(reallocated_sectors, 0)) OVER w7)"""
FLASH_RULE = """(coalesce(smart_171_raw, 0) + coalesce(smart_172_raw, 0) + coalesce(smart_181_raw, 0)
                 + coalesce(smart_182_raw, 0) + coalesce(smart_183_raw, 0) > 0)"""


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY}'; SET threads={DUCKDB_THREADS}; SET enable_progress_bar=false")
    return con


def group(model: str) -> str:
    if model.startswith("HP SSD S700"):
        return "HP S700 batch"
    if model.startswith("DELLBOSS"):
        return "mirrored SSD (Dell BOSS)"
    return "SSD" if ssd.is_ssd(model) else "boot HDD"


def drives(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The drive table with group and a stricter age flag, and the per-model power-on counter check."""
    d = pd.read_parquet(DRIVES)
    # data HDDs logged with an odd capacity on a few days: any model that ever reports 4 TB or more
    data_models = {m for (m,) in con.execute(
        f"SELECT DISTINCT regexp_replace(model, '^(WDC|HGST|TOSHIBA|Hitachi) +', '') FROM 'data/history/*.parquet' "
        f"WHERE capacity_bytes >= {ssd.MAX_BOOT_BYTES}").fetchall()}
    d = d[~d.model.isin(data_models)].copy()
    d["group"] = d.model.map(group)
    poh = con.execute(f"""
        WITH x AS (SELECT serial_number, any_value(model) AS model,
                          arg_max(power_on_hours, date) - arg_min(power_on_hours, date) AS dh,
                          max(date) - min(date) AS dd
                   FROM '{DAILY}' WHERE date BETWEEN DATE '{ssd.START}' AND DATE '{END}' AND power_on_hours > 0
                   GROUP BY 1)
        SELECT model, count(*) AS drives, median(dh / (24.0 * dd)) AS poh_per_calendar_hour
        FROM x WHERE dd > 90 GROUP BY 1""").df()
    from bbrel.prep import CANONICAL_MODEL_SQL  # noqa: F401  (models in the drive table are canonical)
    poh["model"] = poh.model.str.replace(r"^(WDC|HGST|TOSHIBA|Hitachi) +", "", regex=True)
    poh = poh.groupby("model", as_index=False).agg(drives=("drives", "sum"),
                                                  poh_per_calendar_hour=("poh_per_calendar_hour", "median"))
    ok = set(poh[poh.poh_per_calendar_hour.between(0.9, 1.1)].model)
    d["age_used"] = d.age_ok & d.model.isin(ok)
    return d.reset_index(drop=True), poh


def fleet(d: pd.DataFrame) -> pd.DataFrame:
    by_model = afr.afr_table(d, ["group", "model"])
    by_group = afr.afr_table(d, "group").assign(model="all")
    return pd.concat([by_group, by_model]).sort_values(["group", "model"])


def by_age(d: pd.DataFrame) -> pd.DataFrame:
    x = d[d.age_used & d.group.isin(["SSD", "boot HDD"])]
    return afr.exposure_by_age_band(x, AGE_EDGES_Y, by=["group"])


def weibulls(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    x = d[d.age_used & d.group.isin(["SSD", "boot HDD"])]
    sets = [(g, "all", x[x.group == g]) for g in ("SSD", "boot HDD")]
    sets += [(g, m, s) for (g, m), s in x.groupby(["group", "model"]) if s.event.sum() >= 10]
    for g, m, s in sets:
        e, xx = s.entry_age_d.to_numpy() / 365.25, s.exit_age_d.to_numpy() / 365.25
        f = fit_weibull_ltrc(e, xx, s.event.to_numpy())
        rows.append({"group": g, "model": m, **f.summary()})
    return pd.DataFrame(rows)


def wear(con, d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of rated endurance used by age, and failures before and after passing it."""
    curves, rates = [], []
    fails = d[d.event][["serial_number", "last_date"]]
    con.register("fails", fails)
    for model, expr in WEAR.items():
        q = f"""
          WITH x AS (SELECT serial_number, date, power_on_hours / 8766.0 AS age_y, ({expr}) AS used
                     FROM '{DAILY}' WHERE model = '{model}' AND date BETWEEN DATE '{ssd.START}' AND DATE '{END}'),
               w AS (SELECT serial_number, min(date) FILTER (WHERE used >= 100) AS worn_from FROM x GROUP BY 1)
          SELECT (SELECT list({{'age_y': floor(age_y * 2) / 2, 'used': used}}) FROM x WHERE used IS NOT NULL
                  AND date IN (SELECT DISTINCT date FROM x WHERE day(date) = 1)) AS pts,
                 sum(CASE WHEN w.worn_from IS NULL OR x.date < w.worn_from THEN 1 ELSE 0 END) AS days_before,
                 sum(CASE WHEN x.date >= w.worn_from THEN 1 ELSE 0 END) AS days_after,
                 count(*) FILTER (WHERE f.serial_number IS NOT NULL AND (w.worn_from IS NULL OR x.date < w.worn_from))
                     AS fail_before,
                 count(*) FILTER (WHERE f.serial_number IS NOT NULL AND x.date >= w.worn_from) AS fail_after,
                 count(DISTINCT x.serial_number) FILTER (WHERE w.worn_from IS NOT NULL) AS drives_worn,
                 count(DISTINCT x.serial_number) AS drives
          FROM x JOIN w USING (serial_number)
          LEFT JOIN fails f ON f.serial_number = x.serial_number AND f.last_date = x.date"""
        r = con.execute(q).fetchall()[0]
        pts = pd.DataFrame(r[0])
        c = pts.groupby("age_y").used.agg(["median", lambda s: s.quantile(0.1), lambda s: s.quantile(0.9), "size"])
        c.columns = ["median", "p10", "p90", "readings"]
        c = c[c.readings >= 50].reset_index().assign(model=model)
        curves.append(c)
        slope = np.polyfit(c.age_y, c["median"], 1)[0] if len(c) > 1 else np.nan
        yb, ya = r[1] / 365.25, r[2] / 365.25
        fb, fa = int(r[3]), int(r[4])
        lo_b, hi_b = afr.poisson_ci(fb, yb) if yb > 0 else (np.nan, np.nan)
        lo_a, hi_a = afr.poisson_ci(fa, ya) if ya > 0 else (np.nan, np.nan)
        rates.append({"model": model, "group": group(model), "drives": int(r[6]), "drives_worn": int(r[5]),
                      "used_per_year_pct": float(slope),
                      "years_to_rated_endurance": float(100 / slope) if slope > 0 else np.inf,
                      "drive_years_before": yb, "failures_before": fb, "afr_before_pct": 100 * fb / yb if yb else np.nan,
                      "afr_before_lo": 100 * float(lo_b), "afr_before_hi": 100 * float(hi_b),
                      "drive_years_after": ya, "failures_after": fa, "afr_after_pct": 100 * fa / ya if ya else np.nan,
                      "afr_after_lo": 100 * float(lo_a), "afr_after_hi": 100 * float(hi_a),
                      "p_equal": afr.rate_ratio_test(fa, ya, fb, yb) if ya > 0 and yb > 0 else np.nan})
    return pd.concat(curves), pd.DataFrame(rates)


def alarms(con, d: pd.DataFrame) -> pd.DataFrame:
    """First alarm day per drive for each rule, and caught / false-alarm rates per group."""
    con.register("dr", d[["serial_number", "group", "first_date", "last_date", "event", "drive_days"]])
    a = con.execute(f"""
      WITH x AS (SELECT d.serial_number, (d.date - DATE '1970-01-01')::INT AS day,
                        {HDD_RULE} AS hdd_rule, {FLASH_RULE} AS flash_rule
                 FROM '{DAILY}' d SEMI JOIN dr USING (serial_number)
                 WHERE d.date BETWEEN DATE '{ssd.START}' - INTERVAL 10 DAY AND DATE '{END}'
                 WINDOW w7 AS (PARTITION BY d.serial_number ORDER BY d.date
                               RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND CURRENT ROW))
      SELECT dr.*, (greatest(dr.first_date::DATE, DATE '{ssd.START}') - DATE '1970-01-01')::INT AS fd,
             (dr.last_date::DATE - DATE '1970-01-01')::INT AS ld,
             min(x.day) FILTER (WHERE x.hdd_rule AND x.day >= (dr.first_date::DATE - DATE '1970-01-01')) AS hdd_first,
             min(x.day) FILTER (WHERE x.flash_rule AND x.day >= (dr.first_date::DATE - DATE '1970-01-01')) AS flash_first
      FROM dr LEFT JOIN x USING (serial_number) GROUP BY ALL""").df()
    rows = []
    for g, s in a.groupby("group"):
        args = (s.event.to_numpy(bool), s.fd.to_numpy(), s.ld.to_numpy(), s.drive_days.to_numpy())
        for rule in ("hdd", "flash"):
            p = ps.params_from_alarms(*args, s[f"{rule}_first"].to_numpy(float), LINK_D)
            rows.append({"group": g, "rule": {"hdd": "HDD rule", "flash": "flash-error rule"}[rule],
                         "drives": len(s), "failures": int(s.event.sum()),
                         "drives_alarmed": int(s[f"{rule}_first"].notna().sum()),
                         "catch": p.catch, "false_alarm_rate": p.false_alarm_rate,
                         "lead_median_d": float(np.median(p.lead_days)) if len(p.lead_days) else np.nan})
    return pd.DataFrame(rows)


def out_of_time(d: pd.DataFrame) -> pd.DataFrame:
    """Shared age curve (and a constant rate per model) fitted to SPLIT, scored on the two years after."""
    rows = []
    split, t0 = pd.Timestamp(SPLIT), pd.Timestamp(SPLIT) + pd.Timedelta(1, "D")
    for g in ("SSD", "boot HDD"):
        x = d[d.age_used & (d.group == g)].copy()
        first, last = pd.to_datetime(x.first_date), pd.to_datetime(x.last_date)
        tr = first <= split
        a0 = x.entry_age_d.to_numpy(float)
        a1 = a0 + (np.minimum(last, split) - first).dt.days.to_numpy() + 1
        failed = (x.event & (last <= split)).to_numpy()
        m = tr.to_numpy() & (a1 > a0)
        curve, _ = rl.fit_age_curve(x.model.to_numpy()[m], a0[m], a1[m], failed[m], edges_y=CURVE_EDGES_Y,
                                    min_failures=10)
        # constant rate per model on the same rows (shrunk the same way toward the group rate)
        yrs = pd.Series((a1 - a0)[m] / 365.25).groupby(x.model.to_numpy()[m]).sum()
        fl = pd.Series(failed[m].astype(float)).groupby(x.model.to_numpy()[m]).sum()
        pooled = fl.sum() / yrs.sum()
        rate = (fl + rl.SHRINK) / (yrs + rl.SHRINK / pooled)
        te = (last >= t0).to_numpy().copy()
        b0 = a0 + np.maximum((t0 - first).dt.days.to_numpy(), 0)
        b1 = x.exit_age_d.to_numpy(float)
        te &= b1 > b0
        known = np.isin(x.model.to_numpy(), list(curve.mult)) & te
        obs = int(x.event.to_numpy()[known].sum())
        exp_curve = float(curve.cumhaz(x.model.to_numpy()[known], b0[known], b1[known]).sum())
        exp_flat = float((x.model[known].map(rate).to_numpy() * (b1 - b0)[known] / 365.25).sum())
        lo, hi = afr.poisson_ci(obs, 1.0)
        for name, e in (("shared age curve", exp_curve), ("constant rate per model", exp_flat)):
            rows.append({"group": g, "model": name, "fit_end": SPLIT, "test": f"{t0.date()} to {END}",
                         "drives": int(known.sum()), "observed": obs, "expected": e, "obs_exp": obs / e,
                         "obs_exp_lo": float(lo) / e, "obs_exp_hi": float(hi) / e,
                         "train_failures": int(failed[m].sum()),
                         "curve_rate_per_year": dict(zip(CURVE_EDGES_Y, np.round(curve.rates * 365.25 * 100, 3)))
                         if name == "shared age curve" else None})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true", help="only redraw figure 56")
    ap.add_argument("--extended", action="store_true",
                    help="the window to 2026-08 with 2025-26 swaps as failures (bbrel.ssd --extended); ssd_ext_* outputs")
    a = ap.parse_args()
    if a.extended:
        global DAILY, DRIVES, END, SUFFIX
        DAILY, DRIVES, END, SUFFIX = ssd.EXT / "drive_days.parquet", ssd.EXT / "drives.parquet", ssd.EXT_END, "_ext"
    if a.figure:
        return figure()
    con = connect()
    d, poh = drives(con)
    print(f"{len(d):,} boot drives, {int(d.event.sum()):,} failures, {d.drive_days.sum() / 365.25:,.0f} drive-years; "
          f"ages used for {int(d.age_used.sum()):,}", flush=True)
    print(poh.sort_values("drives", ascending=False).round(3).to_string(index=False), flush=True)
    fl = fleet(d)
    print(fl[["group", "model", "drives", "drive_days", "failures", "afr_pct", "afr_lo", "afr_hi"]]
          .round(2).to_string(index=False), flush=True)
    ag = by_age(d)
    print(ag.round(2).to_string(index=False), flush=True)
    wb = weibulls(d)
    print(wb[["group", "model", "n", "failures", "beta", "beta_lo", "beta_hi", "eta", "regime"]].round(2)
          .to_string(index=False), flush=True)
    wc, wr = wear(con, d)
    print(wr.round(3).to_string(index=False), flush=True)
    al = alarms(con, d)
    print(al.round(4).to_string(index=False), flush=True)
    oot = out_of_time(d)
    print(oot.drop(columns=["curve_rate_per_year"]).round(3).to_string(index=False), flush=True)
    TABLES.mkdir(exist_ok=True)
    fl.to_csv(TABLES / f"ssd{SUFFIX}_fleet.csv", index=False)
    ag.to_csv(TABLES / f"ssd{SUFFIX}_age.csv", index=False)
    wb.to_csv(TABLES / f"ssd{SUFFIX}_weibull.csv", index=False)
    wc.to_csv(TABLES / f"ssd{SUFFIX}_wear_curves.csv", index=False)
    wr.to_csv(TABLES / f"ssd{SUFFIX}_wear.csv", index=False)
    al.to_csv(TABLES / f"ssd{SUFFIX}_alarms.csv", index=False)
    oot.to_csv(TABLES / f"ssd{SUFFIX}_out_of_time.csv", index=False)
    poh.to_csv(TABLES / f"ssd{SUFFIX}_power_on_check.csv", index=False)
    out = {"window": [ssd.START, END],
           "failures_from": "flags to 2024, pod swaps from 2025" if SUFFIX else "flags",
           "drives": int(len(d)), "failures": int(d.event.sum()),
           "drive_years": float(d.drive_days.sum() / 365.25), "drives_with_ages": int(d.age_used.sum()),
           "groups": {g: {"drives": int((d.group == g).sum()), "failures": int(d.event[d.group == g].sum())}
                      for g in GROUPS},
           "age_unreliable_models": sorted(set(poh[~poh.poh_per_calendar_hour.between(0.9, 1.1)].model)),
           "wear_attributes": WEAR, "link_d": LINK_D, "split": SPLIT}
    Path(f"reports/ssd{SUFFIX}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")


def figure() -> None:
    """56: boot SSDs against boot HDDs."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from bbrel.plots import SERIES, TEXT_2, save, setup
    setup()
    ag = pd.read_csv(TABLES / f"ssd{SUFFIX}_age.csv")
    fl = pd.read_csv(TABLES / f"ssd{SUFFIX}_fleet.csv")
    wc = pd.read_csv(TABLES / f"ssd{SUFFIX}_wear_curves.csv")
    wr = pd.read_csv(TABLES / f"ssd{SUFFIX}_wear.csv").set_index("model")
    al = pd.read_csv(TABLES / f"ssd{SUFFIX}_alarms.csv")
    oot = pd.read_csv(TABLES / f"ssd{SUFFIX}_out_of_time.csv")
    COL = {"SSD": SERIES[0], "boot HDD": SERIES[1], "HP S700 batch": SERIES[3], "mirrored SSD (Dell BOSS)": SERIES[2]}
    fig = plt.figure(figsize=(13.5, 10.2))
    gs = fig.add_gridspec(2, 2)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])
    gd = gs[1, 1].subgridspec(2, 1, hspace=0.75)
    ax_d1, ax_d2 = fig.add_subplot(gd[0]), fig.add_subplot(gd[1])
    pct = lambda ax: (ax.yaxis.set_minor_formatter(NullFormatter()),
                      ax.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]))

    # a: failure rate by age
    ax = ax_a
    for j, g in enumerate(("SSD", "boot HDD")):
        t = ag[(ag.group == g) & (ag.drive_years >= 50)]
        x = (t.band_lo + t.band_hi) / 2 + (j - 0.5) * 0.08
        ax.errorbar(x, t.afr_pct, yerr=[t.afr_pct - t.afr_lo.clip(lower=0.05), t.afr_hi - t.afr_pct], fmt="o-",
                    ms=6, lw=2, capsize=3, color=COL[g], label=f"{g}s" if g == "SSD" else "boot HDDs")
    ax.set_yscale("log")
    pct(ax)
    ax.set_ylim(0.2, 40)
    ax.set_xlim(0, 7.2)
    ax.set_xlabel("Age, years (power-on hours)")
    ax.set_ylabel("Annualised failure rate, % (95% interval)")
    ax.set_title("Failure rate by age, boot drives, 2019-07 to 2024", fontsize=10)
    ax.text(0.98, 0.04, "bands with 50 drive-years or more", transform=ax.transAxes, ha="right", fontsize=7.5,
            color=TEXT_2)
    ax.legend(fontsize=7.5, loc="upper right")

    # b: failure rate by model
    ax = ax_b
    t = fl[(fl.model != "all") & ((fl.drive_days / 365.25 >= 100) | (fl.group == "HP S700 batch"))].copy()
    t["dy"] = t.drive_days / 365.25
    t = t.sort_values(["group", "afr_pct"], key=lambda s: s.map({g: i for i, g in enumerate(GROUPS)})
                      if s.name == "group" else s)
    y = np.arange(len(t))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        c = COL[r.group]
        if r.failures == 0:
            ax.plot([0.05, r.afr_hi], [yi, yi], "-", lw=1.8, color=c)
            ax.plot(r.afr_hi, yi, "|", ms=9, mew=1.8, color=c)
            lab, x_, ha = f"none; below {r.afr_hi:.1f}%", r.afr_hi * 1.12, "left"
        else:
            v = r.afr_pct
            ax.errorbar(v, yi, xerr=[[v - max(r.afr_lo, 0.05)], [r.afr_hi - v]], fmt="o", ms=5, lw=1.8,
                        capsize=2.5, color=c)
            lab = f"{v:.0f}%" if v >= 100 else f"{v:.2f}%"
            x_, ha = (r.afr_lo / 1.12, "right") if r.afr_hi > 100 else (r.afr_hi * 1.12, "left")
        ax.text(x_, yi, f"{lab}, {r.failures:.0f} of {r.drives:.0f}", va="center", ha=ha, fontsize=7, color=c)
    ax.set_yticks(y, list(t.model))
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000], ["0.1", "0.3", "1", "3", "10", "30", "100", "300", "1000"])
    ax.set_xlim(0.05, 1500)
    ax.set_xlabel("Annualised failure rate, % (95% interval)")
    ax.set_title("Failure rate by model (100 drive-years or more; failures of drives)", fontsize=10)
    for g in GROUPS:
        ax.plot([], [], "o", color=COL[g], label=g)
    ax.legend(fontsize=7.5, loc="upper right")

    # c: wear
    ax = ax_c
    names = {"CT250MX500SSD1": "Crucial MX500", "Seagate BarraCuda 120 SSD ZA250CM10003": "Seagate BarraCuda 120",
             "Seagate IronWolf ZA250NM10002": "Seagate IronWolf 110", "MTFDDAV240TCB": "Micron 5100 PRO"}
    for k, (m, nm) in enumerate(names.items()):
        c = wc[wc.model == m].sort_values("age_y")
        col = [SERIES[4], SERIES[0], SERIES[5], SERIES[2]][k]
        ax.fill_between(c.age_y, c.p10, c.p90, color=col, alpha=0.15, lw=0)
        r = wr.loc[m]
        extra = ""
        if r.drive_years_after > 0:
            extra = (f": {r.afr_before_pct:.1f}% a year before rated life is used, {r.afr_after_pct:.1f}% after "
                     f"({r.failures_before:.0f} and {r.failures_after:.0f} failures)")
        ax.plot(c.age_y, c["median"], "-o", ms=4, lw=2, color=col, label=nm + extra)
    ax.axhline(100, color=TEXT_2, lw=1, ls=":")
    ax.text(0.05, 103, "rated endurance", fontsize=7.5, color=TEXT_2)
    ax.set_ylim(0, 165)
    ax.set_xlim(0, 6)
    ax.set_xlabel("Age, years (power-on hours)")
    ax.set_ylabel("Rated endurance used, % (median, 10th to 90th percentile)")
    ax.set_title("Wear: two models pass their rated endurance in service", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")

    # d1: SMART warning
    ax = ax_d1
    rows = [("boot HDD", "HDD rule", "boot HDDs, HDD rule"), ("SSD", "HDD rule", "SSDs, HDD rule"),
            ("SSD", "flash-error rule", "SSDs, flash-error rule"), ("HP S700 batch", "HDD rule", "HP S700 batch, HDD rule")]
    yy = np.arange(len(rows))[::-1]
    for yi, (g, rule, lab) in zip(yy, rows):
        r = al[(al.group == g) & (al.rule == rule)].iloc[0]
        ax.barh(yi, 100 * r.catch, color=COL[g], height=0.6)
        txt = f"{100 * r.catch:.1f}% of {r.failures:.0f}; {r.false_alarm_rate:.3f} false alarms a drive-year"
        if r.catch > 0.4:
            ax.text(1.5, yi, txt, va="center", fontsize=7.2, color="white")
        else:
            ax.text(100 * r.catch + 1, yi, txt, va="center", fontsize=7.2, color=TEXT_2)
    ax.set_yticks(yy, [r[2] for r in rows])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Failures within {LINK_D} days of the drive's first SMART alarm, %")
    ax.set_title("Warning: SMART rules catch almost no SSD failure", fontsize=10)

    # d2: out of time
    ax = ax_d2
    rows = [(g, m) for g in ("SSD", "boot HDD") for m in ("shared age curve", "constant rate per model")]
    yy = np.arange(len(rows))[::-1]
    for yi, (g, m) in zip(yy, rows):
        r = oot[(oot.group == g) & (oot.model == m)].iloc[0]
        ax.errorbar(r.obs_exp, yi, xerr=[[r.obs_exp - r.obs_exp_lo], [r.obs_exp_hi - r.obs_exp]], fmt="o", ms=6,
                    lw=2, capsize=3, color=COL[g])
        ax.text(r.obs_exp_hi + 0.04, yi, f"{r.obs_exp:.2f}: {r.observed:.0f} failures, {r.expected:.0f} expected",
                va="center", fontsize=7.2, color=TEXT_2, bbox=dict(fc=ax.get_facecolor(), ec="none", pad=1))
    ax.axvline(1, color=TEXT_2, lw=1, ls=":")
    ax.set_yticks(yy, [f"{'SSDs' if g == 'SSD' else 'boot HDDs'}, {m}" for g, m in rows])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlim(0.2, 2.6)
    ax.set_xlabel("Observed ÷ expected failures, 2023-24 (fitted to 2022)")
    ax.set_title("Forecast: the shared age curve does not carry over", fontsize=10)
    for a_, tag in zip((ax_a, ax_b, ax_c, ax_d1), "abcd"):
        a_.text(-0.02, 1.02, tag, transform=a_.transAxes, fontsize=12, fontweight="bold", ha="right")
    ax_d2.text(-0.02, 1.04, "e", transform=ax_d2.transAxes, fontsize=12, fontweight="bold", ha="right")
    fig.tight_layout()
    save(fig, f"56_ssd{SUFFIX}")


if __name__ == "__main__":
    main()

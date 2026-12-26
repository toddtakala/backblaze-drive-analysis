"""Why pending sectors now stay pending longer, and what a repair deadline would cost.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/pending_episodes.py
    PYTHONPATH=src python scripts/pending_episodes.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/pending_episodes.py --figure

Episodes are runs of days with SMART 197 above zero that start after a day at zero (bbrel.lse), on the study's
data drives. Of those that began in 2022-23, 33 % were still pending 90 days later; of those from 2025-26, 52 %.

Why. Each episode followed at least 90 days is classed by where it stands 90 days after onset: still pending,
cleared (the count went back to zero), the drive failed, or the drive was removed while pending. A logistic
regression of "still pending" on the onset study year, the drive model (models with under 300 episodes pooled by
manufacturer), age at onset (whole years, 8 and over pooled) and the pending count on the first day (1, 2-7, 8-63,
64 and over) separates a change in the mix of episodes from a change in what happens to them: the mix-adjusted
share for a year is the model's average prediction over the 2022-23 episodes with the year set to that year
(standardization). The same is done within each large model, and by datacenter where Drive Stats reports one
(from July 2023).

Cost. A deadline of D days means acting on every episode still pending D days after onset: rewriting the sector
from parity, or replacing the drive. From the episodes that began from July 2023 (Kaplan-Meier, open episodes
censored): the number of actions a year at 2025-26's onsets, and, for drives still pending at D, the chance the
drive fails within a year of the deadline (Kaplan-Meier from day D, censored at removal or the end of the data),
against the same models' failure rate. Replacing pays over rewriting when the cost of an unplanned failure over a
planned swap exceeds 1 / (P - P0). Whether a rewrite lasts is read from the episodes that cleared on their own:
the share of drives that start another episode within a year, against the onset rate of drives not pending.

Writes reports/pending_episodes.json and reports/tables/pending_episodes_*.csv; figure 74.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from bbrel import alarms, lse, timeline
from bbrel.cm_efficacy import km_cdf

PROC = Path("data/processed")
TABLES = Path("reports/tables")
OUT = Path("reports/pending_episodes.json")
METRICS = Path("reports/metrics.json")
FOLLOW = 90
BASE_YEAR, LAST_YEAR = 2022, 2025
MIN_LEVEL = 300
COUNT_BANDS = (0, 1, 7, 63, np.inf)
COUNT_LABELS = ("1", "2–7", "8–63", "64+")
ERA = pd.Timestamp("2023-07-01")
DEADLINES = (7, 14, 21, 30, 45, 63, 90)
HORIZON = 365
CF_CP = 10


def load() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    con = alarms.connect()
    dd, dr = PROC / "drive_days.parquet", PROC / "drives.parquet"
    rows = lse.positive_drive_days(con, dd, dr)
    con.close()
    drives = pd.read_parquet(dr, columns=["serial_number", "model", "manufacturer", "datacenter", "event",
                                          "first_date", "last_date", "entry_age_d", "age_ok"])
    last = int((pd.Timestamp(drives.last_date.max()) - pd.Timestamp("1970-01-01")).days)
    ep = lse.episodes(rows, drives.set_index("serial_number").event.astype(bool), last)
    first = rows.rename(columns={"day": "start", "p": "first_count"})
    ep = ep.merge(first[["serial_number", "start", "first_count"]], on=["serial_number", "start"], how="left")
    d = drives.assign(first_day=(pd.to_datetime(drives.first_date) - pd.Timestamp("1970-01-01")).dt.days,
                      last_day=(pd.to_datetime(drives.last_date) - pd.Timestamp("1970-01-01")).dt.days)
    ep = ep.merge(d[["serial_number", "model", "manufacturer", "datacenter", "event", "first_day", "last_day",
                     "entry_age_d", "age_ok"]], on="serial_number")
    ep["age"] = np.where(ep.age_ok, (ep.entry_age_d + ep.start - ep.first_day) / 365.25, np.nan)
    ep["sy"] = timeline.study_year(pd.Timestamp("1970-01-01") + pd.to_timedelta(ep.start, unit="D")).to_numpy()
    ep["count_band"] = pd.cut(ep.first_count, COUNT_BANDS, labels=COUNT_LABELS).astype(str)
    return ep, drives, last


def status_at(ep: pd.DataFrame, h: int) -> pd.Series:
    """Where an episode stands h days after onset (it must have been followed that long)."""
    return pd.Series(np.where(ep.dur > h, "pending", ep.outcome), index=ep.index)


def why(inc: pd.DataFrame, last: int) -> dict:
    f = inc[(inc.start <= last - FOLLOW) & (inc.sy >= 2018)].copy()
    f["status"] = status_at(f, FOLLOW)
    f["pending"] = (f.status == "pending").astype(float)
    by_year = (pd.crosstab(f.sy, f.status, normalize="index")
               .reindex(columns=["pending", "cleared", "failed", "removed"], fill_value=0.0))
    by_year["episodes"] = f.groupby("sy").size()
    by_year["median_first_count"] = f.groupby("sy").first_count.median()
    by_year["share_first_count_1"] = f.groupby("sy").first_count.apply(lambda x: float((x == 1).mean()))
    # the regression, on episodes with a known age
    g = f[f.age.notna() & (f.sy >= 2019)].copy()
    size = g.model.value_counts()
    g["level"] = np.where(g.model.map(size) >= MIN_LEVEL, g.model, g.manufacturer + " other")
    g["age_y"] = np.minimum(np.floor(g.age), 8).astype(int)

    def design(d: pd.DataFrame, cols: dict) -> np.ndarray:
        out = [np.ones(len(d))]
        for c, levels in cols.items():
            out += [(d[c].to_numpy() == L).astype(float) for L in levels[1:]]
        return np.column_stack(out)

    years = sorted(g.sy.unique())
    cols = {"sy": [BASE_YEAR] + [y for y in years if y != BASE_YEAR],
            "level": sorted(g.level.unique(), key=lambda L: -size.get(L, 0)),
            "age_y": sorted(g.age_y.unique()), "count_band": list(COUNT_LABELS)}
    X = design(g, cols)
    fit = sm.GLM(g.pending, X, family=sm.families.Binomial()).fit()
    base = g[g.sy == BASE_YEAR]
    adj = {}
    for y in years:
        Xb = design(base.assign(sy=y), cols)
        adj[int(y)] = float(fit.predict(Xb).mean())
    raw = g.groupby("sy").pending.mean()
    yt = pd.DataFrame({"raw": raw, "mix_adjusted": pd.Series(adj)}).rename_axis("sy").reset_index()
    yt["label"] = yt.sy.map(timeline.label)
    # within each large model, 2022-23 against 2025-26
    wm = []
    for m, x in f.groupby("model"):
        a, b = x[x.sy == BASE_YEAR], x[x.sy == LAST_YEAR]
        if len(a) >= 100 and len(b) >= 100:
            wm.append({"model": m, "manufacturer": x.manufacturer.iloc[0], f"n_{BASE_YEAR}": len(a),
                       f"n_{LAST_YEAR}": len(b), f"pending_{BASE_YEAR}": a.pending.mean(),
                       f"pending_{LAST_YEAR}": b.pending.mean(),
                       f"removed_{BASE_YEAR}": (a.status == "removed").mean(),
                       f"removed_{LAST_YEAR}": (b.status == "removed").mean(),
                       f"cleared_{BASE_YEAR}": (a.status == "cleared").mean(),
                       f"cleared_{LAST_YEAR}": (b.status == "cleared").mean()})
    wm = pd.DataFrame(wm).sort_values(f"n_{LAST_YEAR}", ascending=False)
    # by datacenter, where reported
    dc = f[f.datacenter.notna() & (f.sy >= 2023)]
    dct = dc.groupby(["datacenter", "sy"]).agg(episodes=("pending", "size"), pending=("pending", "mean")).reset_index()
    dct = dct[dct.episodes >= 100]
    # odds ratio for the last year against the base, raw and adjusted
    i_last = 1 + cols["sy"][1:].index(LAST_YEAR)
    ci = fit.conf_int().iloc[i_last]
    return {"by_year": by_year.reset_index().assign(label=lambda t: t.sy.map(timeline.label)),
            "standardized": yt, "within_model": wm, "datacenter": dct,
            "or_last": {"or": float(np.exp(fit.params.iloc[i_last])), "lo": float(np.exp(ci.iloc[0])),
                        "hi": float(np.exp(ci.iloc[1]))},
            "regression_episodes": int(len(g)), "levels": len(cols["level"])}


def cost(inc: pd.DataFrame, drives: pd.DataFrame, last: int) -> dict:
    start = int((ERA - pd.Timestamp("1970-01-01")).days)
    e = inc[inc.start >= start].copy()
    ended = (e.outcome != "open").to_numpy()
    grid = np.array(DEADLINES)
    S = 1 - km_cdf(e.dur.to_numpy(), ended, grid)
    onsets = int((inc.sy == LAST_YEAR).sum())
    fleet = int((drives.last_date == drives.last_date.max()).sum())     # drives in service on the last day
    afr = pd.read_csv(TABLES / "afr_by_model.csv").set_index("model").afr_pct / 100
    rows = []
    for D, s in zip(grid, S):
        at = e[e.dur > D]                                 # still pending at the deadline (and in service)
        t = (at.last_day - (at.start + D)).to_numpy().astype(float)
        ev = at.event.to_numpy().astype(bool)          # the drive's exit is a failure; otherwise censored
        p1 = float(km_cdf(t, ev, np.array([HORIZON]))[0])
        p30 = float(km_cdf(t, ev, np.array([30]))[0])
        p0 = float((1 - np.exp(-at.model.map(afr).fillna(afr.mean()))).mean())
        rows.append({"deadline_d": int(D), "still_pending": float(s), "actions_per_year": onsets * float(s),
                     "actions_per_1000_drives": 1000 * onsets * float(s) / fleet if fleet else None,
                     "episodes_at_deadline": int(len(at)), "p_fail_30d": p30, "p_fail_1y": p1, "p0_1y": p0,
                     "break_even_cf_cp": 1 / (p1 - p0) if p1 > p0 else None})
    tab = pd.DataFrame(rows)
    # does clearing last? another episode within a year of a clearing, on drives still in service
    o = inc.sort_values(["serial_number", "start"]).copy()
    o["next_start"] = o.groupby("serial_number").start.shift(-1)
    cl = o[(o.outcome == "cleared") & (o.end <= last - HORIZON)]
    gap = cl.next_start - cl.end
    t = np.where(gap.notna(), gap, cl.last_day - cl.end).astype(float)
    ev = gap.notna().to_numpy()
    recur = float(km_cdf(t, ev, np.array([HORIZON]))[0])
    first_next = cl
    L = json.loads(METRICS.read_text())["lse"] if METRICS.exists() else {}
    base_onset = 1 - np.exp(-L.get("onsets_per_100_drive_years", 2.7) / 100)
    return {"table": tab, "onsets_last_year": onsets, "fleet": fleet, "episodes_since": str(ERA.date()),
            "episodes": int(len(e)), "recur_1y_after_clearing": recur, "clearings": int(len(first_next)),
            "onset_1y_not_pending": float(base_onset), "cf_cp": CF_CP}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    ep, drives, last = load()
    inc = ep[ep.incident].copy()
    print(f"{len(ep):,} episodes, {len(inc):,} incident", flush=True)
    w = why(inc, last)
    print(w["by_year"].round(3).to_string(), "\n", w["standardized"].round(3).to_string(), "\n",
          w["within_model"].round(3).to_string(), "\n", w["datacenter"].round(3).to_string(), "\n", w["or_last"],
          flush=True)
    c = cost(inc, drives, last)
    print(c["table"].round(4).to_string(), "\n", {k: v for k, v in c.items() if k != "table"}, flush=True)
    TABLES.mkdir(exist_ok=True)
    for k in ("by_year", "standardized", "within_model", "datacenter"):
        w[k].to_csv(TABLES / f"pending_episodes_{k}.csv", index=False)
    c["table"].to_csv(TABLES / "pending_episodes_deadline_cost.csv", index=False)
    res = {"follow_days": FOLLOW, "base_year": timeline.label(BASE_YEAR), "last_year": timeline.label(LAST_YEAR),
           **{k: (v.replace({np.nan: None}).to_dict(orient="records") if isinstance(v, pd.DataFrame) else v)
              for k, v in w.items()},
           "cost": {k: (v.replace({np.nan: None}).to_dict(orient="records") if isinstance(v, pd.DataFrame) else v)
                    for k, v in c.items()}}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT_2, save, setup
    setup()
    r = json.loads(OUT.read_text())
    by = pd.DataFrame(r["by_year"])
    st = pd.DataFrame(r["standardized"])
    wm = pd.DataFrame(r["within_model"]).head(8)
    ct = pd.DataFrame(r["cost"]["table"])
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0, 1.1]})

    a = ax[0]
    x = np.arange(len(by))
    bottom = np.zeros(len(by))
    for key, lab, col in (("pending", "still pending", SERIES[3]), ("cleared", "cleared", SERIES[2]),
                          ("failed", "drive failed", SERIES[7]), ("removed", "drive removed", NEUTRAL)):
        a.bar(x, 100 * by[key], bottom=100 * bottom, color=col, width=0.72, label=lab)
        bottom += by[key].to_numpy()
    xi = {int(s): i for i, s in enumerate(by.sy)}
    a.plot([xi[int(s)] for s in st.sy], 100 * st.mix_adjusted, color=SERIES[0], lw=2, marker="o",
           label="still pending, 2022–23's mix of episodes")
    a.set_xticks(x, by.label, rotation=35, fontsize=8)
    a.set(ylabel="% of episodes, 90 days after onset", ylim=(0, 100),
          title="Where an episode stands 90 days on\nby the study year it started in")
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

    a = ax[1]
    b0, b1 = f"pending_{2022}", f"pending_{2025}"
    y = np.arange(len(wm))[::-1]
    for yi, (_, row) in zip(y, wm.iterrows()):
        a.plot([100 * row[b0], 100 * row[b1]], [yi, yi], color=TEXT_2, lw=1, zorder=1)
    a.scatter(100 * wm[b0], y, color=NEUTRAL, s=36, zorder=2, label=r["base_year"])
    a.scatter(100 * wm[b1], y, color=SERIES[3], s=36, zorder=3, label=r["last_year"])
    a.set_yticks(y, wm.model, fontsize=8.5)
    a.set(xlabel="% still pending 90 days after onset", xlim=(0, 100),
          title="Within each model\nlarge models with 100+ episodes in both years")
    a.legend(fontsize=8.5, loc="lower right")

    a = ax[2]
    a.bar(np.arange(len(ct)), ct.actions_per_year, color=SERIES[0], width=0.65, label="actions a year (left)")
    for i, v in enumerate(ct.actions_per_year):
        a.text(i, v / 2, f"{v:,.0f}", ha="center", fontsize=8, rotation=90, color="white")
    a.set_xticks(np.arange(len(ct)), [f"{d} d" for d in ct.deadline_d])
    a.set(ylabel=f"episodes still pending at the deadline, a year", xlabel="repair deadline",
          title="What a deadline asks for\nat 2025–26's onsets, and the risk of the drives left")
    b = a.twinx()
    b.plot(np.arange(len(ct)), 100 * ct.p_fail_1y, color=SERIES[7], lw=2, marker="o",
           label="drive fails within a year of the deadline (right)")
    b.plot(np.arange(len(ct)), 100 * ct.p0_1y, color=SERIES[7], lw=1, ls="--", label="same models, any drive")
    b.set_ylim(0, max(30, 100 * ct.p_fail_1y.max() * 1.6))
    a.set_ylim(0, ct.actions_per_year.max() * 1.45)
    b.set_ylabel("%")
    b.grid(False)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "74_pending_episodes")


if __name__ == "__main__":
    main()

"""The pending-sector rate projected as the fleet ages, and the repair deadline it would need.

    PYTHONPATH=src BBREL_DUCKDB_MEMORY=48GB python scripts/lse_projection.py      # after pending_deadline.py
    PYTHONPATH=src python scripts/run_all.py --fault-tree                          # prices the projection on the tree
    PYTHONPATH=src python scripts/lse_projection.py --figure
    PYTHONPATH=src BBREL_THEME=dark BBREL_FIG_DIR=figures_dark python scripts/lse_projection.py --figure

The share of drive-days with a pending sector (SMART 197 above zero) has risen every study year, from 0.77 % in
2021-22 to 2.11 % in 2025-26, and both repair deadlines (the FMEA's 63 days, the fault tree's 30) rest on rates
measured before the end of the data. This asks what the next two study years would need.

Rates. Two Poisson regressions on drive-day cells (study year x model x whole year of age, 8 and over pooled):
onsets (a count going from zero to above zero) per drive-day not pending, and pending drive-days per drive-day,
each on model, whole year of age and a slope in age for each model, fitted to the last three study years. A model
with fewer than 500,000 drive-days in the fit is pooled with its manufacturer's other small models.

Backtests. (1) Fitted on 2021-22 to 2023-24 and applied to the drive-day mix actually seen in 2024-25 and 2025-26.
(2) Ex ante: fitted on 2022-23 to 2024-25, the fleet on 1 October 2025 aged one year under the exits and installs of
2024-25, against what 2025-26 measured. (3) Persistence: 2024-25's rate held. The regression has run high on onsets
(the drives that develop pending sectors leave first, so the age curve across models is steeper than any cohort's)
and persistence low, so the projection is a bracket: 2025-26's rate held, and the regression's.

Fleet. The drives in service on the last day, aged forward a year at a time. Each whole year of age keeps the
share of drives that stayed through 2025-26 (failures, retirements and migrations together); installs continue at
2025-26's count and model mix. A drive's year is spread over the ages it passes through. Scenarios: as in 2025-26;
no retirements (only the installs change the mix: an upper bound); every drive retired at 7 years and replaced by
the install mix.

Episode length. Episodes by the study year they start in, among those followed at least 90 days: the share still
pending 90 days on.

Deadlines. With a repair deadline, prevalence is onset rate x mean time pending capped at the deadline, so a higher
onset rate scales it in proportion: the FMEA deadline is the longest whose prevalence, from the 2015-26 episodes'
durations at the projected onset rate, stays at the 17+3 target (a critical rebuild meets no pending sector 95 % of
the time). For the fault tree, g = projected onset rate / the rate of the tome check's window (July 2023 to
September 2026), and each deadline's chance that a 17-drive read meets a pending sector becomes
1 - (1 - q)^g; scripts/run_all.py --fault-tree prices it.

Writes reports/lse_projection.json and reports/tables/lse_projection*.csv; figure 73.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from bbrel import alarms, lse, timeline
from bbrel.paths import DATA as PROC

TABLES = Path("reports/tables")
OUT = Path("reports/lse_projection.json")
DEADLINE = Path("reports/pending_deadline.json")
METRICS = Path("reports/metrics.json")
AGE_MAX = 8          # drives of 9 years and over are too few to fit (under 20,000 drive-days)
MIN_DAYS = 500_000
RETIRE_AT = 7
FMEA_SURVIVE, READ = 0.95, 17
SCENARIOS = ("as in 2025–26", "no retirements", f"retire at {RETIRE_AT} years")
HELD = "2025–26 rate held"


def cells(con) -> pd.DataFrame:
    """Drive-days by study year, model and whole year of age: days, pending days, days at risk and onsets."""
    dd, dr = PROC / "drive_days.parquet", PROC / "drives.parquet"
    return con.execute(f"""
        WITH x AS (
          SELECT d.date, m.model, m.manufacturer, m.age_ok, d.power_on_hours, d.pending_sectors > 0 AS pos,
                 lag(d.pending_sectors > 0) OVER (PARTITION BY d.serial_number ORDER BY d.date) AS prev_pos
          FROM '{dd}' d JOIN '{dr}' m USING (serial_number)
          WHERE d.pending_sectors IS NOT NULL AND d.date <= m.last_date)
        SELECT year(date + INTERVAL 92 DAY) - 1 AS sy, model, manufacturer,
               least(floor(power_on_hours / 8766.0), {AGE_MAX})::INT AS age,
               count(*) AS days, sum(pos::INT) AS pos_days, sum((NOT pos)::INT) AS risk_days,
               sum((pos AND prev_pos = false)::INT) AS onsets
        FROM x WHERE age_ok AND power_on_hours IS NOT NULL AND date >= DATE '2020-10-01' GROUP BY ALL""").df()


def snapshot(con, day: str) -> pd.DataFrame:
    """Drives in service on a day: model, manufacturer, age in years, and the last day each was seen."""
    dd, dr = PROC / "drive_days.parquet", PROC / "drives.parquet"
    return con.execute(f"""
        SELECT d.serial_number, m.model, m.manufacturer, d.power_on_hours / 8766.0 AS age, m.last_date, m.age_ok
        FROM '{dd}' d JOIN '{dr}' m USING (serial_number)
        WHERE d.date = DATE '{day}' AND d.power_on_hours IS NOT NULL""").df()


def installs(con, year: int) -> pd.DataFrame:
    """Drives that joined the study during a study year, new (under 60 days of power-on): model and manufacturer."""
    a, b = timeline.year_span(year)
    return con.execute(f"""
        SELECT model, manufacturer, count(*) AS n FROM '{PROC / "drives.parquet"}'
        WHERE first_date BETWEEN DATE '{a}' AND DATE '{b}' AND entry_age_d < 60 GROUP BY ALL""").df()


class Rates:
    """Poisson regressions of onsets and pending days on model, age and a slope in age for each model."""

    def __init__(self, c: pd.DataFrame, years: list[int]):
        f = c[c.sy.isin(years)]
        size = f.groupby("model").days.sum()
        mfr = f.groupby("model").manufacturer.first()
        self.big = set(size[size >= MIN_DAYS].index)
        self.mfr_levels = set(mfr[~mfr.index.isin(self.big)].values)
        g = f.assign(level=self.level(f.model, f.manufacturer).to_numpy()).groupby(["level", "age"], as_index=False)[
            ["days", "pos_days", "risk_days", "onsets"]].sum()
        self.levels = sorted(g.level.unique())
        self.ref = g.groupby("level").days.sum().idxmax()
        self.fits = {}
        for what, y, expo in (("onset", "onsets", "risk_days"), ("prev", "pos_days", "days")):
            X = self.design(g.level, g.age)
            res = sm.GLM(g[y], X, family=sm.families.Poisson(), offset=np.log(g[expo])).fit(scale="X2")
            self.fits[what] = res

    def level(self, model, manufacturer) -> pd.Series:
        model, manufacturer = pd.Series(model).reset_index(drop=True), pd.Series(manufacturer).reset_index(drop=True)
        return pd.Series(np.where(model.isin(self.big), model, manufacturer + " other"))

    def design(self, level, age) -> np.ndarray:
        level, age = np.asarray(level), np.asarray(age)
        cols = [np.ones(len(level))]
        cols += [(level == L).astype(float) for L in self.levels if L != self.ref]
        cols += [(age == a).astype(float) for a in range(1, AGE_MAX + 1)]
        # each model its own slope in age about the shared age curve
        cols += [(level == L) * age.astype(float) for L in self.levels if L != self.ref]
        return np.column_stack(cols)

    def known(self, model, manufacturer) -> np.ndarray:
        lv = self.level(model, manufacturer)
        # a model with no data in the fit and no small-model pool of its manufacturer takes the reference level
        return np.where(lv.isin(self.levels), lv, self.ref)

    def rate(self, what: str, mix: pd.DataFrame) -> float:
        """Weighted mean rate per day over a mix (model, manufacturer, age, w)."""
        X = self.design(self.known(mix.model, mix.manufacturer), mix.age)
        w = mix.w.to_numpy() / mix.w.sum()
        return float(w @ np.exp(np.minimum(X @ self.fits[what].params.to_numpy(), 0.0)))   # at most 1 a day


def spread(age: np.ndarray, w: np.ndarray, base: pd.DataFrame) -> pd.DataFrame:
    """A year lived from age a - 0.5 to a + 0.5, spread over whole years of age by overlap."""
    out = []
    for lo in range(AGE_MAX + 1):
        hi = lo + 1 if lo < AGE_MAX else 1e9
        ov = np.clip(np.minimum(age + 0.5, hi) - np.maximum(age - 0.5, lo), 0, None)
        if lo == 0:
            ov = ov + np.clip(0 - (age - 0.5), 0, None)
        out.append(base.assign(age=lo, w=w * ov))
    m = pd.concat(out, ignore_index=True)
    return m[m.w > 0]


def stay_by_age(snap: pd.DataFrame, year_end) -> pd.Series:
    """Share of the drives in service at the start of a year still in service at its end, by whole year of age."""
    snap = snap[snap.age_ok]
    s = snap.assign(a=np.minimum(np.floor(snap.age), AGE_MAX).astype(int),
                    stay=pd.to_datetime(snap.last_date) >= pd.Timestamp(year_end))
    return s.groupby("a").stay.mean().reindex(range(AGE_MAX + 1)).ffill().bfill()


def age_forward(snap: pd.DataFrame, stay: pd.Series, inst: pd.DataFrame, years: int, scenario: str) -> list[pd.DataFrame]:
    """Drive-day mix of each of the next `years` study years: survivors of the snapshot aged forward, plus each
    year's installs (half a year of service in their first year)."""
    base = snap[["model", "manufacturer"]].reset_index(drop=True)
    age0, w = snap.age.to_numpy(), np.ones(len(snap))
    mix_new = inst.assign(share=inst.n / inst.n.sum())
    n_new = float(inst.n.sum())
    cohorts, out = [], []          # each cohort: (age at the start of the year, weight)
    for y in range(years):
        a = age0 + y
        p_bau = stay.reindex(np.minimum(np.floor(a), AGE_MAX).astype(int)).to_numpy()
        p = p_bau
        if scenario == "no retirements":
            p = np.ones_like(p)
        if scenario.startswith("retire at"):
            p = np.where(a + 1 > RETIRE_AT, 0.0, p)
        # drives retired beyond the usual exits are replaced, on top of the usual installs
        n_y = n_new + (float((w * (p_bau - p)).sum()) if scenario.startswith("retire at") else 0.0)
        # the year lived: the drives that leave count half a year
        live = w * (p + (1 - p) * 0.5)
        parts = [spread(a + 0.5, live, base)]
        new_cohorts = []
        for c_age, c_w in cohorts:
            q = stay.reindex([min(int(c_age), AGE_MAX)]).iloc[0] if scenario != "no retirements" else 1.0
            parts.append(spread(np.full(len(mix_new), c_age + 0.5), mix_new.share.to_numpy() * c_w * (q + (1 - q) / 2),
                                mix_new[["model", "manufacturer"]].reset_index(drop=True)))
            new_cohorts.append((c_age + 1, c_w * q))
        # this year's installs, joining evenly through it: half a year at an average age of three months
        parts.append(mix_new[["model", "manufacturer"]].assign(age=0, w=mix_new.share.to_numpy() * n_y * 0.5))
        out.append(pd.concat(parts, ignore_index=True))
        cohorts = new_cohorts + [(0.5, n_y)]
        w = w * p
    return out


def actual_mix(c: pd.DataFrame, year: int) -> pd.DataFrame:
    return c[c.sy == year].rename(columns={"days": "w"})[["model", "manufacturer", "age", "w"]]


def observed(c: pd.DataFrame, year: int) -> tuple[float, float]:
    f = c[c.sy == year]
    return float(f.onsets.sum() / f.risk_days.sum() * lse.Y), float(f.pos_days.sum() / f.days.sum())


def episodes_full() -> pd.DataFrame:
    con = alarms.connect()
    rows = lse.positive_drive_days(con, PROC / "drive_days.parquet", PROC / "drives.parquet")
    con.close()
    drives = pd.read_parquet(PROC / "drives.parquet", columns=["serial_number", "event", "last_date"])
    last = int((pd.Timestamp(drives.last_date.max()) - pd.Timestamp("1970-01-01")).days)
    ep = lse.episodes(rows, drives.set_index("serial_number").event.astype(bool), last)
    inc = ep[ep.incident].copy()
    inc["sy"] = timeline.study_year(pd.Timestamp("1970-01-01") + pd.to_timedelta(inc.start, unit="D")).to_numpy()
    inc["last_day"] = last
    return inc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    if ap.parse_args().figure:
        return figure()
    con = alarms.connect()
    c = cells(con)
    print(f"{len(c):,} cells, {c.days.sum():,} drive-days", flush=True)
    last = 2025
    snaps = {y: snapshot(con, str(timeline.year_span(y)[0])) for y in (2024, 2025)}
    end = snapshot(con, str(timeline.year_span(last)[1]))
    inst = {y: installs(con, y) for y in (2024, 2025)}
    con.close()
    for y, s in snaps.items():
        print(f"snapshot {y}: {len(s):,} drives; installs {inst[y].n.sum():,}", flush=True)
    print(f"end snapshot: {len(end):,} drives", flush=True)

    by_year = c.groupby("sy")[["days", "pos_days", "risk_days", "onsets"]].sum()
    by_year["onset_per_drive_year"] = by_year.onsets / by_year.risk_days * lse.Y
    by_year["prevalence"] = by_year.pos_days / by_year.days

    # backtest 1: fitted before, on the mix actually seen
    r1 = Rates(c, [2021, 2022, 2023])
    bt = []
    for y in (2023, 2024, 2025):
        mix = actual_mix(c, y)
        o_on, o_pr = observed(c, y)
        bt.append({"kind": "fitted 2021–22 to 2023–24, actual mix", "year": timeline.label(y), "in_fit": y <= 2023,
                   "onset_obs": o_on, "onset_pred": r1.rate("onset", mix) * lse.Y,
                   "prev_obs": o_pr, "prev_pred": r1.rate("prev", mix)})
    # backtest 2: ex ante, the fleet on 1 Oct 2025 aged under 2024-25's exits and installs
    r2 = Rates(c, [2022, 2023, 2024])
    st24 = stay_by_age(snaps[2024], timeline.year_span(2024)[1])
    s25 = snaps[2025][snaps[2025].age_ok]
    mix = age_forward(s25, st24, inst[2024], 1, SCENARIOS[0])[0]
    o_on, o_pr = observed(c, 2025)
    bt.append({"kind": "ex ante: fitted 2022–23 to 2024–25, fleet of 1 Oct 2025 aged", "year": timeline.label(2025),
               "in_fit": False, "onset_obs": o_on, "onset_pred": r2.rate("onset", mix) * lse.Y,
               "prev_obs": o_pr, "prev_pred": r2.rate("prev", mix),
               "mean_age_pred": float((mix.age * mix.w).sum() / mix.w.sum()),
               "mean_age_obs": float((lambda a: (a.age * a.w).sum() / a.w.sum())(actual_mix(c, 2025)))})
    o24, p24 = observed(c, 2024)
    bt.append({"kind": "persistence: 2024–25 held flat", "year": timeline.label(2025), "in_fit": False,
               "onset_obs": o_on, "onset_pred": o24, "prev_obs": o_pr, "prev_pred": p24})
    bt = pd.DataFrame(bt)
    bt["onset_error"] = bt.onset_pred / bt.onset_obs - 1
    bt["prev_error"] = bt.prev_pred / bt.prev_obs - 1
    print(bt.round(4).to_string(), flush=True)

    # the projection: fitted on the last three years, the fleet on the last day aged forward
    r = Rates(c, [2023, 2024, 2025])
    st = stay_by_age(snaps[2025], timeline.year_span(2025)[1])
    e = end[end.age_ok]
    dl = json.loads(DEADLINE.read_text())
    era_onset = dl["onset_per_drive_year"]
    L = json.loads(METRICS.read_text())["lse"]
    full_onset = L["onsets_per_100_drive_years"] / 100
    inc = episodes_full()
    dur, ended = inc.dur.to_numpy(), (inc.outcome != "open").to_numpy()
    # has an episode come to last longer? episodes by the study year they start in, followed 90 days
    f90 = inc[inc.start <= inc.last_day - 90]
    lasting = pd.DataFrame([{"sy": int(y), "label": timeline.label(int(y)), "episodes": len(g),
                             "still_pending_90d": float((g.dur > 90).mean()),
                             "mean_days_pending_cap_90": float(np.minimum(g.dur, 90).mean())}
                            for y, g in f90.groupby("sy") if y >= 2018])
    print(lasting.round(3).to_string(), flush=True)
    target = lse.prevalence_needed(FMEA_SURVIVE, READ)
    o25, p25 = observed(c, last)
    rows = [{"scenario": "measured", "year": timeline.label(last), "onset": o25, "prevalence": p25}]
    rows += [{"scenario": HELD, "year": timeline.label(last + 1 + i), "onset": o25, "prevalence": p25}
             for i in range(2)]
    for sc in SCENARIOS:
        for i, mix in enumerate(age_forward(e, st, inst[2025], 2, sc)):
            rows.append({"scenario": sc, "year": timeline.label(last + 1 + i), "onset": r.rate("onset", mix) * lse.Y,
                         "prevalence": r.rate("prev", mix),
                         "mean_age": float((mix.age * mix.w).sum() / mix.w.sum()),
                         "share_7y": float(mix.w[mix.age >= 7].sum() / mix.w.sum())})
    pj = pd.DataFrame(rows)
    pj["fmea_deadline"] = [lse.deadline_for(target, x, dur, ended) for x in pj.onset]
    pj["g_tree"] = pj.onset / era_onset
    print(pj.round(4).to_string(), flush=True)

    TABLES.mkdir(exist_ok=True)
    lasting.to_csv(TABLES / "lse_projection_episode_length.csv", index=False)
    bt.to_csv(TABLES / "lse_projection_backtest.csv", index=False)
    pj.to_csv(TABLES / "lse_projection.csv", index=False)
    by_year.reset_index().assign(label=lambda t: t.sy.map(timeline.label)).to_csv(
        TABLES / "lse_projection_by_year.csv", index=False)
    n_lv = len(r.levels)
    age_eff = {w: {a: float(np.exp(r.fits[w].params.iloc[n_lv - 1 + a])) for a in range(1, AGE_MAX + 1)}
               for w in ("onset", "prev")}
    res = {"fit_years": "2023–26", "drive_days": int(c.days.sum()), "levels": len(r.levels),
           "dispersion": {w: float(r.fits[w].scale) for w in r.fits},
           "age_ratio_vs_first_year": age_eff,
           "stay_by_age": st.round(4).to_dict(), "installs_2025": int(inst[2025].n.sum()),
           "fleet_end": int(len(e)), "era_onset_per_drive_year": era_onset,
           "full_history_onset_per_drive_year": full_onset, "fmea_target_prevalence": target,
           "fmea_deadline_full_history": lse.deadline_for(target, full_onset, dur, ended),
           "episode_length_by_onset_year": lasting.to_dict(orient="records"),
           "backtest": bt.replace({np.nan: None}).to_dict(orient="records"), "projection": pj.replace({np.nan: None}).to_dict(orient="records"),
           "by_year": by_year.reset_index().to_dict(orient="records")}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")


def figure() -> None:
    import matplotlib.pyplot as plt
    from bbrel.plots import NEUTRAL, SERIES, TEXT, TEXT_2, save, setup
    setup()
    res = json.loads(OUT.read_text())
    by = pd.DataFrame(res["by_year"])
    by = by[by.sy >= 2018]
    pj = pd.DataFrame(res["projection"])
    lasting = pd.DataFrame(res["episode_length_by_onset_year"])
    ft = pd.DataFrame(json.loads(METRICS.read_text())["fault_tree"].get("repair_deadline", {}).get("projection", []))
    last = int(by.sy.max())
    cols = {HELD: NEUTRAL, SCENARIOS[0]: SERIES[0], SCENARIOS[1]: SERIES[7], SCENARIOS[2]: SERIES[2]}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.3), gridspec_kw={"width_ratios": [1.25, 0.9, 1.1]})

    a = ax[0]
    x0 = by.sy.to_numpy()
    a.plot(x0, 100 * by.prevalence, color=SERIES[3], lw=2, marker="o", label="drive-days with a pending sector, %")
    a.plot(x0, 100 * by.onset_per_drive_year, color=SERIES[1], lw=2, marker="s",
           label="new episodes per 100 drive-years")
    m = pj[pj.scenario == "measured"].iloc[0]
    for sc in (HELD, SCENARIOS[0]):
        t = pj[pj.scenario == sc]
        xs = np.r_[last, last + 1 + np.arange(len(t))]
        for col_, key in ((SERIES[3], "prevalence"), (SERIES[1], "onset")):
            a.plot(xs, np.r_[100 * m[key], 100 * t[key]], color=col_, lw=1.6, ls=":" if sc == HELD else "--",
                   marker="o", ms=4)
    t = pj[pj.scenario == SCENARIOS[0]]
    bt = {b["kind"].split(":")[0]: b for b in res["backtest"]}
    a.text(last + 2.1, 100 * t.onset.iloc[-1], f"model and age\n(ran {100 * bt['ex ante']['onset_error']:+.0f} %\n"
           "one year ahead)", fontsize=8, va="center", color=TEXT_2)
    a.text(last + 2.1, 100 * m.onset, "held", fontsize=8, va="center", color=TEXT_2)
    a.set_xticks(list(x0) + [last + 1, last + 2], [timeline.label(int(y)) for y in x0] +
                 [timeline.label(last + 1), timeline.label(last + 2)], rotation=35, fontsize=8)
    a.set_xlim(x0.min() - 0.3, last + 3.3)
    a.set(ylim=(0, None), title="Onsets level since 2023–24, the share\npending still rising: measured and projected")
    a.legend(fontsize=8.5, loc="upper left")

    a = ax[1]
    xs = np.arange(len(lasting))
    a.bar(xs, 100 * lasting.still_pending_90d, color=SERIES[3], width=0.7)
    for xi, v in zip(xs, lasting.still_pending_90d):
        a.text(xi, 100 * v + 1, f"{100 * v:.0f}%", ha="center", fontsize=8.5)
    a.set_xticks(xs, lasting.label, rotation=35, fontsize=8)
    a.set(ylabel="%", ylim=(0, 70), title="Episodes still pending 90 days on\nby the study year they started in")

    a = ax[2]
    yrs = [timeline.label(last + 1), timeline.label(last + 2)]
    w = 0.2
    full = res["fmea_deadline_full_history"]
    a.axhline(full, color=TEXT_2, lw=1, ls="--")
    a.text(1.75, full + 1, f"at the 2015–26 rate: {full} d", fontsize=8, color=TEXT_2, ha="right")
    for jj, (sc, col_) in enumerate(cols.items()):
        t = pj[pj.scenario == sc]
        xs = np.arange(len(t)) + (jj - 1.5) * w
        a.bar(xs, t.fmea_deadline, width=w * 0.9, color=col_, label=sc)
        for xi, v in zip(xs, t.fmea_deadline):
            a.text(xi, v + 0.8, f"{v:.0f}", ha="center", fontsize=8)
        if len(ft):
            f = ft[ft.scenario == sc]
            a.scatter(xs, f.deadline_for_1e6, marker="D", color=SERIES[5], edgecolor=TEXT, linewidth=1, zorder=3, s=34,
                      label="fault tree, 1 in a million" if jj == 0 else None)
    a.set_xticks(range(len(yrs)), yrs)
    a.set(ylabel="longest repair deadline, days", ylim=(0, full + 22),
          title=f"The repair deadline the rate needs\nbars: the FMEA's 17+3 target; {m.fmea_deadline:.0f} d at the "
                "2025–26 rate")
    a.legend(fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    save(fig, "73_lse_projection")


if __name__ == "__main__":
    main()

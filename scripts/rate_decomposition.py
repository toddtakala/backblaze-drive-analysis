"""Failure rates over time, split into trend, seasons and what is left, for the fleet and for each current drive model.

    PYTHONPATH=src python scripts/rate_decomposition.py            # needs Keras (TensorFlow) and the daily counts; figures 93, 94
    PYTHONPATH=src python scripts/rate_decomposition.py --figure   # redraw the figures from the tables

The model is in bbrel.ratedecomp: a Poisson count model whose log rate is a network's trend plus a weekday effect plus a
time-of-year effect. Three fits:

    choices     how far the trend may bend, by leaving out blocks of eight weeks; and how a forecast continues the trend,
                on the year to September 2025 with the network fitted to the year before
    fleet       one series, every day from October 2017: the decomposition, checked against a classical one (STL on
                weekly rates) and against a Poisson regression with a piecewise-linear trend
    models      every current drive model with at least 100 failures, one network: a trend each, the seasons shared
    held out    both fitted only to September 2025, then asked for the year after, against last year's rate carried
                forward, which is the baseline the study's other forecasts lose to

Writes reports/rate_decomposition.json, reports/tables/rate_decomposition_*.csv and reports/figures/9{3,4}_*.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from bbrel import ratedecomp as rd  # noqa: E402
from bbrel.paths import DATA, FIGURES, REPORTS, TABLES  # noqa: E402

START, EARLIER, SPLIT, END = "2017-10-01", "2024-09-30", "2025-09-30", "2026-09-30"
WAVES = (1, 2, 4)                          # choices for the trend: its shortest wave is 12, 6 or 3 years
RULES = ("last value", "last year's average", "continued")
FOLDS, BLOCK_WEEKS = 4, 8
FREE_WAVES = 8
MIN_FAILURES = 100
EPOCHS, SEED = int(os.environ.get("BBREL_RATE_EPOCHS", 300)), 7        # a dry run sets a few epochs
OUT = REPORTS / "rate_decomposition.json"


def load() -> pd.DataFrame:
    """One row per drive model and day: drives in service and failures, for the models reporting in the latest quarter."""
    d = duckdb.sql(f"""SELECT date, model, sum(drives) AS drives, sum(failures) AS failures FROM '{DATA / "daily_counts.parquet"}'
                       WHERE date BETWEEN DATE '{START}' AND DATE '{END}' GROUP BY ALL ORDER BY model, date""").df()
    d["date"] = pd.to_datetime(d.date)
    return d


def frame(d: pd.DataFrame, ids: dict, waves: int, stop: str | None = None) -> dict:
    """The network's inputs for a table with date, series, drives and failures. With `stop`, the trend's clock stops on that day."""
    t0, t1 = pd.Timestamp(START), pd.Timestamp(SPLIT)
    days = (d.date - t0).dt.days.to_numpy(float)
    if stop:
        days = np.minimum(days, (pd.Timestamp(stop) - t0).days)
    return {"t": (days / (t1 - t0).days)[:, None], "slow_waves": rd.slow_waves(days / rd.YEAR, waves), "weekday": d.date.dt.day_of_week.to_numpy()[:, None],
            "fourier": rd.fourier(d.date.dt.day_of_year.to_numpy()), "holiday": rd.holiday(d.date.dt.month.to_numpy(), d.date.dt.day.to_numpy())[:, None],
            "series": d.series.map(ids).to_numpy()[:, None], "log_exposure": np.log(d.drives.to_numpy(float) / rd.YEAR)[:, None]}


def fit(d: pd.DataFrame, ids: dict, waves: int, epochs: int = EPOCHS, free_form: bool = False):
    import keras

    keras.utils.set_random_seed(SEED)
    x, y = frame(d, ids, waves), d.failures.to_numpy(float)
    rate = np.log(y.sum() / (d.drives.sum() / rd.YEAR))
    model, trend = rd.build(len(ids), rate, waves, free_form=free_form)
    batch = 128 if len(y) < 20_000 else 1024               # one series has about 3,000 days: small batches, so it gets enough steps
    steps = epochs * int(np.ceil(len(y) / batch))
    model.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(0.01, steps)), loss="poisson")
    model.fit(x, y, batch_size=batch, epochs=epochs, verbose=0, shuffle=True)
    return model, trend


def parts(model, trend, d: pd.DataFrame, ids: dict, waves: int, rule: str = "continued", fitted_through: str | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Each row's expected failures and trend (annualized, in %), the weekday multipliers and the time-of-year coefficients.

    Past `fitted_through`, the trend follows `rule`: the network's own curve, its value on that day, or its average over the year to that day.
    """
    x = frame(d, ids, waves, stop=fitted_through if rule == "last value" else None)
    week, shift = rd.centred(model.get_layer("weekday_effect").get_weights()[0][:, 0])
    coef = model.get_layer("annual_effect").get_weights()[0][:, 0]
    shut = float(model.get_layer("holiday_effect").get_weights()[0][0, 0])
    out = d[["date", "series", "drives", "failures"]].copy()
    out["trend_afr_pct"] = 100 * np.exp(trend.predict({k: x[k] for k in ("t", "slow_waves", "series")}, batch_size=65536, verbose=0)[:, 0].astype(float) + shift)
    if rule == "last year's average":
        cut = pd.Timestamp(fitted_through)
        recent = out[(out.date > cut - pd.Timedelta(days=365)) & (out.date <= cut)].groupby("series").trend_afr_pct.mean()
        after = (out.date > cut).to_numpy()
        out.loc[after, "trend_afr_pct"] = out.series[after].map(recent).to_numpy()
    out["season"] = np.exp(week[x["weekday"][:, 0]] + x["fourier"] @ coef + shut * x["holiday"][:, 0])
    out["expected"] = d.drives.to_numpy(float) / rd.YEAR * out.trend_afr_pct / 100 * out.season
    out.attrs["holiday_multiplier"] = float(np.exp(shut))
    return out, np.exp(week), coef


def choose(fleet: pd.DataFrame) -> dict:
    """The trend's flexibility, by blocks of weeks left out and filled in; then the forecast rule, on the year to September 2025."""
    ids = {"fleet": 0}
    seen = fleet[fleet.date <= SPLIT].reset_index(drop=True)                      # the last year plays no part in either choice
    block = ((seen.date - pd.Timestamp(START)).dt.days // (7 * BLOCK_WEEKS)).to_numpy()
    rows = []
    for waves in WAVES:
        dev = 0.0
        for fold in range(FOLDS):
            out = block % FOLDS == fold
            model, trend = fit(seen[~out], ids, waves, epochs=min(150, EPOCHS))
            p, _, _ = parts(model, trend, seen[out], ids, waves)
            dev += rd.poisson_deviance(p.failures, p.expected)
        rows.append({"waves": waves, "shortest_wave_years": rd.SLOW_PERIOD / waves, "left_out_deviance": dev})
        print(rows[-1], flush=True)
    flex = pd.DataFrame(rows)
    waves = int(flex.sort_values("left_out_deviance").waves.iloc[0])
    model, trend = fit(seen[seen.date <= EARLIER], ids, waves)
    check = seen[seen.date > EARLIER]
    rules = []
    for rule in RULES:
        p, _, _ = parts(model, trend, seen, ids, waves, rule, EARLIER)
        wk = weekly(p[p.date > EARLIER])
        rules.append({"rule": rule, "forecast": float(wk.expected.sum()), "actual": float(check.failures.sum()), "weekly_wape": rd.wape(wk.failures, wk.expected)})
    rules = pd.DataFrame(rules)
    return {"waves": waves, "rule": str(rules.sort_values("weekly_wape").rule.iloc[0]), "flexibility": flex, "rules": rules}


def weekly(p: pd.DataFrame) -> pd.DataFrame:
    w = p.groupby(["series", pd.Grouper(key="date", freq="W-SUN")]).agg(drives=("drives", "sum"), failures=("failures", "sum"), expected=("expected", "sum"),
                                                                       trend_afr_pct=("trend_afr_pct", "mean"), season=("season", "mean")).reset_index()
    w["afr_pct"] = 100 * w.failures / (w.drives / rd.YEAR)
    w["left_over"] = w.failures / w.expected
    return w


def regression(d: pd.DataFrame, upto: str):
    """A Poisson regression with the same seasons and a piecewise-linear trend (a knot each October): the classical version."""
    import statsmodels.api as sm

    x = frame(d, {"fleet": 0}, 1)
    knots = [(pd.Timestamp(f"{y}-10-01") - pd.Timestamp(START)).days / (pd.Timestamp(SPLIT) - pd.Timestamp(START)).days for y in range(2018, 2025)]
    X = np.column_stack([np.ones(len(d)), rd.hinges(x["t"][:, 0], knots), np.eye(7)[x["weekday"][:, 0]][:, 1:], x["fourier"], x["holiday"]])
    seen = (d.date <= upto).to_numpy()
    res = sm.GLM(d.failures.to_numpy(float)[seen], X[seen], family=sm.families.Poisson(), offset=x["log_exposure"][seen, 0]).fit()
    return np.exp(X @ res.params + x["log_exposure"][:, 0])


def run() -> None:
    from statsmodels.tsa.seasonal import STL

    daily = load()
    totals = daily.groupby("model").failures.sum()
    big = sorted(totals[totals >= MIN_FAILURES].index)
    fleet = daily.groupby("date", as_index=False).agg(drives=("drives", "sum"), failures=("failures", "sum")).assign(series="fleet")
    by_model = daily[daily.model.isin(big)].rename(columns={"model": "series"})
    ids = {m: i for i, m in enumerate(big)}
    print(f"{len(fleet):,} days; {len(big)} drive models with {MIN_FAILURES}+ failures; {int(fleet.failures.sum()):,} failures", flush=True)

    picked = choose(fleet)
    K, rule = picked["waves"], picked["rule"]
    print(f"trend waves: {K}; forecast rule: {rule}", flush=True)

    # 1. the fleet, all days
    model, trend = fit(fleet, {"fleet": 0}, K)
    p, week, coef = parts(model, trend, fleet, {"fleet": 0}, K)
    w = weekly(p)
    stl = STL(np.log(w.afr_pct.clip(lower=0.05)), period=52, robust=True).fit()
    classic = regression(fleet, END)
    curve = rd.annual_curve(coef)
    clusters = pd.read_csv(TABLES / "special_cause_windows.csv")
    clusters = clusters[clusters.window == "cluster"]
    in_cluster = np.zeros(len(w), bool)
    for c in clusters.itertuples():
        in_cluster |= ((w.date >= pd.Timestamp(c.start)) & (w.date <= pd.Timestamp(c.end) + pd.Timedelta(days=6))).to_numpy()
    w["in_cluster"] = in_cluster
    top = w.sort_values("left_over", ascending=False).head(int(in_cluster.sum()))

    # the design set aside: the trend as a free-form network of time, which may bend as fast as it likes
    f_model, f_trend = fit(fleet, {"fleet": 0}, FREE_WAVES, free_form=True)
    fp, _, _ = parts(f_model, f_trend, fleet, {"fleet": 0}, FREE_WAVES)
    fw = weekly(fp)
    free = {"waves": FREE_WAVES, "deviance": rd.poisson_deviance(fp.failures.to_numpy(float), fp.expected.to_numpy(float)), "trend_afr_min_pct": float(fp.trend_afr_pct.min()),
            "trend_afr_max_pct": float(fp.trend_afr_pct.max()), "median_left_over_in_cluster_weeks": float(fw.left_over[in_cluster].median()),
            "top_weeks_that_are_cluster_weeks": int(fw.assign(c=in_cluster).sort_values("left_over", ascending=False).head(int(in_cluster.sum())).c.sum())}

    # 2. every large drive model, one network
    m_model, m_trend = fit(by_model, ids, K)
    mp, m_week, m_coef = parts(m_model, m_trend, by_model, ids, K)
    mw = weekly(mp)
    first, last = mp[mp.date == mp.groupby("series").date.transform("min")], mp[mp.date == mp.date.max()]
    trends = (first.set_index("series").trend_afr_pct.rename("afr_at_first_day").to_frame()
              .join(last.set_index("series").trend_afr_pct.rename("afr_at_last_day"), how="inner")
              .join(mp.groupby("series").agg(first_day=("date", "min"), failures=("failures", "sum"))))
    trends["times_start"] = trends.afr_at_last_day / trends.afr_at_first_day

    # 3. held out: fitted to September 2025, asked for the year after
    seen_f, seen_m = fleet[fleet.date <= SPLIT], by_model[by_model.date <= SPLIT]
    year_before = lambda d: d[(d.date > pd.Timestamp(SPLIT) - pd.Timedelta(days=365)) & (d.date <= SPLIT)]  # noqa: E731
    test_f, test_m = fleet[fleet.date > SPLIT], by_model[by_model.date > SPLIT]
    h_model, h_trend = fit(seen_f, {"fleet": 0}, K)
    reg = regression(fleet, SPLIT)[(fleet.date > SPLIT).to_numpy()]
    last_rate = year_before(seen_f).failures.sum() / year_before(seen_f).drives.sum()
    by_rule = {r: weekly(parts(h_model, h_trend, fleet, {"fleet": 0}, K, r, SPLIT)[0].query("date > @SPLIT")) for r in RULES}
    reg_weekly = test_f.assign(reg=reg).groupby(pd.Grouper(key="date", freq="W-SUN")).reg.sum().to_numpy()
    wk = by_rule[rule]
    fleet_scores = {"actual": float(test_f.failures.sum()), "network": float(wk.expected.sum()), "regression": float(reg.sum()), "last_years_rate": float(last_rate * test_f.drives.sum()),
                    "network_by_rule": {r: float(v.expected.sum()) for r, v in by_rule.items()},
                    "weekly_wape": {"network": rd.wape(wk.failures, wk.expected), "regression": rd.wape(wk.failures, reg_weekly), "last_years_rate": rd.wape(wk.failures, last_rate * wk.drives),
                                    "network_by_rule": {r: rd.wape(v.failures, v.expected) for r, v in by_rule.items()}}}
    hm_model, hm_trend = fit(seen_m, ids, K)
    m_rule = {r: parts(hm_model, hm_trend, by_model, ids, K, r, SPLIT)[0].query("date > @SPLIT").groupby("series").agg(actual=("failures", "sum"), network=("expected", "sum"), drives=("drives", "sum")) for r in RULES}
    g = m_rule[rule]
    yb = year_before(seen_m).groupby("series").agg(f=("failures", "sum"), d=("drives", "sum"))
    g = g.join((yb.f / yb.d).rename("rate"), how="inner")
    g["last_years_rate"] = g.rate * g.drives
    model_scores = {"models": len(g), "actual": float(g.actual.sum()), "wape_network": rd.wape(g.actual, g.network), "wape_last_years_rate": rd.wape(g.actual, g.last_years_rate),
                    "wape_network_by_rule": {r: rd.wape(v.loc[g.index].actual, v.loc[g.index].network) for r, v in m_rule.items()},
                    "models_network_closer": int((np.abs(g.actual - g.network) < np.abs(g.actual - g.last_years_rate)).sum())}

    TABLES.mkdir(parents=True, exist_ok=True)
    w.assign(stl_trend=np.exp(stl.trend), stl_season=np.exp(stl.seasonal)).to_csv(TABLES / "rate_decomposition_fleet.csv", index=False)
    pd.DataFrame({"weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], "multiplier": week, "multiplier_all_models_fit": m_week}).to_csv(TABLES / "rate_decomposition_weekday.csv", index=False)
    pd.DataFrame({"day_of_year": np.arange(1, 366), "multiplier": curve, "multiplier_all_models_fit": rd.annual_curve(m_coef)}).to_csv(TABLES / "rate_decomposition_year.csv", index=False)
    trends.reset_index().to_csv(TABLES / "rate_decomposition_models.csv", index=False)
    mw[["series", "date", "afr_pct", "trend_afr_pct", "left_over"]].to_csv(TABLES / "rate_decomposition_model_weeks.csv", index=False)
    g.reset_index().to_csv(TABLES / "rate_decomposition_held_out.csv", index=False)
    y, mu = p.failures.to_numpy(float), p.expected.to_numpy(float)
    low, high = int(np.argmin(curve)), int(np.argmax(curve))
    day_name = lambda i: (pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(i))).strftime("%B %-d")  # noqa: E731
    picked["flexibility"].to_csv(TABLES / "rate_decomposition_flexibility.csv", index=False)
    picked["rules"].to_csv(TABLES / "rate_decomposition_rules.csv", index=False)
    summary = {
        "chosen": {"trend_waves": K, "shortest_wave_years": rd.SLOW_PERIOD / K, "forecast_rule": rule, "flexibility": picked["flexibility"].to_dict("records"),
                   "rules_on_earlier_year": picked["rules"].to_dict("records"), "blocks_of_weeks": BLOCK_WEEKS, "folds": FOLDS},
        "span": {"from": START, "through": END, "days": len(fleet), "failures": int(y.sum()), "models": len(big), "fitted_through_for_held_out": SPLIT},
        "trend": {"afr_first_pct": float(p.trend_afr_pct.iloc[0]), "afr_last_pct": float(p.trend_afr_pct.iloc[-1]), "afr_min_pct": float(p.trend_afr_pct.min()),
                  "afr_max_pct": float(p.trend_afr_pct.max()), "min_on": str(p.date[p.trend_afr_pct.idxmin()].date()), "max_on": str(p.date[p.trend_afr_pct.idxmax()].date())},
        "weekday": {"lowest": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][int(week.argmin())], "lowest_multiplier": float(week.min()),
                    "highest": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][int(week.argmax())], "highest_multiplier": float(week.max()),
                    "highest_over_lowest": float(week.max() / week.min())},
        "holiday": {"multiplier": p.attrs["holiday_multiplier"], "multiplier_all_models_fit": mp.attrs["holiday_multiplier"]},
        "time_of_year": {"lowest_multiplier": float(curve.min()), "lowest_on": day_name(low), "highest_multiplier": float(curve.max()), "highest_on": day_name(high)},
        "left_over": {"weekly_sd_of_log": float(np.log(w.left_over.clip(lower=0.05)).std()), "cluster_weeks": int(in_cluster.sum()),
                      "median_in_cluster_weeks": float(w.left_over[in_cluster].median()), "median_elsewhere": float(w.left_over[~in_cluster].median()),
                      "top_weeks_that_are_cluster_weeks": int(top.in_cluster.sum()), "largest": {"week_ending": str(top.date.iloc[0].date()), "ratio": float(top.left_over.iloc[0])}},
        "against_classical": {"trend_correlation_with_stl": float(np.corrcoef(np.log(w.trend_afr_pct), stl.trend)[0, 1]),
                              "deviance_network": rd.poisson_deviance(y, mu), "deviance_regression": rd.poisson_deviance(y, classic),
                              "deviance_no_seasons_no_trend": rd.poisson_deviance(y, y.sum() / fleet.drives.sum() * fleet.drives.to_numpy(float))},
        "free_form_trend": free,
        "models": {"rising": int((trends.times_start > 1.25).sum()), "falling": int((trends.times_start < 0.8).sum()), "steady": int(((trends.times_start >= 0.8) & (trends.times_start <= 1.25)).sum()),
                   "weekday_highest_over_lowest": float(m_week.max() / m_week.min())},
        "held_out": {"fleet": fleet_scores, "by_model": model_scores},
    }
    OUT.write_text(json.dumps(summary, indent=1) + "\n")
    figures()
    print(json.dumps(summary, indent=1))


def figures() -> None:
    from bbrel import plots
    plt = plots.plt
    plots.setup()
    s = json.loads(OUT.read_text())
    w = pd.read_csv(TABLES / "rate_decomposition_fleet.csv", parse_dates=["date"])
    wd, yr = pd.read_csv(TABLES / "rate_decomposition_weekday.csv"), pd.read_csv(TABLES / "rate_decomposition_year.csv")
    fig = plt.figure(figsize=(12.5, 8.2))
    grid = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1], hspace=0.55, wspace=0.3)
    top, mid, low = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :]), fig.add_subplot(grid[3, :])
    top.plot(w.date, w.afr_pct, color=plots.NEUTRAL, linewidth=1)
    top.plot(w.date, 100 * w.expected / (w.drives / 365.25), color=plots.SERIES[0], linewidth=1.4)
    top.set_title("Weekly failure rate of the fleet (grey), and the model's fit (blue)")
    top.set_ylabel("AFR, %")
    mid.plot(w.date, w.trend_afr_pct, color=plots.SERIES[0])
    mid.plot(w.date, w.stl_trend, color=plots.SERIES[1], linewidth=1.2, linestyle="--")
    mid.set_title("Trend: the rate at an average time of week and year (dashed: the classical method's trend)")
    mid.set_ylabel("AFR, %")
    a, b = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1:])
    a.bar(range(7), wd.multiplier, color=plots.SERIES[0], width=0.7)
    a.axhline(1, color=plots.NEUTRAL, linewidth=1)
    a.set_xticks(range(7), [d[:2] for d in wd.weekday])
    a.set_title("Season: day of the week")
    a.set_ylabel("× the trend")
    a.grid(axis="x", visible=False)
    b.plot(pd.Timestamp("2025-01-01") + pd.to_timedelta(yr.day_of_year - 1, unit="D"), yr.multiplier, color=plots.SERIES[0])
    b.axhline(1, color=plots.NEUTRAL, linewidth=1)
    b.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
    b.set_title(f"Season: time of year (plus the year-end shutdown, at {s['holiday']['multiplier']:.2f}× for 17 days)")
    low.axhline(1, color=plots.NEUTRAL, linewidth=1)
    low.vlines(w.date, 1, w.left_over, color=np.where(w.in_cluster, plots.SERIES[1], plots.NEUTRAL), linewidth=1.3)
    low.set_title("What is left: failures ÷ expected, by week (orange: weeks the study had already marked as clusters)")
    low.set_ylabel("ratio")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "93_rate_decomposition.png")
    plt.close(fig)

    m, mw = pd.read_csv(TABLES / "rate_decomposition_models.csv"), pd.read_csv(TABLES / "rate_decomposition_model_weeks.csv", parse_dates=["date"])
    pick = m.sort_values("failures", ascending=False).head(12).series.tolist()
    fig, axes = plt.subplots(3, 4, figsize=(13, 7.2), sharex=True)
    for ax, name in zip(axes.ravel(), pick):
        g = mw[mw.series == name]
        seen = g.afr_pct.rolling(13, min_periods=4, center=True).mean()
        ax.plot(g.date, seen, color=plots.NEUTRAL, linewidth=1)
        ax.plot(g.date, g.trend_afr_pct, color=plots.SERIES[0], linewidth=1.8)
        ax.set_title(name, fontsize=9.5)
        ax.set_ylim(0, max(4.0, float(g.trend_afr_pct.max()) * 1.1, float(seen[g.date >= g.date.min() + pd.Timedelta(730, "D")].max()) * 1.1))   # early weeks: few drives
        ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(3))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    fig.suptitle("A trend for each drive model, the seasons shared (blue: trend; grey: 13-week average rate), AFR %, each on its own scale", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "94_rate_trends_by_model.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="store_true")
    figures() if ap.parse_args().figure else run()

"""Rolling-origin backtests (full-history run): failure forecast and the year-ahead shrinkage check."""
import numpy as np
import pandas as pd

from bbrel import forecast, shrinkage


def _fleet(n=3000, rate_y=0.02, seed=0):
    """Exponential drives installed on 2018-01-01, followed to 2020-12-31, plus a batch added on 2019-06-01
    that the forecasts frozen before then must not be scored on."""
    rng = np.random.default_rng(seed)
    d0, end = forecast.day("2018-01-01"), forecast.day("2020-12-31")
    rows = []
    for k, first in enumerate([d0] * n + [forecast.day("2019-06-01")] * n):
        life = int(rng.exponential(365.25 / rate_y))
        last = min(first + life, end)
        rows.append({"serial_number": f"s{k}", "model": "A", "manufacturer": "X", "capacity_tb": 8,
                     "datacenter": None, "first_day": first, "last_day": last, "event": first + life <= end,
                     "age_ok": True, "entry_age_d": 0, "exit_age_d": last - first + 1})
    return pd.DataFrame(rows)


def _daily_counts(drives, path):
    days = np.arange(drives.first_day.min(), drives.last_day.max() + 1)
    alive = [((drives.first_day <= t) & (drives.last_day >= t)).sum() for t in days]
    fails = pd.Series(0, index=days).add(drives[drives.event].groupby("last_day").size(), fill_value=0)
    pd.DataFrame({"date": [np.datetime64(int(t), "D").astype(object) for t in days], "manufacturer": "X",
                  "model": "A", "drives": alive, "failures": fails.reindex(days).fillna(0).astype(int)}
                 ).to_parquet(path)


def test_horizon_end():
    assert forecast.horizon_end("2018-04-01", 6) == "2018-09-30"
    assert forecast.horizon_end("2018-10-01", 6) == "2019-03-31"
    assert forecast.horizon_end("2018-10-01", 12) == "2019-09-30"


def test_rolling_backtest_scores_the_frozen_fleet_and_skips_late_horizons(tmp_path):
    d = _fleet()
    _daily_counts(d, tmp_path / "daily.parquet")
    bt, tabs = forecast.rolling_backtest(d, tmp_path / "daily.parquet", ["2019-01-01", "2020-07-01"],
                                         horizons=(6, 12), n_draws=400)
    # 2020-07-01 + 12 months runs past the data: only its 6-month horizon is scored
    assert list(zip(bt.origin, bt.horizon_months)) == [("2019-01-01", 6), ("2019-01-01", 12), ("2020-07-01", 6)]
    r = bt.iloc[1]
    t0, t1 = forecast.day("2018-12-31"), forecast.day("2019-12-31")
    frozen = d[(d.first_day <= t0) & (d.last_day > t0) & d.event & (d.last_day <= t1)]
    assert r.actual == len(frozen)  # the batch added 2019-06-01 is not counted against this forecast
    assert 0.8 < r.actual_over_expected < 1.25
    assert tabs[("2019-01-01", 12)].actual.sum() == r.actual
    s = forecast.summarize_backtest(bt)
    assert s[6]["origins"] == 2 and s[12]["origins"] == 1


def test_year_ahead_check_one_row_per_year():
    rng = np.random.default_rng(2)
    months = [f"{y}-{m:02d}" for y in (2017, 2018, 2019) for m in range(1, 13)]
    rows = []
    for k in range(12):
        theta = 1.5 if k == 0 else 1.0
        for mo in months:
            for band, rate in ((0, 0.01), (5, 0.02)):
                dy = 500.0
                rows.append({"model": f"m{k}", "month": mo, "band": band, "drive_years": dy,
                             "failures": rng.poisson(theta * rate * dy)})
    cells = pd.DataFrame(rows)
    years, models = shrinkage.year_ahead_check(cells, [2017, 2018])
    assert list(years.study_year) == [2017, 2018]
    assert (years.n_models == 12).all() and set(models.study_year) == {2017, 2018}
    assert np.isfinite(years[["mae_raw_all", "mae_shrunk_all", "mae_fleet_average_all"]].to_numpy()).all()
    # the one model at 1.5x is estimated above 1 before each year, raw and shrunk
    m0 = models[models.model == "m0"]
    assert (m0.theta_raw > 1.2).all() and (m0.theta_eb > 1.1).all()

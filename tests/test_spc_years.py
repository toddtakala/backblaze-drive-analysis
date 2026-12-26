"""Control charts and special-cause windows by study year (full-history run)."""
import datetime as dt

import numpy as np
import pandas as pd

from bbrel import spc


def _daily(start: str, end: str, drives: int, rate, seed: int = 0) -> pd.DataFrame:
    """Fleet daily counts with failures ~ Poisson(drives * rate(date)); rate per drive-day."""
    rng = np.random.default_rng(seed)
    dates = [d.date() for d in pd.date_range(start, end)]
    lam = np.array([drives * rate(d) for d in dates])
    return pd.DataFrame({"date": dates, "manufacturer": "X", "model": "M", "drives": drives,
                         "failures": rng.poisson(lam)})


def test_phase2_limits_come_from_the_previous_year():
    # 2017-18 at 1 per 10k drive-days, 2018-19 at 4: Phase II centre in 2018-19 is 2017-18's centre
    d = _daily("2017-10-01", "2019-09-30", 100_000, lambda x: 1e-4 if x < dt.date(2018, 10, 1) else 4e-4)
    u = spc.yearly_charts(d, [2017, 2018])
    y17, y18 = u[u.study_year == 2017], u[u.study_year == 2018]
    assert y17.center_p2.isna().all() and not y17.high_p2.any()  # no year before 2017-18 in the data
    assert np.isclose(y18.center_p2.iloc[0], y17.center.iloc[0])
    assert np.isclose(y18.sigma_z_p2.iloc[0], y17.sigma_z.iloc[0])
    # the step up is invisible within 2018-19 but flags most days against the previous year
    assert y18.rule1_laney.mean() < 0.05 and y18.high_p2.mean() > 0.9


def test_within_year_chart_equals_the_one_year_chart():
    d = _daily("2016-10-01", "2018-09-30", 50_000, lambda x: 1e-4, seed=3)
    u = spc.yearly_charts(d, [2017])
    one = spc.u_chart(d[[x >= dt.date(2017, 10, 1) for x in d.date]])
    assert np.allclose(u.center, one.center) and np.allclose(u.ucl_laney, one.ucl_laney)
    assert u.center_p2.notna().all()  # 2016-17 is in the data, so it serves as the reference


def test_detect_clusters_bridges_one_quiet_week_and_splits_by_year():
    mondays = pd.date_range("2018-07-02", periods=20, freq="7D").date
    wk = pd.DataFrame({"date": mondays, "u": 1.0, "ucl_laney": 2.0})
    wk["study_year"] = [2017 if m < dt.date(2018, 10, 1) else 2018 for m in mondays]
    hi = [0, 1, 3, 6, 12, 13]  # weeks 0,1,(2 quiet),3 = one run; 6 alone; 12 (Sep 24) and 13 (Oct 1) split by year
    wk.loc[hi, "u"] = 3.0
    c = spc.detect_clusters(wk)
    assert list(c.start) == [str(mondays[0]), str(mondays[6]), str(mondays[12]), str(mondays[13])]
    assert list(c.weeks) == [4, 1, 1, 1] and list(c.signal_weeks) == [3, 1, 1, 1]
    assert c.end.iloc[0] == str(mondays[3] + dt.timedelta(days=6))


def test_recurring_window_recovers_a_holiday_dip():
    def rate(x):
        hol = (x.month == 12 and x.day >= 19) or (x.month == 1 and x.day <= 4)
        return 1e-4 * (0.5 if hol else 1.0)
    d = _daily("2017-10-01", "2020-09-30", 200_000, rate, seed=1)
    per, pooled = spc.recurring_window(d, [2017, 2018, 2019])
    assert list(per.start) == ["2017-12-19", "2018-12-19", "2019-12-19"]
    assert (per.days == 17).all()
    assert pooled["rr_lo"] < 0.5 < pooled["rr_hi"] and pooled["rr_hi"] < 0.7
    assert pooled["heterogeneity_p"] > 0.01  # the same dip every year

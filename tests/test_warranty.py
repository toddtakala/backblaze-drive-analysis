"""Tests for the warranty analysis: renewal function, observed claims, coverage split, the warranty
credit in age replacement, and the workload landmark design."""
import datetime as dt_

import duckdb
import numpy as np
import pandas as pd

from bbrel import maintenance, specs, warranty
from bbrel.weibull import WeibullFit

Y = 365.25


def test_renewal_function_exponential_is_lambda_w():
    lam, w = 0.03, 5.0
    m = warranty.renewal_function(lambda t: -np.expm1(-lam * t), w, n=800)
    assert abs(m - lam * w) / (lam * w) < 0.01


def test_renewal_function_exceeds_cdf_for_wearout():
    # M(W) >= F(W) always; for a steep Weibull inside its life they are nearly equal
    cdf = lambda t: -np.expm1(-(t / 8.0) ** 3)  # noqa: E731
    m, f = warranty.renewal_function(cdf, 5.0), float(cdf(np.array([5.0]))[0])
    assert m >= f and (m - f) / f < 0.02


def _drives(rng, n, lam, entry_max, window):
    entry = rng.uniform(0, entry_max, n)
    life = entry + rng.exponential(1 / lam, n)  # memoryless: residual life after entry
    exit_ = np.minimum(life, entry + window)
    return pd.DataFrame({"serial_number": [f"s{i}" for i in range(n)], "model": "ST16000NM001G",
                         "manufacturer": "Seagate", "age_ok": True, "entry_age_d": entry * Y,
                         "exit_age_d": exit_ * Y, "event": life <= entry + window})


def test_claims_observed_recovers_constant_hazard():
    rng = np.random.default_rng(1)
    d = _drives(rng, 200_000, lam=0.02, entry_max=6.0, window=1.0)
    r = warranty.claims_observed(d, 5.0)
    assert r["complete"] and abs(r["h_w"] - 0.10) < 0.006
    assert r["h_w_lo"] < 0.10 < r["h_w_hi"]


def test_claims_observed_flags_missing_years():
    rng = np.random.default_rng(2)
    d = _drives(rng, 50_000, lam=0.02, entry_max=1.5, window=1.0)   # ages 0-2.5 only
    r = warranty.claims_observed(d, 5.0)
    assert not r["complete"] and r["years_observed"] < 5


def test_coverage_splits_exposure_at_expiry():
    d = pd.DataFrame({"serial_number": ["a", "b", "c"], "model": "ST16000NM001G", "manufacturer": "Seagate",
                      "age_ok": True,
                      "entry_age_d": np.array([4.5, 1.0, 6.0]) * Y, "exit_age_d": np.array([5.5, 2.0, 6.5]) * Y,
                      "event": [True, True, False]})
    c = warranty.coverage(d, 0.0).iloc[0]
    assert abs(c.dy_in - 1.5) < 1e-9 and abs(c.dy_out - 1.0) < 1e-9
    assert c.f_in == 1 and c.f_out == 1
    c2 = warranty.coverage(d, 0.5).iloc[0]          # warranty clock 6 months earlier: expiry at age 4.5
    assert abs(c2.dy_in - 1.0) < 1e-9 and c2.f_out == 1


def test_credit_zero_matches_age_replacement():
    fit = WeibullFit(beta=3.0, eta=8.0, beta_lo=2.5, beta_hi=3.5, eta_lo=7.0, eta_hi=9.0, loglik=0.0, n=1000,
                     failures=100, cov_log=np.eye(2) * 1e-3, lr_p_exponential=1e-9)
    ref = maintenance.optimal_age_replacement(fit, 10)
    o = warranty.optimal_with_credit(3.0, 8.0, 10, credit=0.0, wc=5.0)
    assert abs(o["no_credit"]["t_star_y"] - ref["t_star_y"]) < 0.02
    assert abs(o["credit"]["t_star_y"] - ref["t_star_y"]) < 0.02


def test_credit_lowers_cost_and_never_retires_just_before_expiry():
    o = warranty.optimal_with_credit(1.9, 6.0, 3, credit=0.8, wc=5.0)
    assert o["credit"]["cost_rate"] < o["no_credit"]["cost_rate"]
    assert not (4.0 < o["credit"]["t_star_y"] < 4.99)


def test_warranty_terms():
    assert specs.warranty_terms("ST16000NM001G") == (5.0, 550.0)
    assert specs.warranty_terms("ST8000DM002") == (2.0, 55.0)


def test_landmark_measures_workload_before_followup(tmp_path):
    # drive A: 200 TB/yr, fails after the landmark; drive B: counters only after the landmark (no baseline)
    # plain datetime.date values: pandas datetime64 handling segfaults on this platform
    days = [dt_.date(2025, 10, 1) + dt_.timedelta(days=i) for i in range(200)]
    rows = []
    per_day = 200e12 / Y / 512  # LBAs per day for 200 TB/yr
    for i, dt in enumerate(days):
        rows.append(("A", dt, i * per_day, 0.0))
        rows.append(("B", dt, None if i < 120 else i * per_day, None if i < 120 else 0.0))
    dd = pd.DataFrame(rows, columns=["serial_number", "date", "lbas_written", "lbas_read"])
    dr = pd.DataFrame({"serial_number": ["A", "B"], "model": "ST16000NM001G", "manufacturer": "Seagate",
                       "age_ok": True, "event": [True, False], "entry_age_d": [400.0, 400.0],
                       "exit_age_d": [599.0, 599.0],
                       "first_date": [days[0]] * 2, "last_date": [days[-1]] * 2})
    con = duckdb.connect()
    con.register("dd_df", dd)
    con.register("dr_df", dr)
    con.execute(f"COPY dd_df TO '{tmp_path}/dd.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * REPLACE (first_date::DATE AS first_date, last_date::DATE AS last_date) FROM dr_df) "
                f"TO '{tmp_path}/dr.parquet' (FORMAT parquet)")
    lm = warranty.workload_landmark(con, f"{tmp_path}/dd.parquet", f"{tmp_path}/dr.parquet").set_index("serial_number")
    assert abs(lm.loc["A", "tb_yr"] - 200) < 1
    assert pd.isna(lm.loc["B", "tb_yr"])
    assert abs(lm.loc["A", "age_land_d"] - 490) < 1e-9


def test_stacked_landmarks_split_follow_up_by_origin(tmp_path):
    # one drive from 2023-10-01 to 2025-09-30, failing on its last day; origins one year apart
    d0 = dt_.date(2023, 10, 1)
    days = [d0 + dt_.timedelta(days=i) for i in range(731)]
    per_day = 100e12 / Y / 512
    dd = pd.DataFrame({"serial_number": "A", "date": days, "lbas_written": [i * per_day for i in range(731)],
                       "lbas_read": 0.0})
    dr = pd.DataFrame({"serial_number": ["A"], "model": "ST16000NM001G", "manufacturer": "Seagate", "age_ok": True,
                       "event": [True], "entry_age_d": [100.0], "exit_age_d": [831.0],
                       "first_date": [days[0]], "last_date": [days[-1]]})
    con = duckdb.connect()
    con.register("dd_df", dd)
    con.register("dr_df", dr)
    con.execute(f"COPY dd_df TO '{tmp_path}/dd.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT * REPLACE (first_date::DATE AS first_date, last_date::DATE AS last_date) FROM dr_df) "
                f"TO '{tmp_path}/dr.parquet' (FORMAT parquet)")
    lm = warranty.workload_landmark(con, f"{tmp_path}/dd.parquet", f"{tmp_path}/dr.parquet",
                                    origins=[dt_.date(2023, 10, 1), dt_.date(2024, 10, 1), dt_.date(2025, 10, 1)])
    lm = lm.sort_values("origin").reset_index(drop=True)
    assert len(lm) == 2                                   # gone before the 2025 landmark
    assert lm.event.tolist() == [False, True]             # the failure falls in the second follow-up only
    assert abs(lm.dy_after[0] - 365 / Y) < 1e-9           # first follow-up is the full year
    assert abs(lm.dy_after[1] - 274 / Y) < 1e-9           # landmark 2024-12-30 to last day 2025-09-30
    assert abs(lm.age_land_d[1] - (100 + 366 + 90)) < 1e-9
    assert abs(lm.exit_age_d[0] - (100 + 90 + 365 + 1)) < 1e-9   # exit ages count the last day, as in prep
    assert (abs(lm.tb_yr - 100) < 1).all()

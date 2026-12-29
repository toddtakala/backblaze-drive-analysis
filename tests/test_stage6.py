"""Stage 6 additions: model-level brand comparison, calibrated forecast intervals, prospective CUSUM,
informative retirement, prediction relabelling and the vectorized batch-timing test."""
import numpy as np
import pandas as pd
import pytest

from bbrel import apc, cohorts, forecast, predict, retire, spc


def test_paule_mandel_recovers_zero_and_positive_tau2():
    rng = np.random.default_rng(1)
    X = np.ones((40, 1))
    v = np.full(40, 0.04)
    y0 = rng.normal(0, 0.2, 40)              # sampling noise only
    assert apc._paule_mandel(y0, v, X) < 0.02
    y1 = rng.normal(0, np.sqrt(0.04 + 0.5), 40)
    assert 0.2 < apc._paule_mandel(y1, v, X) < 1.0


def test_brand_meta_ratio_and_vintage():
    rng = np.random.default_rng(2)
    rows = []
    for i in range(60):
        mf = ["Toshiba", "Seagate", "WDC"][i % 3]
        vint = 2015 + i % 10
        lr = np.log(0.01) + {"Toshiba": 0, "Seagate": np.log(2), "WDC": np.log(0.5)}[mf] + 0.1 * (vint - 2020)
        rows.append({"model": f"m{i}", "manufacturer": mf, "log_rate": lr + rng.normal(0, 0.05), "se": 0.05})
    eff = pd.DataFrame(rows)
    vintage = pd.Series({r["model"]: 2015 + i % 10 for i, r in enumerate(rows)})
    t, info = apc.brand_meta(eff, vintage=vintage)
    t = t.set_index("term")
    assert t.loc["Seagate", "ratio"] == pytest.approx(2, rel=0.1)
    assert t.loc["WDC", "ratio"] == pytest.approx(0.5, rel=0.1)
    assert t.loc["vintage_per_year", "ratio"] == pytest.approx(np.exp(0.1), rel=0.03)
    assert info["tau2"] < 0.01


def test_calibrated_intervals_use_only_scored_earlier_forecasts():
    origins = pd.date_range("2018-04-01", periods=12, freq="6MS")
    bt = pd.DataFrame({"origin": origins.strftime("%Y-%m-%d"), "freeze": (origins - pd.Timedelta(1, "D")).strftime("%Y-%m-%d"),
                       "horizon_months": 12, "end": (origins + pd.DateOffset(months=12) - pd.Timedelta(1, "D")).strftime("%Y-%m-%d"),
                       "expected": 100.0, "pi_disp_lo": 90, "pi_disp_hi": 110,
                       "actual": [100, 150, 70, 120, 90, 130, 80, 110, 100, 140, 60, 100]})
    bt["inside_pi_disp"] = bt.actual.between(bt.pi_disp_lo, bt.pi_disp_hi)
    cal = forecast.calibrated_intervals(bt, min_prior=3)
    # a 12-month forecast frozen at origin k has been scored only for origins <= k - 2
    assert (cal.n_prior == np.maximum(np.arange(12) - 1, 0)).all()
    assert cal.pi_cal_lo.iloc[:4].isna().all() and cal.pi_cal_lo.iloc[4:].notna().all()
    # changing a later actual must not change an earlier interval
    bt2 = bt.copy()
    bt2.loc[11, "actual"] = 10_000
    cal2 = forecast.calibrated_intervals(bt2, min_prior=3)
    assert np.allclose(cal.pi_cal_hi.iloc[4:12], cal2.pi_cal_hi.iloc[4:12], equal_nan=True)
    assert (cal.pi_cal_hi.iloc[4:] - cal.pi_cal_lo.iloc[4:] > 20).all()   # wider than the model's own


def _weeks(n=200, rate=1e-4, drives=1_000_000, bump=None, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2018-01-01", periods=n, freq="7D")
    lam = np.full(n, rate * drives * 7)
    if bump:
        lam[bump[0]:bump[1]] *= bump[2]
    return pd.DataFrame({"date": days.date, "drives": drives * 7, "failures": rng.poisson(lam)})


def test_cusum_catches_a_step_and_is_quiet_without_one():
    quiet = spc.prospective_cusum(_weeks(seed=3), rr=2.0, h=4)
    assert quiet.alarm.sum() <= 1
    w = _weeks(bump=(120, 124, 2.5), seed=4)
    cus = spc.prospective_cusum(w, rr=2.0, h=4)
    assert cus.alarm.iloc[120:124].any()
    cl = pd.DataFrame({"study_year": [2020], "start": [str(w.date.iloc[120])],
                       "end": [str(pd.Timestamp(w.date.iloc[123]) + pd.Timedelta(6, "D"))[:10]], "weeks": [4]})
    per, s = spc.score_prospective(cus, cl)
    assert s["caught"] == 1 and per.delay_days.iloc[0] <= 28


def test_retirement_glm_and_hidden_failures():
    rows = []
    for model in ("A", "B"):
        for y in (2020, 2021):
            for age in (1, 2):
                rows.append({"model": model, "study_year": y, "age_y": age, "alarmed": False,
                             "drive_days": 1_000_000, "retirements": 20, "failures": 30})
                rows.append({"model": model, "study_year": y, "age_y": age, "alarmed": True,
                             "drive_days": 10_000, "retirements": 2, "failures": 10})
    c = pd.DataFrame(rows)
    g = retire.retirement_glm(c)
    assert g["retirements"]["rate_ratio"] == pytest.approx(10, rel=1e-6)
    hy, hs = retire.hidden_failures(c, follow_d=365)
    # expected alarmed retirements per cell 0.2, excess 1.8; alarmed hazard 10 / 10,000 per day
    assert hs["excess_retirements"] == pytest.approx(8 * 1.8)
    assert hs["hidden_failures"] == pytest.approx(8 * 1.8 * (1 - np.exp(-0.001 * 365)))


def test_relabel_extends_horizon_with_weights_kept():
    f = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-20", "2024-01-28", "2024-01-01"]),
                      "fail_date": pd.to_datetime(["2024-01-30", "2024-01-30", "2024-01-30", None]),
                      "label": [False, False, True, False], "weight": [100.0, 100.0, 1.0, 100.0]})
    r = predict.relabel(f, 30)
    assert r.label.tolist() == [True, True, True, False]
    assert r.weight.tolist() == f.weight.tolist()


def test_timing_permutes_within_strata_only():
    # two strata far apart in time: a within-stratum shuffle can never make cross-stratum pairs
    n = 40
    d = pd.DataFrame({"model": ["A"] * 20 + ["B"] * 20, "datacenter": "x", "exit_age_d": 400.0, "event": True,
                      "last_date": list(pd.date_range("2020-01-01", periods=20, freq="3D")) +
                      list(pd.date_range("2024-01-01", periods=20, freq="3D"))})
    coh = pd.Series(["c1"] * n, index=d.index)
    r = cohorts.timing(d, coh, n_perm=200)
    # every day is shuffled within its own stratum, so the pair count cannot change
    assert r["pairs_null_p05"] == r["pairs_null_p95"] == r["pairs_observed"]

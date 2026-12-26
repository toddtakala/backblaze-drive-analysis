import numpy as np
import pandas as pd
import pytest

from bbrel import survival as sv


def _rows(n=4000, beta=0.8, seed=0):
    """Exponential lifetimes with hazard 0.001 * exp(beta * x), x a 0/1 covariate switched on at age 100 for half
    the drives, entry ages 0-200 (left truncation), censored at age 1500."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        entry = rng.uniform(0, 200)
        switch = i % 2 == 0
        t, age, x = None, entry, 0.0
        # piecewise exponential: before 100 rate h, after 100 rate h*exp(beta) for switched drives
        while t is None:
            nxt = 100.0 if (switch and age < 100) else 1500.0
            rate = 0.001 * np.exp(beta * x)
            draw = age + rng.exponential(1 / rate)
            if draw <= nxt:
                t = draw
                out.append((i, "M", age, t, 1, x))
            elif nxt >= 1500:
                out.append((i, "M", age, 1500.0, 0, x))
                t = 1500.0
            else:
                out.append((i, "M", age, nxt, 0, x))
                age, x = nxt, 1.0
    df = pd.DataFrame(out, columns=["serial_number", "model", "start", "stop", "event", "x"])
    for c in sv.COVARIATES:
        df[c] = 0.0
    df["grew_28d"] = df.x
    return df


def test_breslow_recovers_a_constant_hazard():
    rows = _rows()
    beta = np.zeros(len(sv.COVARIATES))
    beta[-1] = 0.8
    base = sv.breslow(rows, beta)
    H = base(np.array(["M", "M"]), np.array([400.0, 1000.0]))
    assert H == pytest.approx([0.4, 1.0], rel=0.12)          # H0(t) = 0.001 t
    assert np.isnan(base(np.array(["unseen"]), np.array([10.0])))[0]


def test_outcome_offsets():
    lm = pd.DataFrame({"landmark": pd.to_datetime(["2026-01-01"] * 4),
                       "fail_date": pd.to_datetime(["2026-01-01", "2026-01-07", "2026-01-08", None]),
                       "exit_date": pd.to_datetime(["2026-01-01", "2026-01-07", "2026-01-08", "2026-01-03"])})
    in_set, failed = sv.outcome(lm, H=30, skip=7)
    assert in_set.tolist() == [False, False, True, False]
    assert failed.tolist() == [False, False, True, False]
    in_set, failed = sv.outcome(lm, H=7, skip=0)
    assert in_set.all() and failed.tolist() == [True, True, False, False]


def test_covariates_growth_flag():
    df = pd.DataFrame({c: [0.0, 5.0, np.nan] for c in sv.COUNTS})
    for c in sv.MEDIA:
        df[f"lag_{c}"] = [0.0, 5.0, np.nan]
    df.loc[1, "pending_sectors"] = 8.0
    x = sv.covariates(df)
    assert x.grew_28d.tolist() == [0.0, 1.0, 0.0]
    assert x.log_reallocated_sectors.iloc[1] == pytest.approx(np.log1p(5))


def test_weibull_baseline_with_offsets():
    rows = _rows(n=3000).reset_index(drop=True)
    beta = np.zeros(len(sv.COVARIATES))
    beta[-1] = 0.8
    (b, eta), = sv.fit_weibull_baseline(rows, beta).values()      # true: exponential, b = 1, eta = 1000
    assert b == pytest.approx(1.0, abs=0.08) and eta == pytest.approx(1000, rel=0.12)
    assert sv.weibull_cumhaz({"M": (1.0, 1000.0)}, np.array(["M"]), np.array([500.0]))[0] == pytest.approx(0.5)


def test_fixed_shape_scale_matches_the_free_fit():
    rows = _rows(n=3000).reset_index(drop=True)
    beta = np.zeros(len(sv.COVARIATES))
    beta[-1] = 0.8
    (b, eta), = sv.fit_weibull_baseline(rows, beta).values()
    (b2, eta2), = sv.fit_weibull_baseline(rows, beta, shapes={"M": b}).values()
    assert b2 == b and eta2 == pytest.approx(eta, rel=1e-4)        # the closed form is the MLE given the shape


def test_params_from_alarms_follow_up():
    from bbrel import policy_sim as ps
    # drives observed days 0..999: a failure alarmed 30 days ahead (caught), a failure alarmed 400 days ahead (not
    # caught within 365), a healthy drive alarmed at day 100 (false), one alarming on entry (prevalent), one quiet
    ev = np.array([True, True, False, False, False])
    fd = np.zeros(5, int)
    ld = np.array([500, 900, 999, 999, 999])
    fa = np.array([470.0, 500.0, 100.0, 0.0, np.nan])
    p = ps.params_from_alarms(ev, fd, ld, ld - fd + 1, fa, follow_up_d=365)
    assert p.catch == pytest.approx(0.5) and p.lead_days.tolist() == [30.0]
    assert p.prevalent_alarms == 1
    # false alarms: the healthy drive and the failure alarmed too early to be linked to it, over drive-years at
    # risk up to day 999 - 365 = 634, the prevalent drive excluded
    dy = (np.minimum(ld[[0, 1, 2, 4]], 634) + 1).sum() / 365.25
    assert p.false_alarm_rate == pytest.approx(2 / dy)


def test_min_shape_drops_a_degenerate_fit():
    # two failures soon after entry and a long quiet follow-up for everyone else, as ST16000NM002J in 2020-23
    n = 300
    rows = pd.DataFrame({"serial_number": [f"s{i}" for i in range(n)], "model": "M",
                         "start": 38.0, "stop": np.r_[77.0, 99.0, np.full(n - 2, 474.0)],
                         "event": np.r_[1, 1, np.zeros(n - 2, int)]})
    for c in sv.COVARIATES:
        rows[c] = 0.0
    zero = np.zeros(len(sv.COVARIATES))
    (b, _), = sv.fit_weibull_baseline(rows, zero).values()
    assert b < 0.2
    assert sv.fit_weibull_baseline(rows, zero, min_shape=0.2) == {}
    assert sv.fit_weibull_baseline(_rows(n=3000).reset_index(drop=True), zero, min_shape=0.2)   # a sound fit stays

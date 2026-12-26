"""The technicians'-rule study: classes, calendar windows, and the per-year tables on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from bbrel import leakage
from bbrel import service_model as sm


def test_holiday_window_wraps_the_year():
    d = ["2025-12-18", "2025-12-19", "2025-12-31", "2026-01-01", "2026-01-04", "2026-01-05", "2026-07-04"]
    assert leakage.is_holiday(d).tolist() == [False, True, True, True, True, False, False]
    assert leakage.is_winter(["2025-11-19", "2025-11-20", "2026-02-03", "2026-02-04"]).tolist() == [False, True, True, False]


def test_warning_class():
    df = pd.DataFrame({c: [0.0, 3.0, 3.0, np.nan] for c in leakage.CRIT}
                      | {f"d7_{c}": [0.0, 0.0, 1.0, np.nan] for c in leakage.CRIT})
    assert leakage.warning_class(df).tolist() == ["silent", "older", "fresh", "silent"]


def test_lead_days():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-01-01", "2026-01-01"]),
                       "fail_date": [pd.Timestamp("2026-01-04"), pd.NaT]})
    lead = leakage.lead_days(df)
    assert lead[0] == 3 and np.isnan(lead[1])


def synthetic(n, start, seed):
    """Drive-days where pending sectors raise the risk of failure within 7 days."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: np.zeros(n) for c in sm.BASE})
    df["power_on_hours"] = rng.uniform(0, 50000, n)
    df["temperature_c"] = rng.normal(32, 3, n)
    df["capacity_tb"] = 16.0
    sick = rng.random(n) < 0.03
    df.loc[sick, "pending_sectors"] = rng.integers(1, 50, sick.sum())
    df.loc[sick & (rng.random(n) < 0.5), "d7_pending_sectors"] = 1.0
    df["label"] = rng.random(n) < np.where(sick, 0.2, 0.002)
    df["date"] = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, 365, n), "D")
    df["fail_date"] = pd.NaT
    df.loc[df.label, "fail_date"] = df.date[df.label] + pd.to_timedelta(rng.integers(0, 7, df.label.sum()), "D")
    later = ~df.label & sick & (rng.random(n) < 0.3)
    df.loc[later, "fail_date"] = df.date[later] + pd.to_timedelta(rng.integers(8, 80, later.sum()), "D")
    df["weight"] = np.where(df.label, 1.0, 100.0)
    df["manufacturer"] = "Seagate"
    df["serial_number"] = [f"S{i}" for i in range(n)]
    df["model"] = "ST16000NM001G"
    return df.sort_values(["date", "serial_number"]).reset_index(drop=True)


def test_year_tables_on_synthetic_data():
    te = synthetic(8000, "2025-10-01", 2)
    r = leakage.year_tables(synthetic(20000, "2024-10-01", 1), te, "2026-07-01")
    s = r["summary"]
    assert 0 < s["failure_day_share_of_positives"] < 0.3
    assert s["pr_auc"] > 5 * te.label.sum() / te.weight.sum()        # well above the base rate
    cls = {c["class"]: c for c in r["by_class"]}
    assert cls["older"]["recall"] > cls["silent"]["recall"] or cls["fresh"]["recall"] > cls["silent"]["recall"]
    assert sum(c["share_of_positives"] for c in r["by_class"]) == pytest.approx(1)
    assert [h["period"] for h in r["holiday"]] == ["normal", "holiday"]
    assert [x["lead_d"] for x in r["by_lead"]] == list(range(7))
    later = {(x["days"], x["flagged"]): x["failure_share"] for x in r["later"]}
    assert later[("7-30", True)] > later[("7-30", False)]


def test_onset_comparison_shapes_and_bounds():
    rng = np.random.default_rng(3)
    n = 4000
    first = pd.to_datetime(rng.choice(pd.date_range("2024-11-20", "2025-02-03"), n))
    inc = pd.DataFrame({"first_alarm": (first - pd.Timestamp("1970-01-01")).days.astype(float),
                        "t": rng.exponential(300, n), "event": rng.random(n) < 0.4,
                        "kind": rng.choice(["pending / uncorrectable", "reallocation growth only"], n)})
    o = leakage.onset_comparison(inc)
    assert set(o.onset) == {"holiday", "around"} and set(o.days) == set(leakage.KM_GRID)
    assert (o.lo <= o.failed).all() and (o.failed <= o.hi).all()
    for _, g in o.groupby(["kind", "onset"]):
        assert g.sort_values("days").failed.is_monotonic_increasing

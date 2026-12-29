"""Lexis split of exposure by calendar period x age band, and the GLM fitted on it."""
import numpy as np
import pandas as pd

from bbrel import afr

CUTS = ["2023-10-01", "2024-10-01", "2025-10-01", "2026-10-01"]


def drives_frame(rows):
    d = pd.DataFrame(rows, columns=["serial_number", "first_date", "last_date", "entry_age_d", "event", "g"])
    d["first_date"] = pd.to_datetime(d.first_date).dt.date
    d["last_date"] = pd.to_datetime(d.last_date).dt.date
    d["exit_age_d"] = d.entry_age_d + (pd.to_datetime(d.last_date) - pd.to_datetime(d.first_date)).dt.days + 1
    return d


def test_split_conserves_exposure_and_places_the_failure():
    d = drives_frame([("A", "2024-09-01", "2025-10-30", 300.0, True, "x"),
                      ("B", "2025-01-01", "2025-03-31", 0.0, False, "x")])
    out = afr.lexis_split(d, CUTS, by=["g"]).set_index(["period", "age_band"])
    assert abs(out.drive_years.sum() * 365.25 - 515) < 1e-9
    assert abs(out.loc[(pd.Timestamp("2023-10-01"), "[0, 1)"), "drive_years"] * 365.25 - 30) < 1e-9
    assert abs(out.loc[(pd.Timestamp("2024-10-01"), "[0, 1)"), "drive_years"] * 365.25 - (35.25 + 90)) < 1e-9
    assert abs(out.loc[(pd.Timestamp("2024-10-01"), "[1, 2)"), "drive_years"] * 365.25 - 329.75) < 1e-9
    assert out.failures.sum() == 1 and out.loc[(pd.Timestamp("2025-10-01"), "[1, 2)"), "failures"] == 1


def test_split_drops_exposure_outside_the_cuts():
    d = drives_frame([("A", "2022-01-01", "2024-09-30", 0.0, True, "x")])
    out = afr.lexis_split(d, CUTS, by=["g"])
    assert abs(out.drive_years.sum() * 365.25 - 366) < 1e-9       # Oct 2023 – Sep 2024 only (2024 is a leap year)
    assert out.failures.sum() == 1


def test_split_glm_recovers_an_age_effect_spread_across_years():
    # hazard 0.1/yr below age 2 and 0.2/yr from age 2; each drive is followed from a random start for up to
    # three years, so most drives cross age bands and study years
    rng = np.random.default_rng(1)
    n, Y = 20000, 365.25
    h1, h2 = 0.1 / Y, 0.2 / Y
    age0 = rng.uniform(0, 4 * Y, n)
    start = pd.Timestamp("2023-10-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    follow = (pd.Timestamp("2026-09-30") - start).days.to_numpy().astype(float)
    to_2y = np.clip(2 * Y - age0, 0, None)
    t1 = rng.exponential(1 / h1, n)
    t = np.where(t1 < to_2y, t1, to_2y + rng.exponential(1 / h2, n))   # piecewise-exponential failure time
    fail = t < follow
    days = np.floor(np.minimum(t, follow)).astype(int)
    d = drives_frame([(f"S{i}", start[i].date(), (start[i] + pd.Timedelta(int(days[i]), "D")).date(), float(age0[i]),
                       bool(fail[i]), "x") for i in range(n)])
    d["age_ok"], d["manufacturer"], d["capacity_tb"] = True, ["Toshiba", "Seagate"] * (n // 2), 16.0
    irr, info = afr.poisson_glm_split(d, CUTS)
    r = irr.set_index("term").irr
    band = lambda b: r[f"C(age_band, Treatment('[3, 4)'))[T.{b}]"]
    assert 0.4 < band("[0, 1)") < 0.62 and 0.4 < band("[1, 2)") < 0.62     # half the reference band's rate
    assert 0.85 < band("[2, 3)") < 1.18
    assert info["failures"] == int(d.event.sum())

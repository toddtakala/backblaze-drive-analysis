"""Tests for the shrunk model rates and the early-warning screen."""
import numpy as np
import pandas as pd
import pytest

from bbrel import shrinkage as sh


def test_gamma_prior_recovered():
    rng = np.random.default_rng(1)
    a, b = 2.0, 1.5                                   # prior mean 1.33, sd 0.94
    E = rng.uniform(5, 200, 4000)
    theta = rng.gamma(a, 1 / b, E.size)
    O = rng.poisson(theta * E)
    a_hat, b_hat = sh.fit_gamma_prior(O, E)
    assert a_hat == pytest.approx(a, rel=0.1)
    assert a_hat / b_hat == pytest.approx(a / b, rel=0.05)


def test_posterior_shrinks_small_counts_more():
    # same raw ratio (3x), very different evidence
    p = sh.posterior([3, 300], [1.0, 100.0], a=2.0, b=2.0)
    assert p.eb_mean[0] < 2.0 < p.eb_mean[1] < 3.0
    assert p.eb_mean[1] == pytest.approx(302 / 102)
    assert (p.eb_q025 < p.eb_mean).all() and (p.eb_mean < p.eb_q975).all()


def test_ic025_matches_worked_example():
    # Noren et al. closed form, the two pairs in the library's disproportionality notes
    ic = sh.ic025([30, 3], [6.1, 0.2])
    assert ic[0] == pytest.approx(1.59, abs=0.01)
    assert ic[1] == pytest.approx(0.25, abs=0.01)


def _cells(rates: dict, years=100.0, months=("2026-01",), bands=(0, 1), mult=None):
    """Expected-value cells: each model has `years` in each band; failures = rate * years (* month mult)."""
    rows = []
    for m in months:
        k = (mult or {}).get(m, 1.0)
        for model, r in rates.items():
            for band in bands:
                rr = r[band] if isinstance(r, (list, tuple)) else r
                rows.append({"model": model, "month": m, "band": band, "drive_years": years,
                             "failures": int(round(rr * years * k))})
    return pd.DataFrame(rows)


def test_standardized_excludes_model_from_its_own_reference():
    # A is twice B and C in every band; with A in its own reference its ratio would be pulled toward 1
    c = _cells({"A": 0.2, "B": 0.1, "C": 0.1})
    s = sh.standardized(c).set_index("model")
    assert s.loc["A", "observed"] / s.loc["A", "expected"] == pytest.approx(2.0)
    assert s.loc["B", "observed"] / s.loc["B", "expected"] == pytest.approx(2 / 3, rel=1e-6)


def test_standardized_adjusts_for_age():
    # A only has old drives, B only young; both match the fleet at their ages -> ratio 1, raw AFRs 5x apart
    c = pd.DataFrame({"model": ["A", "B", "C", "C"], "month": "2026-01", "band": [1, 0, 0, 1],
                      "drive_years": 100.0, "failures": [50, 10, 10, 50]})
    s = sh.standardized(c).set_index("model")
    assert s.loc["A", "observed"] / s.loc["A", "expected"] == pytest.approx(1.0)
    assert s.loc["B", "observed"] / s.loc["B", "expected"] == pytest.approx(1.0)


def test_calibration_cancels_fleet_wide_shock():
    # every model fails 2x in the window (a sweep / recording effect): the proportion screen sees nothing,
    # the rate screen sees everyone
    months = ("2026-01", "2026-02", "2026-03", "2026-04")
    c = _cells({"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.1}, years=2000.0, months=months, mult={"2026-04": 2.0})
    win, hist = c[c.month == "2026-04"], c[c.month < "2026-04"]
    prop = sh.standardized(win, hist=hist, calibrate=True)
    rate = sh.standardized(win, hist=hist, calibrate=False)
    assert np.allclose(prop.observed / prop.expected, 1.0)
    assert np.allclose(rate.observed / rate.expected, 2.0)


def test_screen_flags_only_the_bad_model():
    months = tuple(f"2026-{m:02d}" for m in range(1, 7))
    rates = {f"M{i}": 0.02 for i in range(8)} | {"BAD": 0.08}
    c = _cells(rates, years=2000.0, months=months)
    s = sh.screen(c, window=3, burn_in=3)
    flagged = set(s.loc[s.flag_eb, "model"])
    assert flagged == {"BAD"}


def test_monthly_cells_conserve_exposure_and_failures():
    drives = pd.DataFrame({
        "serial_number": ["a", "b", "c"], "model": ["X", "X", "Y"],
        "first_date": ["2026-01-01", "2026-01-20", "2026-02-10"],
        "last_date": ["2026-03-31", "2026-02-09", "2026-03-15"],
        "drive_days": [90, 21, 30],                       # c has a 4-day gap in its records
        "entry_age_d": [100.0, 170.0, 3000.0], "event": [False, True, True], "age_ok": True})
    drives["exit_age_d"] = drives.entry_age_d + [90, 21, 34]
    c = sh.monthly_cells(drives)
    assert c.drive_years.sum() == pytest.approx(drives.drive_days.sum() / sh.DAYS_PER_YEAR)
    assert c.failures.sum() == 2
    assert set(c[c.failures > 0].month) == {"2026-02", "2026-03"}
    # b is 170-191 days old: band 0 (< 0.5 y); c is ~8.2 y: the pooled > 8 y band
    assert c.loc[(c.model == "Y"), "band"].unique().tolist() == [len(sh.EDGES_Y) - 2]

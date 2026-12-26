import numpy as np
import pandas as pd
import pytest

from bbrel import burnin

TAB = pd.DataFrame({"age_lo_d": [0, 10, 30], "age_hi_d": [10, 30, 365], "rate": [0.10, 0.03, 0.01]})


def test_early_hazard_counts_exposure_only_while_observed():
    d = pd.DataFrame({"entry_age_d": [0.0, 5.0, 20.0, 0.0], "exit_age_d": [8.0, 40.0, 25.0, 100.0],
                      "event": [True, False, True, False]})
    t = burnin.early_hazard(d, [0, 10, 30, 365]).set_index("age_lo_d")
    assert t.loc[0, "drive_years"] * burnin.Y == pytest.approx(8 + 5 + 0 + 10)
    assert t.loc[10, "drive_years"] * burnin.Y == pytest.approx(0 + 20 + 5 + 20)
    assert t.loc[30, "drive_years"] * burnin.Y == pytest.approx(10 + 70)
    assert list(t.failures) == [1, 1, 0]
    assert t.loc[0, "rate_lo"] < t.loc[0, "rate"] < t.loc[0, "rate_hi"]


def test_cumulative_failure_is_piecewise():
    h = burnin.cumulative_hazard(TAB, [5, 10, 20, 400])
    assert h == pytest.approx([0.10 * 5 / burnin.Y, 0.10 * 10 / burnin.Y, (0.10 * 10 + 0.03 * 10) / burnin.Y,
                               (0.10 * 10 + 0.03 * 20 + 0.01 * 335) / burnin.Y])
    assert burnin.cumulative_failure(TAB, [20])[0] == pytest.approx(1 - np.exp(-h[2]))


def test_break_even_and_best_burn_in_follow_the_hazard():
    # with a decreasing hazard the fewest idle days per failure is at the shortest burn-in, about 1 / hazard
    b, v = burnin.break_even(TAB)
    assert b == 1 and v == pytest.approx(burnin.Y / 0.10, rel=1e-3)
    # a failure worth less than that never pays
    assert burnin.best_burn_in(TAB, 0.9 * v) == (0, 0.0)
    # between 1/h1 and 1/h2: burn in through the first band and stop where the hazard drops below 1/R
    R = 0.5 * (burnin.Y / 0.10 + burnin.Y / 0.03)
    assert burnin.best_burn_in(TAB, R)[0] == 10
    # above 1/h2 as well: through the second band
    R = 0.5 * (burnin.Y / 0.03 + burnin.Y / 0.01)
    assert burnin.best_burn_in(TAB, R)[0] == 30
    # a hazard that rises at first makes a longer burn-in the most efficient
    up = pd.DataFrame({"age_lo_d": [0, 7, 14], "age_hi_d": [7, 14, 365], "rate": [0.02, 0.03, 0.01]})
    assert burnin.break_even(up)[0] == 14

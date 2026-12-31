"""The rate decomposition's arithmetic, and the network on a made-up series whose parts are known."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bbrel import ratedecomp as rd


def test_yearly_waves_repeat_after_a_year_and_average_to_nothing():
    days = np.arange(1, 366)
    f = rd.fourier(days)
    assert f.shape == (365, 2 * rd.HARMONICS)
    assert rd.fourier([10.0])[0] == pytest.approx(rd.fourier([10.0 + rd.YEAR])[0])
    assert np.abs(f.mean(axis=0)).max() < 0.01
    assert rd.annual_curve(np.zeros(2 * rd.HARMONICS)) == pytest.approx(np.ones(365))


def test_slow_waves_get_shorter_with_their_number():
    w = rd.slow_waves(np.array([0.0, 3.0, 12.0]), waves=4)
    assert w.shape == (3, 8)
    assert w[0] == pytest.approx(w[2], abs=1e-9)                      # every wave has come round after 12 years
    assert w[1, 6] == pytest.approx(0, abs=1e-9) and w[1, 7] == pytest.approx(1)   # the fourth wave is 3 years long


def test_holiday_is_the_year_end_shutdown():
    assert rd.holiday([12, 12, 12, 1, 1, 7], [18, 19, 31, 4, 5, 1]).tolist() == [0, 1, 1, 1, 0, 0]


def test_centred_effects_multiply_to_one():
    effect, shift = rd.centred(np.log([0.8, 1.0, 1.25, 2.0]))
    assert np.exp(effect).prod() == pytest.approx(1) and np.exp(effect + shift) == pytest.approx([0.8, 1.0, 1.25, 2.0])


def test_error_measures():
    assert rd.wape([10, 30], [12, 24]) == pytest.approx(8 / 40)
    assert rd.poisson_deviance([0, 3, 5], [0.5, 3, 5]) == pytest.approx(1.0)       # only the first day misses: 2 * 0.5
    assert rd.poisson_deviance([4], [2]) > rd.poisson_deviance([4], [3]) > 0


def test_a_piecewise_trend_continues_in_a_straight_line():
    h = rd.hinges([0.0, 1.0, 2.0, 3.0], knots=[1.0])
    assert h.tolist() == [[0, 0], [1, 0], [2, 1], [3, 2]]


def test_the_network_recovers_a_known_trend_and_known_seasons():
    keras = pytest.importorskip("keras")
    keras.utils.set_random_seed(1)
    rng = np.random.default_rng(1)
    days = np.arange(2000)
    weekday, doy = days % 7, days % 365 + 1
    week = np.log([1.2, 1.1, 1.0, 1.0, 1.0, 0.9, 0.7])
    true = np.exp(np.log(0.02) + 0.5 * days / 2000 + week[weekday] + 0.2 * np.sin(2 * np.pi * doy / rd.YEAR))
    exposure = np.full(len(days), 400.0)                              # drive-years a day
    y = rng.poisson(true * exposure)
    x = {"t": (days / 2000)[:, None], "slow_waves": rd.slow_waves(days / rd.YEAR, 1), "weekday": weekday[:, None], "fourier": rd.fourier(doy),
         "holiday": np.zeros((len(days), 1)), "series": np.zeros((len(days), 1), int), "log_exposure": np.log(exposure)[:, None]}
    model, _ = rd.build(1, float(np.log(y.sum() / exposure.sum())), waves_in_trend=1)
    model.compile(optimizer=keras.optimizers.Adam(0.01), loss="poisson")
    model.fit(x, y.astype(float), batch_size=100, epochs=150, verbose=0)
    got, _ = rd.centred(model.get_layer("weekday_effect").get_weights()[0][:, 0])
    assert np.exp(got) == pytest.approx(np.exp(rd.centred(week)[0]), abs=0.05)
    assert model.get_layer("annual_effect").get_weights()[0][0, 0] == pytest.approx(0.2, abs=0.04)
    mu = model.predict(x, verbose=0)[:, 0]
    assert rd.poisson_deviance(y, mu) < 1.15 * rd.poisson_deviance(y, true * exposure)

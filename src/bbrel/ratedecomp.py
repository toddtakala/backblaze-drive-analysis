"""A failure-rate time series split into trend, seasons and what is left, with a small neural network (Keras).

For day d of series s (the fleet, or one drive model), with E drive-years of exposure that day:

    failures ~ Poisson(mu),    log mu = log E + trend_s(t) + weekday(d) + time_of_year(d) + holiday(d)

    trend         a weighted sum of a few fixed slow shapes: a level, a straight line, and sine and cosine waves no
                  shorter than three years. The network learns the weights, from a small vector it also learns for each
                  series, so every series gets its own curve and similar series get similar ones. Because the shapes
                  are fixed, the trend cannot bend faster than every three years, and so cannot follow a cluster that
                  lasts a few weeks. (A free-form network on time did exactly that: see docs/rate-decomposition.md.)
                  How many waves is chosen by leaving out blocks of eight weeks and seeing which choice fills them in best
    weekday       one number for each day of the week, shared by every series
    time of year  a few sine and cosine waves of the date (Fourier terms), shared by every series
    holiday       one number for the year-end shutdown, December 19 to January 4, which the study found by other means

A forecast needs a rule for the trend past the last fitted day: its last value, its average over the last fitted
year, or the network's own continuation. scripts/rate_decomposition.py picks the rule on an earlier year.

The Poisson likelihood is what lets this work on daily counts that are mostly zero, where a decomposition of rates would
divide by small numbers. Exposure enters as a fixed offset, so a growing fleet is not mistaken for a trend. The seasons
are centred to multiply to 1 over a week and over a year, and their level goes into the trend, which is then the
annualized failure rate at an average time of week and year.

The arithmetic here needs only numpy. `build` needs Keras, and is used by scripts/rate_decomposition.py.
"""
from __future__ import annotations

import numpy as np

HARMONICS = 3
YEAR = 365.25
SLOW_PERIOD = 12.0                         # the trend's longest wave, in years; wave k is 12 / k years long


def slow_waves(years, waves: int, period: float = SLOW_PERIOD) -> np.ndarray:
    """Time as slow sine and cosine waves, for the trend network."""
    angle = 2 * np.pi * np.asarray(years, float)[:, None] * np.arange(1, waves + 1)[None, :] / period
    return np.stack([np.sin(angle), np.cos(angle)], axis=2).reshape(len(angle), 2 * waves)


def holiday(month, day) -> np.ndarray:
    """1 on December 19 to January 4, the year-end shutdown, else 0."""
    month, day = np.asarray(month), np.asarray(day)
    return (((month == 12) & (day >= 19)) | ((month == 1) & (day <= 4))).astype(float)


def fourier(day_of_year, harmonics: int = HARMONICS) -> np.ndarray:
    """Sine and cosine waves of the time of year: columns sin 1, cos 1, sin 2, cos 2, ..."""
    angle = 2 * np.pi * np.asarray(day_of_year, float)[:, None] * np.arange(1, harmonics + 1)[None, :] / YEAR
    return np.stack([np.sin(angle), np.cos(angle)], axis=2).reshape(len(angle), 2 * harmonics)


def centred(log_effect) -> tuple[np.ndarray, float]:
    """Effects on the log scale with their mean removed (so they multiply to 1), and the mean that was removed."""
    log_effect = np.asarray(log_effect, float)
    return log_effect - log_effect.mean(), float(log_effect.mean())


def annual_curve(coef, harmonics: int = HARMONICS) -> np.ndarray:
    """The time-of-year multiplier for each of 365 days, from the Fourier coefficients."""
    return np.exp(fourier(np.arange(1, 366), harmonics) @ np.asarray(coef, float))


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error across series: sum of absolute errors over sum of actuals."""
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(actual - forecast).sum() / actual.sum())


def poisson_deviance(y, mu) -> float:
    """Twice the gap in log-likelihood between a perfect fit and this one; lower is better."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * (term - (y - mu)).sum())


def hinges(t, knots) -> np.ndarray:
    """A piecewise-linear trend's columns: t itself, then max(0, t - knot) for each knot. It continues in a straight line."""
    t = np.asarray(t, float)
    return np.column_stack([t] + [np.maximum(0, t - k) for k in knots])


def build(series: int, start_log_rate: float, waves_in_trend: int, harmonics: int = HARMONICS, embed: int = 4, free_form: bool = False):
    """The network: (failures model, trend model). Inputs: t, slow_waves, weekday, fourier, holiday, series, log_exposure.

    free_form replaces the weighted sum of fixed shapes with two hidden layers on the same inputs: the design that was
    tried first and set aside, kept so that the comparison can be rerun."""
    import keras
    from keras import layers

    t = keras.Input((1,), name="t")
    slow = keras.Input((2 * waves_in_trend,), name="slow_waves")
    shut = keras.Input((1,), name="holiday")
    weekday = keras.Input((1,), dtype="int32", name="weekday")
    waves = keras.Input((2 * harmonics,), name="fourier")
    which = keras.Input((1,), dtype="int32", name="series")
    log_exposure = keras.Input((1,), name="log_exposure")
    vector = layers.Flatten()(layers.Embedding(series, embed, name="series_vector")(which))
    if free_form:
        h = layers.Concatenate()([t, slow, vector])
        h = layers.Dense(32, activation="tanh")(layers.Dense(32, activation="tanh")(h))
        trend = layers.Dense(1, bias_initializer=keras.initializers.Constant(start_log_rate), name="trend")(h)
    else:
        shapes = layers.Concatenate(name="trend_shapes")([t, slow])                     # the straight line and the slow waves
        weights = layers.Dense(1 + 2 * waves_in_trend, name="trend_weights")(vector)        # this series' weight on each shape
        level = layers.Dense(1, bias_initializer=keras.initializers.Constant(start_log_rate), name="trend_level")(vector)
        trend = layers.Add(name="trend")([level, layers.Dot(axes=1)([shapes, weights])])
    week = layers.Flatten()(layers.Embedding(7, 1, embeddings_initializer="zeros", name="weekday_effect")(weekday))
    year = layers.Dense(1, use_bias=False, kernel_initializer="zeros", name="annual_effect")(waves)
    closed = layers.Dense(1, use_bias=False, kernel_initializer="zeros", name="holiday_effect")(shut)
    mu = layers.Activation("exponential", name="failures")(layers.Add()([log_exposure, trend, week, year, closed]))
    return keras.Model([t, slow, weekday, waves, shut, which, log_exposure], mu), keras.Model([t, slow, which], trend)

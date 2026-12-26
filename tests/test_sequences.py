"""Sequence windows: each reading lands at its day's position; gaps and missing values are marked."""
import numpy as np
import pandas as pd

from bbrel import sequences as sq
from bbrel.predict import SMART

K = len(SMART)


def days(rows):
    """rows: (serial code, day, {attr: value})."""
    df = pd.DataFrame([{"serial": s, "day": d, **{a: v.get(a, 0.0) for a in SMART}} for s, d, v in rows])
    return df.sort_values(["serial", "day"]).reset_index(drop=True)


def test_window_positions_gaps_and_missing():
    d = days([(0, 100, {"reallocated_sectors": 5.0}),
              (0, 102, {"reallocated_sectors": 8.0, "reported_uncorrectable": np.nan}),
              (0, 103, {"reallocated_sectors": 9.0}),
              (1, 103, {"pending_sectors": 2.0})])          # another drive, same day
    X = sq.fill(np.array([103, 103]), np.array([0, 1]), d, L=5)
    i_r, i_u, i_p = SMART.index("reallocated_sectors"), SMART.index("reported_uncorrectable"), SMART.index("pending_sectors")
    a = X[0]
    # window 99..103: positions 0=99 (absent), 1=100, 2=101 (gap), 3=102, 4=103
    assert a[:, 2 * K].tolist() == [0, 1, 0, 1, 1]
    assert a[1, i_r] == np.float32(np.log1p(5)) and a[4, i_r] == np.float32(np.log1p(9))
    assert a[0, :K].sum() == 0 and (a[0, K:2 * K] == 1).all()          # absent day: no values, all missing
    assert a[3, K + i_u] == 1 and a[3, i_u] == 0                         # missing value on a reported day
    assert a[4, K + i_u] == 0
    b = X[1]
    assert b[:, 2 * K].tolist() == [0, 0, 0, 0, 1] and b[4, i_p] == np.float32(np.log1p(2))


def test_window_ignores_readings_outside_it():
    d = days([(0, 90, {"reallocated_sectors": 50.0}), (0, 100, {}), (0, 110, {"reallocated_sectors": 70.0})])
    X = sq.fill(np.array([100]), np.array([0]), d, L=5)
    assert X[0, :, 2 * K].tolist() == [0, 0, 0, 0, 1]
    assert X[0, :, :K].max() == 0


def test_transform_is_signed_log1p():
    v = np.array([-3.0, 0.0, 3.0])
    assert np.allclose(sq.transform(v), [-np.log1p(3), 0, np.log1p(3)])


def test_bucket_of_keeps_row_order():
    serials = pd.Series([f"S{i:07d}" for i in range(300_000)])
    one = np.array([sq.bucket_of(serials.iloc[[i]])[0] for i in range(0, 300_000, 29_999)])
    assert (sq.bucket_of(serials)[::29_999] == one).all()

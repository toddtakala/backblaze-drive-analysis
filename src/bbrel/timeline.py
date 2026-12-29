"""Study years and analysis origins for the full history.

A study year runs Oct 1 to Sep 30, so the last one is the one-year study (Oct 2025 – Sep 2026). It is named
by the year it starts in: 2025 is Oct 2025 – Sep 2026, labelled "2025–26".

Analysis origins are the Oct 1 dates from FIRST_ORIGIN to the start of the last complete study year. Before
FIRST_ORIGIN the current models' fleet is too small to score anything on (fewer than 9,000 drives and 60
failures a year); those years still count toward ages, life models and pooled tables, but are never a test
year.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

YEAR_START_MONTH = 10
FIRST_ORIGIN = dt.date(2017, 10, 1)


def _date(x) -> dt.date:
    return pd.Timestamp(x).date()


def year_start(d) -> dt.date:
    """Oct 1 of the study year that contains d."""
    d = _date(d)
    y = d.year if d.month >= YEAR_START_MONTH else d.year - 1
    return dt.date(y, YEAR_START_MONTH, 1)


def study_year(dates) -> pd.Series | int:
    """The study year (the calendar year it starts in) of each date."""
    if np.isscalar(dates) or isinstance(dates, (dt.date, pd.Timestamp)):
        return year_start(dates).year
    s = pd.to_datetime(pd.Series(dates))
    return (s.dt.year - (s.dt.month < YEAR_START_MONTH)).astype(int)


def label(year: int) -> str:
    """2025 -> '2025–26'."""
    return f"{year}–{(year + 1) % 100:02d}"


def year_span(year: int) -> tuple[dt.date, dt.date]:
    """First and last day of a study year."""
    return dt.date(year, YEAR_START_MONTH, 1), dt.date(year + 1, YEAR_START_MONTH, 1) - dt.timedelta(days=1)


def origins(last_date, first=FIRST_ORIGIN) -> list[dt.date]:
    """Oct 1 origins from `first` whose study year is complete by last_date."""
    last = _date(last_date)
    out, y = [], first.year
    while year_span(y)[1] <= last:
        out.append(dt.date(y, YEAR_START_MONTH, 1))
        y += 1
    return out


def last_year(last_date) -> tuple[dt.date, dt.date]:
    """The 365 or 366 days ending on last_date, as (first, last): 'last year' in a whole-history run."""
    last = _date(last_date)
    first = (pd.Timestamp(last) - pd.DateOffset(years=1) + pd.Timedelta(1, "D")).date()
    return first, last


def period_text(a, b) -> str:
    """'Oct 2025 – Sep 2026'."""
    return f"{_date(a):%b %Y} – {_date(b):%b %Y}"

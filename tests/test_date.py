"""Tests for ``pandalogue.date.DateDescriber``."""

import pandas as pd
import pytest

from pandalogue.date import DateDescriber


def test_missing_column_raises_key_error() -> None:
    """Raise ``KeyError`` when the requested column is absent from the DataFrame."""
    df = pd.DataFrame({"created": pd.to_datetime(["2026-01-01"])})
    with pytest.raises(KeyError):
        DateDescriber("other").describe(df)


def test_string_date_raises_type_error() -> None:
    """Raise ``TypeError`` when describing a column of date strings rather than datetimes."""
    df = pd.DataFrame({"created": ["2026-01-01", "2026-01-02"]})
    with pytest.raises(TypeError):
        DateDescriber("created").describe(df)


def test_no_dates_when_all_nat() -> None:
    """Report no dates when all entries are missing or ``NaT``."""
    df = pd.DataFrame({"created": pd.to_datetime([None, pd.NaT])})
    assert DateDescriber("created").describe(df) == [
        "The created column has no dates to describe."
    ]


def test_one_date_and_all_same() -> None:
    """Distinguish a single valid date from multiple identical dates."""
    df_one = pd.DataFrame({"d": pd.to_datetime(["2026-05-10", pd.NaT])})
    assert DateDescriber("d").describe(df_one) == [
        "The only date in d is 2026-05-10."
    ]

    df_same = pd.DataFrame({"d": pd.to_datetime(["2026-05-10", "2026-05-10"])})
    assert DateDescriber("d").describe(df_same) == [
        "Every date in d is 2026-05-10."
    ]


def test_range_days_and_time_included_when_non_midnight() -> None:
    """Format date ranges in days or include times when timestamps are non-midnight."""
    df_days = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-03-05"])})
    assert DateDescriber("d").describe(df_days) == [
        "The dates in d run from 2026-01-01 to 2026-03-05 (63 days)."
    ]

    df_time = pd.DataFrame(
        {"d": pd.to_datetime(["2026-01-01 08:30", "2026-01-01 12:00"])}
    )
    assert DateDescriber("d").describe(df_time) == [
        "The dates in d run from 2026-01-01 08:30 to 2026-01-01 12:00 (less than a day)."
    ]


def test_timezone_aware_column() -> None:
    """Describe timezone-aware datetime columns accurately."""
    df = pd.DataFrame(
        {"d": pd.date_range("2026-01-01", periods=2, freq="1D", tz="UTC")}
    )
    assert DateDescriber("d").describe(df) == [
        "The dates in d run from 2026-01-01 to 2026-01-02 (1 day)."
    ]


def test_does_not_mutate_dataframe() -> None:
    """Leave the input DataFrame unmodified after describing a column."""
    df = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    snapshot = df.copy(deep=True)
    DateDescriber("d").describe(df)
    pd.testing.assert_frame_equal(df, snapshot)

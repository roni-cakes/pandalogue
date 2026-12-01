"""Tests for DateDescriber. Run from the project folder with: python -m pytest"""
""""Tests for ``pandalogue.date.DateDescriber``."""
""""""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.date import DateDescriber


def test_missing_column_raises_key_error() -> None:
    """Raise ``KeyError`` when the requested column is absent from the DataFrame."""
    df = pd.DataFrame({"created": pd.to_datetime(["2026-01-01"])})
    with pytest.raises(KeyError):
        DateDescriber("other").describe(df)
def make(values, name="when"):
    """Create a single-column DataFrame with datetime values."""
    return pd.DataFrame({name: pd.to_datetime(values)})


def test_string_date_raises_type_error() -> None:
    """Raise ``TypeError`` when describing a column of date strings rather than datetimes."""
    df = pd.DataFrame({"created": ["2026-01-01", "2026-01-02"]})
    with pytest.raises(TypeError):
        DateDescriber("created").describe(df)
def test_is_a_base_describer():
    """Verify that DateDescriber inherits from BaseDescriber."""
    assert isinstance(DateDescriber("when"), BaseDescriber)


def test_no_dates_when_all_nat() -> None:
    """Report no dates when all entries are missing or ``NaT``."""
    df = pd.DataFrame({"created": pd.to_datetime([None, pd.NaT])})
    assert DateDescriber("created").describe(df) == [
        "The created column has no dates to describe."
    ]
def test_normal_column_gives_one_sentence():
    """Verify a standard date column reports start date, end date, and day span."""
    df = make(["2026-01-01", "2026-02-10", "2026-03-05"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days)."
    ]


def test_one_date_and_all_same() -> None:
    """Distinguish a single valid date from multiple identical dates."""
    df_one = pd.DataFrame({"d": pd.to_datetime(["2026-05-10", pd.NaT])})
    assert DateDescriber("d").describe(df_one) == [
        "The only date in d is 2026-05-10."
    ]
def test_order_of_rows_does_not_matter():
    """Verify date range output is independent of row ordering."""
    df = make(["2026-03-05", "2026-01-01", "2026-02-10"])
    assert DateDescriber("when").describe(df)[0] == (
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days)."
    )


def test_one_day_is_singular():
    """Verify a one-day difference uses singular '1 day'."""
    df = make(["2026-01-01", "2026-01-02"])
    assert DateDescriber("when").describe(df)[0].endswith("(1 day).")


def test_empty_cells_are_ignored():
    """Verify NaT/None values are ignored when computing the date range."""
    df = make(["2026-01-01", None, "2026-01-11"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 to 2026-01-11 (10 days)."
    ]

    df_same = pd.DataFrame({"d": pd.to_datetime(["2026-05-10", "2026-05-10"])})
    assert DateDescriber("d").describe(df_same) == [
        "Every date in d is 2026-05-10."
    ]


def test_all_empty_column():
    """Verify a column of all missing/NaT dates reports no dates to describe."""
    df = make([None, None])
    assert DateDescriber("when").describe(df) == [
        "The when column has no dates to describe."
    ]


def test_range_days_and_time_included_when_non_midnight() -> None:
    """Format date ranges in days or include times when timestamps are non-midnight."""
    df_days = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-03-05"])})
    assert DateDescriber("d").describe(df_days) == [
        "The dates in d run from 2026-01-01 to 2026-03-05 (63 days)."
    ]

def test_single_value():
    """Verify a single non-null date reports it as the only date."""
    df = make(["2026-05-01"])
    assert DateDescriber("when").describe(df) == [
        "The only date in when is 2026-05-01."
    ]

    df_time = pd.DataFrame(
        {"d": pd.to_datetime(["2026-01-01 08:30", "2026-01-01 12:00"])}
    )
    assert DateDescriber("d").describe(df_time) == [
        "The dates in d run from 2026-01-01 08:30 to 2026-01-01 12:00 (less than a day)."
    ]

def test_all_values_the_same():
    """Verify identical dates report that every date matches."""
    df = make(["2026-05-01", "2026-05-01"])
    assert DateDescriber("when").describe(df) == [
        "Every date in when is 2026-05-01."
    ]


def test_timezone_aware_column() -> None:
    """Describe timezone-aware datetime columns accurately."""
    df = pd.DataFrame(
        {"d": pd.date_range("2026-01-01", periods=2, freq="1D", tz="UTC")}
    )
    assert DateDescriber("d").describe(df) == [
        "The dates in d run from 2026-01-01 to 2026-01-02 (1 day)."
    ]
def test_times_are_shown_only_when_there_are_some():
    """Verify non-midnight times are included in formatted date endpoints."""
    df = make(["2026-01-01 08:30", "2026-01-03 17:45"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 08:30 to 2026-01-03 17:45 (2 days)."
    ]


def test_same_day_with_different_times():
    """Verify sub-day spans on the same date report 'less than a day'."""
    df = make(["2026-01-01 08:00", "2026-01-01 17:00"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 08:00 "
        "to 2026-01-01 17:00 (less than a day)."
    ]


def test_does_not_mutate_dataframe() -> None:
    """Leave the input DataFrame unmodified after describing a column."""
def test_midnight_only_hides_the_time():
    """Verify midnight-only timestamps omit the time portion."""
    df = make(["2026-01-01 00:00:00", "2026-01-04 00:00:00"])
    assert "00:00" not in DateDescriber("when").describe(df)[0]


def test_time_zone_aware_column_works():
    """Verify timezone-aware datetime columns are described accurately."""
    values = pd.to_datetime(["2026-01-01", "2026-01-31"]).tz_localize("UTC")
    df = pd.DataFrame({"when": values})
    assert DateDescriber("when").describe(df)[0].endswith("(30 days).")


def test_returns_list_of_strings():
    """Verify describe() returns a list of strings."""
    result = DateDescriber("when").describe(make(["2026-01-01", "2026-01-05"]))
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """Verify a missing column raises KeyError."""
    with pytest.raises(KeyError):
        DateDescriber("later").describe(make(["2026-01-01"]))


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"when": [1, 2, 3]}),
        pd.DataFrame({"when": ["2026-01-01", "2026-01-02"]}),  # text, not dates
        pd.DataFrame({"when": [True, False]}),
    ],
)
def test_not_a_date_column_raises_type_error(df):
    """Verify non-datetime columns (numbers, date strings, booleans) raise TypeError."""
    with pytest.raises(TypeError):
        DateDescriber("when").describe(df)


def test_repr_comes_from_the_parent():
    """Verify repr() formats the class name and column name."""
    assert repr(DateDescriber("when")) == "DateDescriber(column='when')"


def test_does_not_mutate_dataframe():
    """Verify describe() leaves the input DataFrame unchanged."""
    df = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    snapshot = df.copy(deep=True)
    DateDescriber("d").describe(df)

"""Tests for DateDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.describers import DateDescriber


def make(values, name="when"):
    """Build a one-column DataFrame whose values are converted with pd.to_datetime."""
    return pd.DataFrame({name: pd.to_datetime(values)})


def test_is_a_base_describer():
    """Verify that DateDescriber is an instance of BaseDescriber."""
    assert isinstance(DateDescriber("when"), BaseDescriber)


def test_normal_column_gives_one_sentence():
    """Verify that a date column gives one sentence with first date, last date and
    span."""
    df = make(["2026-01-01", "2026-02-10", "2026-03-05"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days)."
    ]


def test_order_of_rows_does_not_matter():
    """Verify that unsorted dates give the same earliest-to-latest sentence."""
    df = make(["2026-03-05", "2026-01-01", "2026-02-10"])
    assert DateDescriber("when").describe(df)[0] == (
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days)."
    )


def test_one_day_is_singular():
    """Verify that a one-day span is written as "(1 day)." in the singular."""
    df = make(["2026-01-01", "2026-01-02"])
    assert DateDescriber("when").describe(df)[0].endswith("(1 day).")


def test_empty_cells_are_ignored():
    """Verify that empty cells are ignored when finding the first and last dates."""
    df = make(["2026-01-01", None, "2026-01-11"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 to 2026-01-11 (10 days)."
    ]


def test_all_empty_column():
    """Verify that a column of only empty cells says it has no dates to describe."""
    df = make([None, None])
    assert DateDescriber("when").describe(df) == [
        "The when column has no dates to describe."
    ]


def test_single_value():
    """Verify that a column with one date says it is the only date."""
    df = make(["2026-05-01"])
    assert DateDescriber("when").describe(df) == [
        "The only date in when is 2026-05-01."
    ]


def test_all_values_the_same():
    """Verify that a column of identical dates says every date is that value."""
    df = make(["2026-05-01", "2026-05-01"])
    assert DateDescriber("when").describe(df) == [
        "Every date in when is 2026-05-01."
    ]


def test_times_are_shown_only_when_there_are_some():
    """Verify that dates with non-midnight times are shown with their times (HH:MM) and
    that the span counts whole days (2 days here)."""
    df = make(["2026-01-01 08:30", "2026-01-03 17:45"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 08:30 to 2026-01-03 17:45 (2 days)."
    ]


def test_same_day_with_different_times():
    """Verify that two times on the same day give a span of "less than a day"."""
    df = make(["2026-01-01 08:00", "2026-01-01 17:00"])
    assert DateDescriber("when").describe(df) == [
        "The dates in when run from 2026-01-01 08:00 "
        "to 2026-01-01 17:00 (less than a day)."
    ]


def test_midnight_only_hides_the_time():
    """Verify that dates that are all at midnight are shown without any "00:00" time."""
    df = make(["2026-01-01 00:00:00", "2026-01-04 00:00:00"])
    assert "00:00" not in DateDescriber("when").describe(df)[0]


def test_time_zone_aware_column_works():
    """Verify that a time-zone-aware (UTC) date column gives the right day span."""
    values = pd.to_datetime(["2026-01-01", "2026-01-31"]).tz_localize("UTC")
    df = pd.DataFrame({"when": values})
    assert DateDescriber("when").describe(df)[0].endswith("(30 days).")


def test_returns_list_of_strings():
    """Verify that describe returns a list in which every item is a string."""
    result = DateDescriber("when").describe(make(["2026-01-01", "2026-01-05"]))
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """Verify that describing a column that is not in the table raises KeyError."""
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
    """Verify that numeric, text and True/False columns each raise TypeError."""
    with pytest.raises(TypeError):
        DateDescriber("when").describe(df)


def test_repr_comes_from_the_parent():
    """Verify that the repr shows the class name and column, as the parent defines."""
    assert repr(DateDescriber("when")) == "DateDescriber(column='when')"


def test_single_value_with_nat_ignored():
    """Verify that a single valid date alongside NaT reports it as the only date."""
    df = pd.DataFrame({"when": pd.to_datetime(["2026-05-10", pd.NaT])})
    assert DateDescriber("when").describe(df) == [
        "The only date in when is 2026-05-10."
    ]


def test_does_not_mutate_dataframe():
    """Verify that describe leaves the input DataFrame unchanged."""
    from pandas.testing import assert_frame_equal

    df = pd.DataFrame({"when": pd.to_datetime(["2026-01-01", "2026-01-02"])})
    snapshot = df.copy(deep=True)
    DateDescriber("when").describe(df)
    assert_frame_equal(df, snapshot)


def test_whole_days_are_counted_not_rounded():
    """Verify that a span of 1.5 days reads "1 day" because only whole days are counted."""
    df = make(["2026-01-01 00:00", "2026-01-02 12:00"])
    assert DateDescriber("when").describe(df)[0].endswith("(1 day).")


def test_duplicate_column_names_raise_value_error():
    """Verify that a table with two columns of the same name raises ValueError."""
    values = pd.to_datetime(["2026-01-01", "2026-01-02"])
    df = pd.DataFrame({"a": values, "b": values})
    df.columns = ["when", "when"]
    with pytest.raises(ValueError, match="more than one column"):
        DateDescriber("when").describe(df)



@pytest.mark.parametrize(
    "first, last, expected",
    [
        ("2026-01-01", "2026-03-05", "63 days"),
        ("2026-01-01", "2026-01-02", "1 day"),
        ("2026-01-01 00:00", "2026-01-02 12:00", "1 day"),
        ("2026-01-01 09:00", "2026-01-01 17:00", "less than a day"),
        ("2026-01-01", "2026-01-01", "less than a day"),
    ],
)
def test_length_text_counts_whole_days(first, last, expected):
    """Verify that length_text counts whole days and says "less than a day" under 24 hours."""
    assert DateDescriber.length_text(pd.Timestamp(first), pd.Timestamp(last)) == expected

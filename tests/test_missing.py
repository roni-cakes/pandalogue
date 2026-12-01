"""Tests for ``pandalogue.missing.MissingDescriber``."""

import pandas as pd
import pytest

from pandalogue.missing import MissingDescriber


def test_missing_column_raises_key_error() -> None:
    """Raise ``KeyError`` when the requested column is absent from the DataFrame."""
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(KeyError):
        MissingDescriber("b").describe(df)


def test_no_rows() -> None:
    """Report no rows when describing an empty DataFrame column."""
    df = pd.DataFrame({"col": pd.Series([], dtype="object")})
    assert MissingDescriber("col").describe(df) == ["The col column has no rows."]


def test_no_empty_cells() -> None:
    """Report no empty cells when all values are populated."""
    df = pd.DataFrame({"col": ["x", "y", "z"]})
    assert MissingDescriber("col").describe(df) == ["No cells in col are empty."]


def test_all_empty_cells_including_whitespace_and_nan() -> None:
    """Treat None, empty strings, whitespace strings, and NaN as empty cells."""
    df = pd.DataFrame({"col": [None, "", "   ", float("nan")]})
    assert MissingDescriber("col").describe(df) == [
        "Every cell in col is empty (4 of 4)."
    ]


def test_some_empty_cells() -> None:
    """Format partial missingness with pluralized empty cell counts and percentage."""
    df = pd.DataFrame({"col": ["a", "", "b", None]})
    assert MissingDescriber("col").describe(df) == [
        "The col column has 2 empty cells out of 4 (50%)."
    ]


def test_single_empty_cell() -> None:
    """Format a single empty cell using singular grammar."""
    df = pd.DataFrame({"col": ["a", None, "b", "c"]})
    assert MissingDescriber("col").describe(df) == [
        "The col column has 1 empty cell out of 4 (25%)."
    ]


def test_does_not_mutate_dataframe() -> None:
    """Leave the input DataFrame unmodified after describing a column."""
    df = pd.DataFrame({"col": [1, None, 3]})
    snapshot = df.copy(deep=True)
    MissingDescriber("col").describe(df)
    pd.testing.assert_frame_equal(df, snapshot)
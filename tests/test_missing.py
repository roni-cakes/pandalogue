"""Tests for MissingDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.missing import MissingDescriber


def test_is_a_base_describer():
    """Verify that MissingDescriber is an instance of BaseDescriber."""
    assert isinstance(MissingDescriber("grade"), BaseDescriber)


def test_some_empty_cells():
    """Verify that one empty cell is reported with its count, total and percentage."""
    df = pd.DataFrame({"grade": [62, None, 98, 85]})
    assert MissingDescriber("grade").describe(df) == [
        "The grade column has 1 empty cell out of 4 (25%)."
    ]


def test_several_empty_cells_use_plural():
    """Verify that several empty cells are reported with the plural "cells"."""
    df = pd.DataFrame({"grade": [62, None, None, 85, 90, 70]})
    assert MissingDescriber("grade").describe(df) == [
        "The grade column has 2 empty cells out of 6 (33.3%)."
    ]


def test_no_empty_cells():
    """Verify that a column with no empty cells says no cells are empty."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    assert MissingDescriber("grade").describe(df) == ["No cells in grade are empty."]


def test_every_cell_empty():
    """Verify that a column where every cell is empty says so with the count."""
    df = pd.DataFrame({"grade": [None, None, None]})
    assert MissingDescriber("grade").describe(df) == [
        "Every cell in grade is empty (3 of 3)."
    ]


def test_table_with_no_rows():
    """Verify that a column with no rows says it has no rows."""
    df = pd.DataFrame({"grade": []})
    assert MissingDescriber("grade").describe(df) == ["The grade column has no rows."]


def test_works_on_text_columns():
    """Verify that empty cells in a text column are counted."""
    df = pd.DataFrame({"pet": ["cat", None, "dog", "cat"]})
    assert MissingDescriber("pet").describe(df) == [
        "The pet column has 1 empty cell out of 4 (25%)."
    ]


def test_works_on_true_false_columns():
    """Verify that empty cells in a nullable True/False column are counted."""
    df = pd.DataFrame({"passed": pd.array([True, None, False], dtype="boolean")})
    assert MissingDescriber("passed").describe(df) == [
        "The passed column has 1 empty cell out of 3 (33.3%)."
    ]


def test_nan_and_none_both_count():
    """Verify that both NaN and None are counted as empty cells."""
    df = pd.DataFrame({"x": [float("nan"), None, 1.0]})
    assert MissingDescriber("x").describe(df) == [
        "The x column has 2 empty cells out of 3 (66.7%)."
    ]


def test_blank_text_counts_as_empty():
    """Verify that empty and whitespace-only text cells count as empty."""
    df = pd.DataFrame({"note": ["ok", "", "  ", "ok"]})
    assert MissingDescriber("note").describe(df) == [
        "The note column has 2 empty cells out of 4 (50%)."
    ]


def test_tabs_and_new_lines_count_as_blank():
    """Verify that text made only of tabs, new lines and spaces counts as empty."""
    df = pd.DataFrame({"note": ["ok", "\t", "\n ", "ok"]})
    assert "2 empty cells" in MissingDescriber("note").describe(df)[0]


def test_blank_text_and_none_count_together():
    """Verify that blank text and None are added together in the empty-cell count."""
    df = pd.DataFrame({"note": ["ok", "", None, "ok"]})
    assert "2 empty cells" in MissingDescriber("note").describe(df)[0]


def test_every_cell_blank_text():
    """Verify that a column of only blank text says every cell is empty."""
    df = pd.DataFrame({"note": ["", " ", "  "]})
    assert MissingDescriber("note").describe(df) == [
        "Every cell in note is empty (3 of 3)."
    ]


def test_text_with_content_is_not_empty():
    """Verify that text with content, such as "0" or " dog ", is not empty."""
    df = pd.DataFrame({"pet": ["cat", " dog ", "0"]})
    assert MissingDescriber("pet").describe(df) == ["No cells in pet are empty."]


def test_zero_is_not_empty():
    """Verify that numeric zero values are not counted as empty."""
    df = pd.DataFrame({"x": [0, 0.0, 1]})
    assert MissingDescriber("x").describe(df) == ["No cells in x are empty."]


def test_gives_exactly_one_sentence():
    """Verify that describe returns a list holding exactly one string."""
    df = pd.DataFrame({"grade": [1, None]})
    result = MissingDescriber("grade").describe(df)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], str)


def test_missing_column_raises_key_error():
    """Verify that describing a column that is not in the table raises KeyError."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(KeyError):
        MissingDescriber("age").describe(df)


def test_repr_comes_from_the_parent():
    """Verify that the repr shows the class name and column, as the parent defines."""
    assert repr(MissingDescriber("grade")) == "MissingDescriber(column='grade')"


# ---------- tiny shares, pandas text and nullable types ----------


def test_one_empty_cell_in_thousands_is_not_zero_percent():
    """Verify that 1 empty cell out of 2001 is shown as "<0.1%", not "0%"."""
    df = pd.DataFrame({"x": [None] + [1] * 2000})
    assert MissingDescriber("x").describe(df) == [
        "The x column has 1 empty cell out of 2001 (<0.1%)."
    ]


def test_works_on_pandas_string_columns():
    """Verify that missing and blank cells are counted in a pandas "string" column."""
    df = pd.DataFrame({"s": pd.array(["a", None, " ", "b"], dtype="string")})
    assert MissingDescriber("s").describe(df) == [
        "The s column has 2 empty cells out of 4 (50%)."
    ]


def test_works_on_nullable_number_columns():
    """Verify that pd.NA in a nullable Int64 column counts as an empty cell."""
    df = pd.DataFrame({"n": pd.array([1, None, 3], dtype="Int64")})
    assert MissingDescriber("n").describe(df) == [
        "The n column has 1 empty cell out of 3 (33.3%)."
    ]


def test_pd_na_in_an_object_column_counts():
    """Verify that pd.NA stored in a plain object column counts as an empty cell."""
    df = pd.DataFrame({"o": pd.Series(["a", pd.NA], dtype=object)})
    assert MissingDescriber("o").describe(df) == [
        "The o column has 1 empty cell out of 2 (50%)."
    ]


def test_does_not_mutate_dataframe():
    """Verify that describe leaves the input DataFrame unchanged."""
    df = pd.DataFrame({"col": [1, None, 3]})
    snapshot = df.copy(deep=True)
    MissingDescriber("col").describe(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_duplicate_column_names_raise_value_error():
    """Verify that a table with two columns of the same name raises ValueError."""
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
    with pytest.raises(ValueError, match="more than one column"):
        MissingDescriber("x").describe(df)



def test_count_missing_counts_none_nan_and_blank_text():
    """Verify that count_missing counts None, NaN and blank text, and no ordinary value."""
    assert MissingDescriber.count_missing(pd.Series(["a", "", None, "  ", float("nan"), "b"])) == 4


def test_count_missing_needs_no_object_and_matches_describe():
    """Verify that count_missing works on the class and gives the number that describe reports."""
    df = pd.DataFrame({"x": [1, None, 3, None]})
    assert MissingDescriber.count_missing(df["x"]) == 2
    assert MissingDescriber("x").describe(df) == ["The x column has 2 empty cells out of 4 (50%)."]


def test_columns_with_gaps_lists_only_columns_with_empty_cells():
    """Verify that columns_with_gaps returns the names of columns with empty cells, in table order."""
    df = pd.DataFrame({"a": [1, 2], "b": [None, 3], "c": ["x", ""], "d": ["y", "z"]})
    assert MissingDescriber.columns_with_gaps(df) == ["b", "c"]


def test_columns_with_gaps_is_empty_for_a_complete_table():
    """Verify that a table with no empty cells (or no columns) gives an empty list."""
    assert MissingDescriber.columns_with_gaps(pd.DataFrame({"a": [1, 2]})) == []
    assert MissingDescriber.columns_with_gaps(pd.DataFrame()) == []


def test_columns_with_gaps_does_not_change_the_table():
    """Verify that columns_with_gaps leaves the input DataFrame unchanged."""
    df = pd.DataFrame({"a": [1, None], "b": ["", "x"]})
    snapshot = df.copy(deep=True)
    MissingDescriber.columns_with_gaps(df)
    pd.testing.assert_frame_equal(df, snapshot)

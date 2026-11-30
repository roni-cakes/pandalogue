"""Tests for MissingDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.missing import MissingDescriber


def test_is_a_base_describer():
    """Verify that MissingDescriber inherits from BaseDescriber."""
    assert isinstance(MissingDescriber("grade"), BaseDescriber)


def test_some_empty_cells():
    """Verify a single missing cell uses singular 'empty cell' and percentage."""
    df = pd.DataFrame({"grade": [62, None, 98, 85]})
    assert MissingDescriber("grade").describe(df) == [
        "The grade column has 1 empty cell out of 4 (25%)."
    ]


def test_several_empty_cells_use_plural():
    """Verify multiple missing cells use plural 'empty cells' and percentage."""
    df = pd.DataFrame({"grade": [62, None, None, 85, 90, 70]})
    assert MissingDescriber("grade").describe(df) == [
        "The grade column has 2 empty cells out of 6 (33.3%)."
    ]


def test_no_empty_cells():
    """Verify a column with no missing cells reports that none are empty."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    assert MissingDescriber("grade").describe(df) == ["No cells in grade are empty."]


def test_every_cell_empty():
    """Verify a column where every cell is empty reports total count."""
    df = pd.DataFrame({"grade": [None, None, None]})
    assert MissingDescriber("grade").describe(df) == [
        "Every cell in grade is empty (3 of 3)."
    ]


def test_table_with_no_rows():
    """Verify a zero-row DataFrame reports that the column has no rows."""
    df = pd.DataFrame({"grade": []})
    assert MissingDescriber("grade").describe(df) == ["The grade column has no rows."]


def test_works_on_text_columns():
    """Verify missing cells are counted accurately on text columns."""
    df = pd.DataFrame({"pet": ["cat", None, "dog", "cat"]})
    assert MissingDescriber("pet").describe(df) == [
        "The pet column has 1 empty cell out of 4 (25%)."
    ]


def test_works_on_true_false_columns():
    """Verify missing cells are counted accurately on nullable boolean columns."""
    df = pd.DataFrame({"passed": pd.array([True, None, False], dtype="boolean")})
    assert MissingDescriber("passed").describe(df) == [
        "The passed column has 1 empty cell out of 3 (33.3%)."
    ]


def test_nan_and_none_both_count():
    """Verify both float NaN and None are counted as empty cells."""
    df = pd.DataFrame({"x": [float("nan"), None, 1.0]})
    assert MissingDescriber("x").describe(df) == [
        "The x column has 2 empty cells out of 3 (66.7%)."
    ]


def test_blank_text_counts_as_empty():
    """Verify empty strings and spaces are treated as empty cells."""
    df = pd.DataFrame({"note": ["ok", "", "  ", "ok"]})
    assert MissingDescriber("note").describe(df) == [
        "The note column has 2 empty cells out of 4 (50%)."
    ]


def test_tabs_and_new_lines_count_as_blank():
    """Verify tabs and newlines are treated as blank/empty cells."""
    df = pd.DataFrame({"note": ["ok", "\t", "\n ", "ok"]})
    assert "2 empty cells" in MissingDescriber("note").describe(df)[0]


def test_blank_text_and_none_count_together():
    """Verify blank text and None are counted together toward missingness."""
    df = pd.DataFrame({"note": ["ok", "", None, "ok"]})
    assert "2 empty cells" in MissingDescriber("note").describe(df)[0]


def test_every_cell_blank_text():
    """Verify a column of only blank strings reports every cell as empty."""
    df = pd.DataFrame({"note": ["", " ", "  "]})
    assert MissingDescriber("note").describe(df) == [
        "Every cell in note is empty (3 of 3)."
    ]


def test_text_with_content_is_not_empty():
    """Verify non-empty strings (including padded text and '0') are not empty."""
    df = pd.DataFrame({"pet": ["cat", " dog ", "0"]})
    assert MissingDescriber("pet").describe(df) == ["No cells in pet are empty."]


def test_zero_is_not_empty():
    """Verify numeric 0 and 0.0 are not treated as empty cells."""
    df = pd.DataFrame({"x": [0, 0.0, 1]})
    assert MissingDescriber("x").describe(df) == ["No cells in x are empty."]


def test_gives_exactly_one_sentence():
    """Verify MissingDescriber.describe() always returns a single-element list of str."""
    df = pd.DataFrame({"grade": [1, None]})
    result = MissingDescriber("grade").describe(df)
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], str)


def test_missing_column_raises_key_error():
    """Verify describing a column not in the DataFrame raises KeyError."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(KeyError):
        MissingDescriber("age").describe(df)


def test_repr_comes_from_the_parent():
    """Verify repr() formats the class name and target column."""
    assert repr(MissingDescriber("grade")) == "MissingDescriber(column='grade')"


def test_all_empty_cells_including_whitespace_and_nan():
    """Treat None, empty strings, whitespace strings, and NaN as empty cells."""
    df = pd.DataFrame({"col": [None, "", "   ", float("nan")]})
    assert MissingDescriber("col").describe(df) == [
        "Every cell in col is empty (4 of 4)."
    ]


def test_does_not_mutate_dataframe():
    """Leave the input DataFrame unmodified after describing a column."""
    df = pd.DataFrame({"col": [1, None, 3]})
    snapshot = df.copy(deep=True)
    MissingDescriber("col").describe(df)
    pd.testing.assert_frame_equal(df, snapshot)

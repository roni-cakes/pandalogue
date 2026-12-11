"""Tests for NumberDescriber. Run from the project folder with: python -m pytest

NumberDescriber writes the sentences about a number column. These tests check
the normal sentences (average, middle value, lowest and highest), how numbers
are shown (decimals, commas, tiny numbers), empty and infinite values, columns
with one value or all the same value, and the errors for columns that are not
numbers.
"""

import numpy as np
import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.describers import NumberDescriber


def test_is_a_base_describer():
    """Verify that NumberDescriber is an instance of BaseDescriber."""
    assert isinstance(NumberDescriber("grade"), BaseDescriber)


def test_normal_column_gives_two_sentences():
    """Verify that a number column gives an average/middle and a lowest/highest
    sentence."""
    df = pd.DataFrame({"grade": [62, 85, 98]})
    assert NumberDescriber("grade").describe(df) == [
        "The average grade is 81.67, and the middle value is 85.",
        "The lowest grade is 62 and the highest is 98.",
    ]


def test_whole_numbers_have_no_decimals():
    """Verify that an average that is a whole number is shown without decimals."""
    df = pd.DataFrame({"grade": [80, 90]})
    assert NumberDescriber("grade").describe(df)[0] == (
        "The average grade is 85, and the middle value is 85."
    )


def test_one_decimal_is_kept_when_needed():
    """Verify that an average and middle value of 85.5 keep their one decimal."""
    df = pd.DataFrame({"grade": [80, 91]})
    assert NumberDescriber("grade").describe(df)[0] == (
        "The average grade is 85.5, and the middle value is 85.5."
    )


def test_big_numbers_get_commas():
    """Verify that the lowest and highest values are shown with thousands separators."""
    df = pd.DataFrame({"pay": [1000, 2000000]})
    assert NumberDescriber("pay").describe(df)[1] == (
        "The lowest pay is 1,000 and the highest is 2,000,000."
    )


def test_empty_cells_are_ignored():
    """Verify that empty cells are left out of the average and middle value."""
    df = pd.DataFrame({"grade": [60, None, 100]})
    assert NumberDescriber("grade").describe(df)[0] == (
        "The average grade is 80, and the middle value is 80."
    )


def test_all_empty_column():
    """Verify that a column of only empty cells says it has no numbers to describe."""
    df = pd.DataFrame({"grade": [None, None]}, dtype=float)
    assert NumberDescriber("grade").describe(df) == [
        "The grade column has no numbers to describe."
    ]


def test_single_value():
    """Verify that a column with one number says it is the only value."""
    df = pd.DataFrame({"grade": [90]})
    assert NumberDescriber("grade").describe(df) == ["The only value in grade is 90."]


def test_all_values_the_same():
    """Verify that a column of identical numbers says every value is that number."""
    df = pd.DataFrame({"grade": [75, 75, 75]})
    assert NumberDescriber("grade").describe(df) == ["Every value in grade is 75."]


def test_returns_list_of_strings():
    """Verify that describe returns a list in which every item is a string."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    result = NumberDescriber("grade").describe(df)
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """Verify that describing a column that is not in the table raises KeyError."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(KeyError):
        NumberDescriber("age").describe(df)


def test_text_column_raises_type_error():
    """Verify that describing a text column raises TypeError."""
    df = pd.DataFrame({"choice": ["A", "B", "A"]})
    with pytest.raises(TypeError):
        NumberDescriber("choice").describe(df)


def test_true_false_column_raises_type_error():
    """Verify that describing a True/False column raises TypeError."""
    df = pd.DataFrame({"passed": [True, False, True]})
    with pytest.raises(TypeError):
        NumberDescriber("passed").describe(df)


def test_repr_comes_from_the_parent():
    """Verify that the repr shows the class name and column, as the parent defines."""
    assert repr(NumberDescriber("grade")) == "NumberDescriber(column='grade')"


# ---------- the middle value (median) ----------

def test_far_apart_average_and_middle_use_but():
    """Verify that an average far from the middle value is joined with "but"."""
    df = pd.DataFrame({"pay": [100, 105, 110, 100, 1000000, 105, 99]})
    assert NumberDescriber("pay").describe(df)[0] == (
        "The average pay is 142,945.57, but the middle value is 105."
    )


def test_close_average_and_middle_use_and():
    """Verify that an average close to the middle value is joined with "and"."""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    assert NumberDescriber("x").describe(df)[0] == (
        "The average x is 3, and the middle value is 3."
    )


def test_middle_value_is_the_median_for_an_even_count():
    """Verify that the middle value of an even count is the mean of the two centre
    values."""
    df = pd.DataFrame({"x": [1, 2, 3, 100]})
    assert "the middle value is 2.5." in NumberDescriber("x").describe(df)[0]


# ---------- small numbers ----------

def test_small_numbers_are_not_shown_as_zero():
    """Verify that very small numbers keep enough decimals not to look like zero."""
    df = pd.DataFrame({"rate": [0.0001, 0.0003, 0.0002]})
    assert NumberDescriber("rate").describe(df) == [
        "The average rate is 0.0002, and the middle value is 0.0002.",
        "The lowest rate is 0.0001 and the highest is 0.0003.",
    ]


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (0.5, "0.5"),
        (0.125, "0.12"),
        (0.0099999, "0.01"),
        (0.00023456, "0.00023"),
        (-0.0002, "-0.0002"),
        (0.0000099, "0.0000099"),
        (1.2e-9, "1.2e-09"),
        (1234567.891, "1,234,567.89"),
        (-85.0, "-85"),
    ],
)
def test_format_number(value, expected):
    """Verify that _format_number uses 2 decimals with commas, keeps two meaningful
    digits for small numbers, uses scientific form below 0.000001 and drops trailing
    zeros."""
    assert NumberDescriber._format_number(value) == expected


# ---------- infinity ----------

def test_infinite_values_are_left_out_and_mentioned():
    """Verify that an infinite value is left out of the statistics and a note says
    so."""
    df = pd.DataFrame({"x": [1, 2, 3, np.inf]})
    assert NumberDescriber("x").describe(df) == [
        "The average x is 2, and the middle value is 2.",
        "The lowest x is 1 and the highest is 3.",
        "1 infinite value was left out.",
    ]


def test_several_infinite_values_use_plural():
    """Verify that two infinite values (inf and -inf) give the last sentence
    "2 infinite values were left out."."""
    df = pd.DataFrame({"x": [1.0, 2.0, np.inf, -np.inf]})
    assert NumberDescriber("x").describe(df)[-1] == "2 infinite values were left out."


def test_only_infinite_values():
    """Verify that only infinite values give a no-numbers sentence plus the note."""
    df = pd.DataFrame({"x": [np.inf, -np.inf]})
    assert NumberDescriber("x").describe(df) == [
        "The x column has no numbers to describe.",
        "2 infinite values were left out.",
    ]


def test_one_value_left_after_infinity():
    """Verify that one finite value plus infinity gives the only-value sentence and a
    note."""
    df = pd.DataFrame({"x": [7.0, np.inf]})
    assert NumberDescriber("x").describe(df) == [
        "The only value in x is 7.",
        "1 infinite value was left out.",
    ]


def test_infinity_and_empty_cells_together():
    """Verify that empty cells and an infinite value are both left out of the
    average."""
    df = pd.DataFrame({"x": [1.0, None, 3.0, np.inf]})
    assert NumberDescriber("x").describe(df)[0].startswith("The average x is 2,")


def test_no_infinity_note_when_there_is_none():
    """Verify that no sentence mentions infinite values when the column has none."""
    df = pd.DataFrame({"x": [1, 2, 3]})
    assert not any("infinite" in sentence for sentence in NumberDescriber("x").describe(df))


def test_average_just_at_the_but_limit_still_says_and():
    """Verify that an average exactly 10% of the range away from the middle value
    (4.2 vs 4, range 2) still uses "and"."""
    # average 4.2, middle 4, range 2: the gap is exactly 10% of the range
    df = pd.DataFrame({"x": [3, 4, 4, 5, 5]})
    assert NumberDescriber("x").describe(df)[0] == (
        "The average x is 4.2, and the middle value is 4."
    )


# ---------- complex numbers and repeated column names ----------


def test_complex_number_column_raises_type_error():
    """Verify that a complex-number column raises TypeError instead of printing wrong
    values."""
    df = pd.DataFrame({"z": [1 + 2j, 3 + 4j]})
    with pytest.raises(TypeError):
        NumberDescriber("z").describe(df)


def test_duplicate_column_names_raise_value_error():
    """Verify that a table with two columns of the same name raises ValueError."""
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
    with pytest.raises(ValueError, match="more than one column"):
        NumberDescriber("x").describe(df)



@pytest.mark.parametrize(
    "mean, middle, lowest, highest, expected",
    [
        (10, 4, 1, 20, True),      # gap 6 is more than 10% of the range (1.9)
        (5, 4, 1, 20, False),      # gap 1 is less than 1.9
        (4.9, 3, 1, 20, False),    # gap of exactly 10% of the range counts as close
        (4, 4, 1, 20, False),      # same value
        (1, 4, 1, 20, True),       # the average can be below the middle value too
    ],
)
def test_is_far_apart_uses_ten_percent_of_the_range(mean, middle, lowest, highest, expected):
    """Verify that is_far_apart is True only when the gap is more than 10% of the range."""
    assert NumberDescriber.is_far_apart(mean, middle, lowest, highest) is expected


def test_is_far_apart_works_on_the_class_and_on_an_object():
    """Verify that the static helper can be called on the class and on an instance."""
    assert NumberDescriber.is_far_apart(10, 4, 1, 20) is NumberDescriber("x").is_far_apart(10, 4, 1, 20)


def test_is_far_apart_agrees_with_the_but_wording():
    """Verify that describe says "but" exactly when is_far_apart is True."""
    far = pd.DataFrame({"x": [1, 1, 1, 1, 100]})
    close = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    assert " but the middle value" in NumberDescriber("x").describe(far)[0]
    assert " and the middle value" in NumberDescriber("x").describe(close)[0]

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
from pandalogue.number import NumberDescriber


# ---------- the parent class ----------

def test_is_a_base_describer():
    """NumberDescriber is a child of BaseDescriber, so it follows the same plug rules."""
    assert isinstance(NumberDescriber("grade"), BaseDescriber)


# ---------- the normal sentences ----------

def test_normal_column_gives_two_sentences():
    """A normal column gets two sentences: average and middle, then lowest and highest."""
    df = pd.DataFrame({"grade": [62, 85, 98]})
    assert NumberDescriber("grade").describe(df) == [
        "The average grade is 81.67, and the middle value is 85.",
        "The lowest grade is 62 and the highest is 98.",
    ]


def test_whole_numbers_have_no_decimals():
    """A whole-number average is written without decimals (85, not 85.0)."""
    df = pd.DataFrame({"grade": [80, 90]})
    assert NumberDescriber("grade").describe(df)[0] == (
        "The average grade is 85, and the middle value is 85."
    )


def test_one_decimal_is_kept_when_needed():
    """An average such as 85.5 keeps its decimal."""
    df = pd.DataFrame({"grade": [80, 91]})
    assert NumberDescriber("grade").describe(df)[0] == (
        "The average grade is 85.5, and the middle value is 85.5."
    )


def test_big_numbers_get_commas():
    """Big numbers are written with commas, such as 2,000,000."""
    df = pd.DataFrame({"pay": [1000, 2000000]})
    assert NumberDescriber("pay").describe(df)[1] == (
        "The lowest pay is 1,000 and the highest is 2,000,000."
    )


# ---------- empty cells, one value and the same value ----------

def test_empty_cells_are_ignored():
    """Empty cells are left out before the numbers are described."""
    df = pd.DataFrame({"grade": [60, None, 100]})
    assert NumberDescriber("grade").describe(df)[0] == (
        "The average grade is 80, and the middle value is 80."
    )


def test_all_empty_column():
    """A column with no numbers at all gets one sentence saying so."""
    df = pd.DataFrame({"grade": [None, None]}, dtype=float)
    assert NumberDescriber("grade").describe(df) == [
        "The grade column has no numbers to describe."
    ]


def test_single_value():
    """A column holding one value gets its own wording."""
    df = pd.DataFrame({"grade": [90]})
    assert NumberDescriber("grade").describe(df) == ["The only value in grade is 90."]


def test_all_values_the_same():
    """When every value is the same, one sentence says so."""
    df = pd.DataFrame({"grade": [75, 75, 75]})
    assert NumberDescriber("grade").describe(df) == ["Every value in grade is 75."]


# ---------- the return type, errors and repr ----------

def test_returns_list_of_strings():
    """describe() follows the plug rule: it always returns a list of text sentences."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    result = NumberDescriber("grade").describe(df)
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """A column that is not in the table raises KeyError."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(KeyError):
        NumberDescriber("age").describe(df)


def test_text_column_raises_type_error():
    """A text column is not numbers, so it raises TypeError."""
    df = pd.DataFrame({"choice": ["A", "B", "A"]})
    with pytest.raises(TypeError):
        NumberDescriber("choice").describe(df)


def test_true_false_column_raises_type_error():
    """A True/False column is not treated as numbers, so it raises TypeError."""
    df = pd.DataFrame({"passed": [True, False, True]})
    with pytest.raises(TypeError):
        NumberDescriber("passed").describe(df)


def test_repr_comes_from_the_parent():
    """repr is inherited from BaseDescriber and shows the class name and the column."""
    assert repr(NumberDescriber("grade")) == "NumberDescriber(column='grade')"


# ---------- the middle value (median) ----------

def test_far_apart_average_and_middle_use_but():
    """When the average and the middle value are far apart, the sentence says 'but'."""
    df = pd.DataFrame({"pay": [100, 105, 110, 100, 1000000, 105, 99]})
    assert NumberDescriber("pay").describe(df)[0] == (
        "The average pay is 142,945.57, but the middle value is 105."
    )


def test_close_average_and_middle_use_and():
    """When the average and the middle value are close, the sentence says 'and'."""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    assert NumberDescriber("x").describe(df)[0] == (
        "The average x is 3, and the middle value is 3."
    )


def test_middle_value_is_the_median_for_an_even_count():
    """With an even number of values, the middle value is the mean of the two in the middle."""
    df = pd.DataFrame({"x": [1, 2, 3, 100]})
    assert "the middle value is 2.5." in NumberDescriber("x").describe(df)[0]


# ---------- small numbers ----------

def test_small_numbers_are_not_shown_as_zero():
    """Small numbers such as 0.0002 are written as they are, not rounded down to 0."""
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
    """The number formatter gives the expected text for decimals, tiny, negative and big values."""
    assert NumberDescriber._format_number(value) == expected


# ---------- infinite values ----------

def test_infinite_values_are_left_out_and_mentioned():
    """Infinite values are left out of the numbers, and a last sentence says so."""
    df = pd.DataFrame({"x": [1, 2, 3, np.inf]})
    assert NumberDescriber("x").describe(df) == [
        "The average x is 2, and the middle value is 2.",
        "The lowest x is 1 and the highest is 3.",
        "1 infinite value was left out.",
    ]


def test_several_infinite_values_use_plural():
    """More than one infinite value uses 'values were', not 'value was'."""
    df = pd.DataFrame({"x": [1.0, 2.0, np.inf, -np.inf]})
    assert NumberDescriber("x").describe(df)[-1] == "2 infinite values were left out."


def test_only_infinite_values():
    """A column with only infinite values has no numbers left, and says so."""
    df = pd.DataFrame({"x": [np.inf, -np.inf]})
    assert NumberDescriber("x").describe(df) == [
        "The x column has no numbers to describe.",
        "2 infinite values were left out.",
    ]


def test_one_value_left_after_infinity():
    """If one real value is left after removing infinity, it gets the single-value wording."""
    df = pd.DataFrame({"x": [7.0, np.inf]})
    assert NumberDescriber("x").describe(df) == [
        "The only value in x is 7.",
        "1 infinite value was left out.",
    ]


def test_infinity_and_empty_cells_together():
    """Infinite values and empty cells can both be left out at the same time."""
    df = pd.DataFrame({"x": [1.0, None, 3.0, np.inf]})
    assert NumberDescriber("x").describe(df)[0].startswith("The average x is 2,")


def test_no_infinity_note_when_there_is_none():
    """No note about infinite values is written when there are none."""
    df = pd.DataFrame({"x": [1, 2, 3]})
    assert not any("infinite" in sentence for sentence in NumberDescriber("x").describe(df))


def test_average_just_at_the_but_limit_still_says_and():
    """When the gap between average and middle is exactly 10% of the range, it still says 'and'."""
    # average 4.2, middle 4, range 2: the gap is exactly 10% of the range
    df = pd.DataFrame({"x": [3, 4, 4, 5, 5]})
    assert NumberDescriber("x").describe(df)[0] == (
        "The average x is 4.2, and the middle value is 4."
    )

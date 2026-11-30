"""Tests for CategoryDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.category import CategoryDescriber


def test_is_a_base_describer():
    """Verify that ``CategoryDescriber`` inherits from ``BaseDescriber``."""
    assert isinstance(CategoryDescriber("pet"), BaseDescriber)


def test_normal_column_gives_two_sentences():
    """Produce a summary sentence and a percentage breakdown for a standard column."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat", "bird"]})
    assert CategoryDescriber("pet").describe(df) == [
        "The most common pet is cat, with 2 of 4 answers (50%).",
        "Here is how the answers split: cat 50%, bird 25% and dog 25%.",
    ]


def test_shares_are_listed_from_biggest_to_smallest():
    """Order the percentage breakdown from highest frequency to lowest."""
    df = pd.DataFrame({"pet": ["dog"] + ["cat"] * 3 + ["bird"] * 2})
    assert CategoryDescriber("pet").describe(df)[1] == (
        "Here is how the answers split: cat 50%, bird 33.3% and dog 16.7%."
    )


def test_tie_for_first_names_every_winner():
    """Name every tied top category when multiple answers share the highest count."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat", "dog", "bird"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet answers are cat and dog, each with 2 of 5 answers (40%)."
    )


def test_ties_do_not_depend_on_row_order():
    """Keep tie formatting deterministic regardless of row order in the DataFrame."""
    first = pd.DataFrame({"pet": ["dog", "cat", "dog", "cat"]})
    second = pd.DataFrame({"pet": ["cat", "dog", "cat", "dog"]})
    assert CategoryDescriber("pet").describe(first) == CategoryDescriber(
        "pet"
    ).describe(second)


def test_empty_cells_are_ignored():
    """Exclude missing values from total answer counts and share calculations."""
    df = pd.DataFrame({"pet": ["cat", None, "cat", "dog"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet is cat, with 2 of 3 answers (66.7%)."
    )


def test_all_empty_column():
    """Report when a column contains only missing values."""
    df = pd.DataFrame({"pet": [None, None]}, dtype=object)
    assert CategoryDescriber("pet").describe(df) == [
        "The pet column has no answers to describe."
    ]


def test_single_value():
    """Report when the column contains only one valid answer."""
    df = pd.DataFrame({"pet": ["cat"]})
    assert CategoryDescriber("pet").describe(df) == ["The only answer in pet is cat."]


def test_all_values_the_same():
    """Report when every valid answer in the column is identical."""
    df = pd.DataFrame({"pet": ["cat", "cat", "cat"]})
    assert CategoryDescriber("pet").describe(df) == ["Every answer in pet is cat."]


def test_all_values_different():
    """Report when every valid answer in the column is unique."""
    df = pd.DataFrame({"name": ["Ana", "Ben", "Cara"]})
    assert CategoryDescriber("name").describe(df) == [
        "All 3 answers in name are different from each other."
    ]


def test_long_lists_are_shortened():
    """Truncate the breakdown sentence with a trailing count when too many categories exist."""
    letters = list("ABCDEFGH")
    df = pd.DataFrame({"x": letters + ["A"]})  # A appears twice, 7 others once
    shares = CategoryDescriber("x").describe(df)[1]
    assert shares.endswith("and 3 more.")
    assert shares.startswith("Here is how the answers split: A 22.2%, B 11.1%")


def test_true_false_column_is_allowed():
    """Allow boolean columns and describe ``True`` and ``False`` counts."""
    df = pd.DataFrame({"passed": [True, True, False]})
    assert CategoryDescriber("passed").describe(df) == [
        "The most common passed is True, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: True 66.7% and False 33.3%.",
    ]


def test_category_dtype_is_allowed():
    """Support ``pandas`` ``category`` dtype Series cleanly."""
    df = pd.DataFrame({"size": pd.Series(["S", "M", "M"], dtype="category")})
    assert CategoryDescriber("size").describe(df)[0] == (
        "The most common size is M, with 2 of 3 answers (66.7%)."
    )


def test_returns_list_of_strings():
    """Return a ``list`` containing only ``str`` sentences."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat"]})
    result = CategoryDescriber("pet").describe(df)
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """Raise ``KeyError`` when the requested column is absent from the DataFrame."""
    df = pd.DataFrame({"pet": ["cat"]})
    with pytest.raises(KeyError):
        CategoryDescriber("age").describe(df)


def test_number_column_raises_type_error():
    """Raise ``TypeError`` when describing a numeric column."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(TypeError):
        CategoryDescriber("grade").describe(df)


def test_repr_comes_from_the_parent():
    """Inherit the standard ``__repr__`` format from ``BaseDescriber``."""
    assert repr(CategoryDescriber("pet")) == "CategoryDescriber(column='pet')"


def test_different_kinds_are_not_equal():
    """Treat different describer subclasses on the same column as unequal."""
    from pandalogue.missing import MissingDescriber

    assert CategoryDescriber("pet") != MissingDescriber("pet")


def test_blank_text_is_ignored():
    """Ignore empty and whitespace-only strings when counting answers."""
    df = pd.DataFrame({"note": ["ok", "", "  ", "ok", "no"]})
    assert CategoryDescriber("note").describe(df) == [
        "The most common note is ok, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: ok 66.7% and no 33.3%.",
    ]


def test_column_of_only_blank_text_has_no_answers():
    """Report no answers when a column contains only empty or whitespace strings."""
    df = pd.DataFrame({"note": ["", " ", "   "]})
    assert CategoryDescriber("note").describe(df) == [
        "The note column has no answers to describe."
    ]

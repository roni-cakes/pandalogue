"""Tests for ``pandalogue.category.CategoryDescriber``."""
"""Tests for CategoryDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.category import CategoryDescriber


def test_missing_column_raises_key_error() -> None:
    """Raise ``KeyError`` when the requested column is absent from the DataFrame."""
    df = pd.DataFrame({"color": ["red", "blue"]})
    desc = CategoryDescriber("missing_col")
    with pytest.raises(KeyError):
        desc.describe(df)
def test_is_a_base_describer():
    """Verify that CategoryDescriber inherits from BaseDescriber."""
    assert isinstance(CategoryDescriber("pet"), BaseDescriber)


def test_numeric_column_raises_type_error() -> None:
    """Raise ``TypeError`` when describing a numeric column."""
    df = pd.DataFrame({"score": [10, 20, 30]})
    desc = CategoryDescriber("score")
    with pytest.raises(TypeError):
        desc.describe(df)
def test_normal_column_gives_two_sentences():
    """Verify a standard choice column produces a top-answer and breakdown sentence."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat", "bird"]})
    assert CategoryDescriber("pet").describe(df) == [
        "The most common pet is cat, with 2 of 4 answers (50%).",
        "Here is how the answers split: cat 50%, bird 25% and dog 25%.",
    ]


def test_boolean_column_is_allowed() -> None:
    """Allow boolean columns and report boolean values in the summary."""
    df = pd.DataFrame({"passed": [True, False, True]})
    desc = CategoryDescriber("passed")
    sentences = desc.describe(df)
    assert len(sentences) == 2
    assert "True" in sentences[0]
def test_shares_are_listed_from_biggest_to_smallest():
    """Verify answer shares in the breakdown are ordered from largest to smallest."""
    df = pd.DataFrame({"pet": ["dog"] + ["cat"] * 3 + ["bird"] * 2})
    assert CategoryDescriber("pet").describe(df)[1] == (
        "Here is how the answers split: cat 50%, bird 33.3% and dog 16.7%."
    )


def test_categorical_column_is_supported() -> None:
    """Describe ``pandas.Categorical`` columns cleanly."""
    cat = pd.Categorical(
        ["high", "low", "high", "medium"],
        categories=["low", "medium", "high"],
        ordered=True,
     ) 
def test_tie_for_first_names_every_winner():
    """Verify a tie for the highest count lists every tied answer in the first sentence."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat", "dog", "bird"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet answers are cat and dog, each with 2 of 5 answers (40%)."
    )
    df = pd.DataFrame({"priority": cat})
    sentences = CategoryDescriber("priority").describe(df)
    assert len(sentences) == 2
    assert "high" in sentences[0]


def test_no_answers_and_empty_strings_ignored() -> None:
    """Treat missing values, empty strings, and whitespace-only strings as no answers."""
    df = pd.DataFrame({"city": [None, "", "   ", float("nan")]})
    desc = CategoryDescriber("city")
    assert desc.describe(df) == ["The city column has no answers to describe."]
def test_ties_do_not_depend_on_row_order():
    """Verify tied results stay consistent regardless of row ordering."""
    first = pd.DataFrame({"pet": ["dog", "cat", "dog", "cat"]})
    second = pd.DataFrame({"pet": ["cat", "dog", "cat", "dog"]})
    assert CategoryDescriber("pet").describe(first) == CategoryDescriber(
        "pet"
    ).describe(second)


def test_empty_cells_are_ignored():
    """Verify None values are excluded from answer counts and percentages."""
    df = pd.DataFrame({"pet": ["cat", None, "cat", "dog"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet is cat, with 2 of 3 answers (66.7%)."
    )


def test_one_answer_and_all_same() -> None:
    """Distinguish a single non-empty answer from multiple identical answers."""
    df_one = pd.DataFrame({"role": ["admin", None]})
    assert CategoryDescriber("role").describe(df_one) == [
        "The only answer in role is admin."
    ]
def test_all_empty_column():
    """Verify a column containing only empty cells reports no answers to describe."""
    df = pd.DataFrame({"pet": [None, None]}, dtype=object)
    assert CategoryDescriber("pet").describe(df) == [
        "The pet column has no answers to describe."
    ]

    df_same = pd.DataFrame({"role": ["user", "user", ""]})
    assert CategoryDescriber("role").describe(df_same) == [
        "Every answer in role is user."

    ]
def test_single_value():
    """Verify a single non-empty value reports that it is the only answer."""
    df = pd.DataFrame({"pet": ["cat"]})
    assert CategoryDescriber("pet").describe(df) == ["The only answer in pet is cat."]


def test_all_values_the_same():
    """Verify repeated identical answers report that every answer matches."""
    df = pd.DataFrame({"pet": ["cat", "cat", "cat"]})
    assert CategoryDescriber("pet").describe(df) == ["Every answer in pet is cat."]


def test_all_values_different():
    """Verify unique non-repeating answers report that all answers differ."""
    df = pd.DataFrame({"name": ["Ana", "Ben", "Cara"]})
    assert CategoryDescriber("name").describe(df) == [
        "All 3 answers in name are different from each other."
    ]


def test_all_different() -> None:
    """Report when every valid answer in the column is unique."""
    df = pd.DataFrame({"code": ["A", "B", "C"]})
    assert CategoryDescriber("code").describe(df) == [
        "All 3 answers in code are different from each other."
    ]
def test_long_lists_are_shortened():
    """Verify breakdowns exceeding MAX_SHOWN truncate remaining entries with a count."""
    letters = list("ABCDEFGH")
    df = pd.DataFrame({"x": letters + ["A"]})  # A appears twice, 7 others once
    shares = CategoryDescriber("x").describe(df)[1]
    assert shares.endswith("and 3 more.")
    assert shares.startswith("Here is how the answers split: A 22.2%, B 11.1%")


def test_true_false_column_is_allowed():
    """Verify boolean columns are supported by CategoryDescriber."""
    df = pd.DataFrame({"passed": [True, True, False]})
    assert CategoryDescriber("passed").describe(df) == [
        "The most common passed is True, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: True 66.7% and False 33.3%.",
    ]


def test_tie_for_first_alphabetical() -> None:
    """Format two-way ties in alphabetical order."""
    df = pd.DataFrame({"fruit": ["pear", "apple", "pear", "apple", "banana"]})
    sentences = CategoryDescriber("fruit").describe(df)
    assert (
        sentences[0]
        == "The most common fruit answers are apple and pear, each with 2 of 5 answers (40%)."
    )
def test_category_dtype_is_allowed():
    """Verify pandas categorical dtypes are supported by CategoryDescriber."""
    df = pd.DataFrame({"size": pd.Series(["S", "M", "M"], dtype="category")})
    assert CategoryDescriber("size").describe(df)[0] == (
        "The most common size is M, with 2 of 3 answers (66.7%)."
    )


def test_three_way_tie_for_first() -> None:
    """Format three-way ties using Oxford-comma style in alphabetical order."""
    df = pd.DataFrame(
        {"pet": ["dog", "cat", "bird", "dog", "cat", "bird", "fish"]}
    )
    sentences = CategoryDescriber("pet").describe(df)
    assert (
        sentences[0]
        == "The most common pet answers are bird, cat, and dog, each with 2 of 7 answers (29%)."
    )
def test_returns_list_of_strings():
    """Verify describe() always returns a list containing only strings."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat"]})
    result = CategoryDescriber("pet").describe(df)
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """Verify describing a column not present in the DataFrame raises KeyError."""
    df = pd.DataFrame({"pet": ["cat"]})
    with pytest.raises(KeyError):
        CategoryDescriber("age").describe(df)


def test_number_column_raises_type_error():
    """Verify numeric columns raise TypeError in CategoryDescriber."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(TypeError):
        CategoryDescriber("grade").describe(df)


def test_repr_comes_from_the_parent():
    """Verify repr() formats the class name and target column."""
    assert repr(CategoryDescriber("pet")) == "CategoryDescriber(column='pet')"


def test_different_kinds_are_not_equal():
    """Verify describers of different classes are not considered equal."""
    from pandalogue.missing import MissingDescriber

    assert CategoryDescriber("pet") != MissingDescriber("pet")


def test_blank_text_is_ignored():
    """Verify empty strings and whitespace-only strings are treated as empty."""
    df = pd.DataFrame({"note": ["ok", "", "  ", "ok", "no"]})
    assert CategoryDescriber("note").describe(df) == [
        "The most common note is ok, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: ok 66.7% and no 33.3%.",
    ]


def test_max_shown_truncates_with_more() -> None:
    """Truncate remaining categories beyond the display cap with a trailing count."""
    df = pd.DataFrame({"tag": ["t1", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]})
    sentences = CategoryDescriber("tag").describe(df)
    assert len(sentences) == 2
    assert "and 2 more." in sentences[1]
def test_column_of_only_blank_text_has_no_answers():
    """Verify a column made solely of blank strings reports no answers to describe."""
    df = pd.DataFrame({"note": ["", " ", "   "]})
    assert CategoryDescriber("note").describe(df) == [
        "The note column has no answers to describe."
    ]


def test_empty_dataframe_has_no_answers():
    """Verify an empty DataFrame reports no answers to describe."""
    df = pd.DataFrame({"pet": pd.Series([], dtype=object)})
    assert CategoryDescriber("pet").describe(df) == [
        "The pet column has no answers to describe."
    ]


def test_nan_and_pd_na_are_ignored():
    """Verify both float NaN and pandas NA values are ignored as empty."""
    df = pd.DataFrame({"pet": ["cat", float("nan"), pd.NA, "cat", "dog"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet is cat, with 2 of 3 answers (66.7%)."
    )


def test_custom_non_default_index() -> None:
    """Produce consistent results on DataFrames with custom or non-contiguous indexes."""
    df = pd.DataFrame(
        {"region": ["north", "south", "north", "east"]},
        index=["row_10", "row_20", "row_30", "row_40"],
    )
    sentences = CategoryDescriber("region").describe(df)
    assert len(sentences) == 2
    assert "north" in sentences[0]
    
def test_ties_in_breakdown_are_alphabetical():
    """Verify tied counts are ordered alphabetically in both summary and breakdown."""
    df = pd.DataFrame({"pet": ["zebra", "cat", "apple", "dog"]})
    assert CategoryDescriber("pet").describe(df) == [
        "All 4 answers in pet are different from each other."
    ]
    df_tied = pd.DataFrame({"pet": ["zebra", "apple", "zebra", "apple", "cat"]})
    assert CategoryDescriber("pet").describe(df_tied)[1] == (
        "Here is how the answers split: apple 40%, zebra 40% and cat 20%."
    )
    sentences = CategoryDescriber("region").describe(df)
    assert len(sentences) == 2
    assert "north" in sentences[0]
    assert "4 answers" in sentences[0]


def test_does_not_mutate_dataframe() -> None:
    """Leave the input DataFrame unmodified after describing a column."""
    df = pd.DataFrame({"dept": ["hr", "it", "hr"]})
    snapshot = df.copy(deep=True)
    CategoryDescriber("dept").describe(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_truncation_at_max_shown_boundary():
    """Verify truncation behaves properly right above MAX_SHOWN (5)."""
    # MAX_SHOWN is 5: 6 unique answers ("A" has 2, "B"-"F" have 1 each) -> "and 1 more."
    df = pd.DataFrame({"x": ["A", "B", "C", "D", "E", "F", "A"]})
    result = CategoryDescriber("x").describe(df)
    assert len(result) == 2
    assert result[1].endswith("and 1 more.")
    assert result[1].startswith("Here is how the answers split: A 28.6%, B 14.3%")
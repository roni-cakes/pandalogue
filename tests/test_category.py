"""Tests for ``pandalogue.category.CategoryDescriber``."""
"""M"""
import pandas as pd
import pytest

from pandalogue.category import CategoryDescriber


def test_missing_column_raises_key_error() -> None:
    """Raise ``KeyError`` when the requested column is absent from the DataFrame."""
    df = pd.DataFrame({"color": ["red", "blue"]})
    desc = CategoryDescriber("missing_col")
    with pytest.raises(KeyError):
        desc.describe(df)


def test_numeric_column_raises_type_error() -> None:
    """Raise ``TypeError`` when describing a numeric column."""
    df = pd.DataFrame({"score": [10, 20, 30]})
    desc = CategoryDescriber("score")
    with pytest.raises(TypeError):
        desc.describe(df)


def test_boolean_column_is_allowed() -> None:
    """Allow boolean columns and report boolean values in the summary."""
    df = pd.DataFrame({"passed": [True, False, True]})
    desc = CategoryDescriber("passed")
    sentences = desc.describe(df)
    assert len(sentences) == 2
    assert "True" in sentences[0]


def test_categorical_column_is_supported() -> None:
    """Describe ``pandas.Categorical`` columns cleanly."""
    cat = pd.Categorical(
        ["high", "low", "high", "medium"],
        categories=["low", "medium", "high"],
        ordered=True,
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


def test_one_answer_and_all_same() -> None:
    """Distinguish a single non-empty answer from multiple identical answers."""
    df_one = pd.DataFrame({"role": ["admin", None]})
    assert CategoryDescriber("role").describe(df_one) == [
        "The only answer in role is admin."
    ]

    df_same = pd.DataFrame({"role": ["user", "user", ""]})
    assert CategoryDescriber("role").describe(df_same) == [
        "Every answer in role is user."
    ]


def test_all_different() -> None:
    """Report when every valid answer in the column is unique."""
    df = pd.DataFrame({"code": ["A", "B", "C"]})
    assert CategoryDescriber("code").describe(df) == [
        "All 3 answers in code are different from each other."
    ]


def test_tie_for_first_alphabetical() -> None:
    """Format two-way ties in alphabetical order."""
    df = pd.DataFrame({"fruit": ["pear", "apple", "pear", "apple", "banana"]})
    sentences = CategoryDescriber("fruit").describe(df)
    assert (
        sentences[0]
        == "The most common fruit answers are apple and pear, each with 2 of 5 answers (40%)."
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


def test_max_shown_truncates_with_more() -> None:
    """Truncate remaining categories beyond the display cap with a trailing count."""
    df = pd.DataFrame({"tag": ["t1", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]})
    sentences = CategoryDescriber("tag").describe(df)
    assert len(sentences) == 2
    assert "and 2 more." in sentences[1]


def test_custom_non_default_index() -> None:
    """Produce consistent results on DataFrames with custom or non-contiguous indexes."""
    df = pd.DataFrame(
        {"region": ["north", "south", "north", "east"]},
        index=["row_10", "row_20", "row_30", "row_40"],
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
"""Tests for CategoryDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.describers import CategoryDescriber


def test_is_a_base_describer():
    """Verify that CategoryDescriber is an instance of BaseDescriber."""
    assert isinstance(CategoryDescriber("pet"), BaseDescriber)


def test_normal_column_gives_two_sentences():
    """Verify that a normal column gives a most-common sentence and a shares
    sentence."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat", "bird"]})
    assert CategoryDescriber("pet").describe(df) == [
        "The most common pet is cat, with 2 of 4 answers (50%).",
        "Here is how the answers split: cat 50%, bird 25% and dog 25%.",
    ]


def test_shares_are_listed_from_biggest_to_smallest():
    """Verify that the shares sentence lists answers from biggest share to smallest."""
    df = pd.DataFrame({"pet": ["dog"] + ["cat"] * 3 + ["bird"] * 2})
    assert CategoryDescriber("pet").describe(df)[1] == (
        "Here is how the answers split: cat 50%, bird 33.3% and dog 16.7%."
    )


def test_tie_for_first_names_every_winner():
    """Verify that a tie for most common names every tied answer in sentence one."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat", "dog", "bird"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet answers are cat and dog, each with 2 of 5 answers (40%)."
    )


def test_ties_do_not_depend_on_row_order():
    """Verify that tied answers give the same sentences whatever the row order is."""
    first = pd.DataFrame({"pet": ["dog", "cat", "dog", "cat"]})
    second = pd.DataFrame({"pet": ["cat", "dog", "cat", "dog"]})
    assert CategoryDescriber("pet").describe(first) == CategoryDescriber(
        "pet"
    ).describe(second)


def test_empty_cells_are_ignored():
    """Verify that empty cells are left out of the answer count and the percentages."""
    df = pd.DataFrame({"pet": ["cat", None, "cat", "dog"]})
    assert CategoryDescriber("pet").describe(df)[0] == (
        "The most common pet is cat, with 2 of 3 answers (66.7%)."
    )


def test_all_empty_column():
    """Verify that a column of only empty cells says it has no answers to describe."""
    df = pd.DataFrame({"pet": [None, None]}, dtype=object)
    assert CategoryDescriber("pet").describe(df) == [
        "The pet column has no answers to describe."
    ]


def test_single_value():
    """Verify that a column with one answer says it is the only answer."""
    df = pd.DataFrame({"pet": ["cat"]})
    assert CategoryDescriber("pet").describe(df) == ["The only answer in pet is cat."]


def test_all_values_the_same():
    """Verify that a column of identical answers says every answer is that value."""
    df = pd.DataFrame({"pet": ["cat", "cat", "cat"]})
    assert CategoryDescriber("pet").describe(df) == ["Every answer in pet is cat."]


def test_all_values_different():
    """Verify that a column of all different answers says so, with the count."""
    df = pd.DataFrame({"name": ["Ana", "Ben", "Cara"]})
    assert CategoryDescriber("name").describe(df) == [
        "All 3 answers in name are different from each other."
    ]


def test_long_lists_are_shortened():
    """Verify that a shares list of 8 answers is cut short after five and ends with
    'and 3 more.'."""
    letters = list("ABCDEFGH")
    df = pd.DataFrame({"x": letters + ["A"]})  # A appears twice, 7 others once
    shares = CategoryDescriber("x").describe(df)[1]
    assert shares.endswith("and 3 more.")
    assert shares.startswith("Here is how the answers split: A 22.2%, B 11.1%")


def test_true_false_column_is_allowed():
    """Verify that a True/False column is described like any other category column."""
    df = pd.DataFrame({"passed": [True, True, False]})
    assert CategoryDescriber("passed").describe(df) == [
        "The most common passed is True, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: True 66.7% and False 33.3%.",
    ]


def test_category_dtype_is_allowed():
    """Verify that a pandas category dtype column is accepted and gives the usual
    most-common sentence."""
    df = pd.DataFrame({"size": pd.Series(["S", "M", "M"], dtype="category")})
    assert CategoryDescriber("size").describe(df)[0] == (
        "The most common size is M, with 2 of 3 answers (66.7%)."
    )


def test_returns_list_of_strings():
    """Verify that describe returns a list in which every item is a string."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat"]})
    result = CategoryDescriber("pet").describe(df)
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


def test_missing_column_raises_key_error():
    """Verify that describing a column that is not in the table raises KeyError."""
    df = pd.DataFrame({"pet": ["cat"]})
    with pytest.raises(KeyError):
        CategoryDescriber("age").describe(df)


def test_number_column_raises_type_error():
    """Verify that describing a numeric column raises TypeError."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(TypeError):
        CategoryDescriber("grade").describe(df)


def test_repr_comes_from_the_parent():
    """Verify that the repr shows the class name and column, as the parent defines."""
    assert repr(CategoryDescriber("pet")) == "CategoryDescriber(column='pet')"


def test_different_kinds_are_not_equal():
    """Verify that a CategoryDescriber does not equal a MissingDescriber on one
    column."""
    from pandalogue.missing import MissingDescriber

    assert CategoryDescriber("pet") != MissingDescriber("pet")


# ---------- blank text is empty ----------

def test_blank_text_is_ignored():
    """Verify that empty and whitespace-only text answers are left out of the counts."""
    df = pd.DataFrame({"note": ["ok", "", "  ", "ok", "no"]})
    assert CategoryDescriber("note").describe(df) == [
        "The most common note is ok, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: ok 66.7% and no 33.3%.",
    ]


def test_column_of_only_blank_text_has_no_answers():
    """Verify that a column of only blank text says it has no answers to describe."""
    df = pd.DataFrame({"note": ["", " ", "   "]})
    assert CategoryDescriber("note").describe(df) == [
        "The note column has no answers to describe."
    ]


# ---------- categories that no cell uses ----------


def test_unused_categories_are_not_answers():
    """Verify that a category no cell uses is ignored, so one used answer is "every
    answer"."""
    df = pd.DataFrame({"c": pd.Categorical(["a", "a"], categories=["a", "b"])})
    assert CategoryDescriber("c").describe(df) == ["Every answer in c is a."]


def test_unused_categories_are_left_out_of_the_shares():
    """Verify that a category with a count of 0 is not listed in the shares sentence."""
    df = pd.DataFrame(
        {"c": pd.Categorical(["a", "a", "b"], categories=["a", "b", "z"])}
    )
    assert CategoryDescriber("c").describe(df) == [
        "The most common c is a, with 2 of 3 answers (66.7%).",
        "Here is how the answers split: a 66.7% and b 33.3%.",
    ]


def test_only_unused_categories_means_no_answers():
    """Verify that a category column whose cells are all empty says it has no
    answers."""
    df = pd.DataFrame({"c": pd.Categorical([None, None], categories=["a", "b"])})
    assert CategoryDescriber("c").describe(df) == [
        "The c column has no answers to describe."
    ]


def test_tiny_share_is_not_shown_as_zero_percent():
    """Verify that an answer given once in 2001 shows as "<0.1%", not "0%"."""
    df = pd.DataFrame({"c": ["a"] * 2000 + ["b"]})
    assert CategoryDescriber("c").describe(df)[1] == (
        "Here is how the answers split: a >99.9% and b <0.1%."
    )


def test_duplicate_column_names_raise_value_error():
    """Verify that a table with two columns of the same name raises ValueError."""
    df = pd.DataFrame([["x", "y"], ["z", "w"]], columns=["c", "c"])
    with pytest.raises(ValueError, match="more than one column"):
        CategoryDescriber("c").describe(df)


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


def test_ties_in_breakdown_are_alphabetical():
    """Verify tied counts are ordered alphabetically in both summary and breakdown."""
    df = pd.DataFrame({"pet": ["zebra", "apple", "zebra", "apple", "cat"]})
    first, second = CategoryDescriber("pet").describe(df)
    assert first == (
        "The most common pet answers are apple and zebra, each with 2 of 5 answers (40%)."
    )
    assert second == "Here is how the answers split: apple 40%, zebra 40% and cat 20%."


def test_all_answers_different_gives_one_sentence_whatever_the_order():
    """Verify that four different answers give the single 'all different' sentence."""
    df = pd.DataFrame({"pet": ["zebra", "cat", "apple", "dog"]})
    assert CategoryDescriber("pet").describe(df) == [
        "All 4 answers in pet are different from each other."
    ]


def test_truncation_at_max_shown_boundary():
    """Verify truncation behaves properly right above MAX_SHOWN (5)."""
    # MAX_SHOWN is 5: 6 unique answers ("A" has 2, "B"-"F" have 1 each) -> "and 1 more."
    df = pd.DataFrame({"x": ["A", "B", "C", "D", "E", "F", "A"]})
    result = CategoryDescriber("x").describe(df)
    assert len(result) == 2
    assert result[1].endswith("and 1 more.")
    assert result[1].startswith("Here is how the answers split: A 28.6%, B 14.3%")

def test_rank_answers_puts_the_biggest_group_first_then_alphabetical():
    """Verify that rank_answers sorts by count (largest first), then alphabetically."""
    answers = pd.Series(["b", "a", "b", "c", "a", "b"])
    assert CategoryDescriber.rank_answers(answers) == [("b", 3), ("a", 2), ("c", 1)]


def test_rank_answers_leaves_out_unused_categories():
    """Verify that a category that no cell uses is not counted as an answer."""
    answers = pd.Series(pd.Categorical(["x", "x"], categories=["x", "y"]))
    assert CategoryDescriber.rank_answers(answers) == [("x", 2)]


def test_rank_answers_of_an_empty_column_is_empty():
    """Verify that a column with no answers gives an empty list."""
    assert CategoryDescriber.rank_answers(pd.Series([], dtype=object)) == []
    

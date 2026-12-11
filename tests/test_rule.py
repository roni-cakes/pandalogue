"""Tests for RuleDescriber. Run from the project folder with: python -m pytest

RuleDescriber is the optional describer where the USER decides what counts as
good or bad. These tests check the three kinds of rule, the counting wording,
empty and infinite values, the errors, the checks on mixed-up settings, the
read-only properties, the special methods (repr, ==, hash), and the errors
for complex-number columns and for tables with repeated column names.
"""

import numpy as np
import pandas as pd
import pytest

from pandalogue.base import BaseDescriber
from pandalogue.describers import NumberDescriber
from pandalogue.rule import RuleDescriber


@pytest.fixture
def waits():
    """A column of 10 wait times in hours: 1, 2, 4, 5, 1, 2, 1, 2, 1, 2."""
    return pd.DataFrame({"wait_hours": [1, 2, 4, 5, 1, 2, 1, 2, 1, 2]})


def test_is_a_base_describer():
    """Verify that RuleDescriber is an instance of BaseDescriber."""
    assert isinstance(RuleDescriber("x", bad_above=3), BaseDescriber)


# ---------- the three kinds of rule ----------

def test_bad_above(waits):
    """Verify that bad_above counts the values above the cutoff and calls them bad."""
    assert RuleDescriber("wait_hours", bad_above=3).describe(waits) == [
        "2 of 10 values in wait_hours (20%) are above 3, which you set as bad."
    ]


def test_bad_below(waits):
    """Verify that bad_below counts the values below the cutoff and calls them bad."""
    assert RuleDescriber("wait_hours", bad_below=2).describe(waits) == [
        "4 of 10 values in wait_hours (40%) are below 2, which you set as bad."
    ]


def test_good_above(waits):
    """Verify that good_above counts the values above the cutoff and calls them good."""
    assert RuleDescriber("wait_hours", good_above=3).describe(waits) == [
        "2 of 10 values in wait_hours (20%) are above 3, which you set as good."
    ]


def test_good_below(waits):
    """Verify that good_below counts the values below the cutoff and calls them good."""
    assert RuleDescriber("wait_hours", good_below=2).describe(waits) == [
        "4 of 10 values in wait_hours (40%) are below 2, which you set as good."
    ]


def test_good_between_includes_both_ends(waits):
    """Verify that good_between counts values from the low end up to and including the high end."""
    assert RuleDescriber("wait_hours", good_between=(1, 2)).describe(waits) == [
        "8 of 10 values in wait_hours (80%) are between 1 and 2, which you set as good."
    ]


def test_good_between_accepts_a_list():
    """Verify that a list such as [1, 2] works for good_between and is stored as a tuple."""
    rule = RuleDescriber("wait_hours", good_between=[1, 2])
    assert rule.good_between == (1, 2)


def test_above_and_below_do_not_include_the_cutoff():
    """Verify that a value equal to the cutoff counts as neither above nor below it."""
    df = pd.DataFrame({"x": [1, 3, 3, 5]})
    assert RuleDescriber("x", bad_above=3).describe(df)[0].startswith("1 of 4")
    assert RuleDescriber("x", bad_below=3).describe(df)[0].startswith("1 of 4")


def test_both_bad_cutoffs_name_both_sides():
    """Verify that bad_below and bad_above together say 'below L or above U'."""
    df = pd.DataFrame({"x": [0, 1, 5, 9, 10]})
    assert RuleDescriber("x", bad_below=1, bad_above=9).describe(df) == [
        "2 of 5 values in x (40%) are below 1 or above 9, which you set as bad."
    ]


def test_both_good_cutoffs_name_both_sides():
    """Verify that good_below and good_above together say 'below L or above U'."""
    df = pd.DataFrame({"x": [0, 1, 5, 9, 10]})
    assert RuleDescriber("x", good_below=1, good_above=9).describe(df) == [
        "2 of 5 values in x (40%) are below 1 or above 9, which you set as good."
    ]


def test_bad_sentence_comes_before_good_sentence(waits):
    """Verify that with both kinds of rule the bad sentence is written first."""
    sentences = RuleDescriber("wait_hours", good_below=2, bad_above=3).describe(waits)
    assert sentences == [
        "2 of 10 values in wait_hours (20%) are above 3, which you set as bad.",
        "4 of 10 values in wait_hours (40%) are below 2, which you set as good.",
    ]


def test_good_and_bad_rules_that_touch_at_one_number_are_allowed():
    """Verify that a good range ending at 3 and 'bad above 3' share no value, so they are allowed."""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    rule = RuleDescriber("x", bad_above=3, good_between=(1, 3))
    assert len(rule.describe(df)) == 2


# ---------- counting: nothing, everything, one ----------

def test_nothing_breaks_the_rule(waits):
    """Verify that when no value matches the sentence starts with 'None of the'."""
    assert RuleDescriber("wait_hours", bad_above=10).describe(waits) == [
        "None of the 10 values in wait_hours are above 10, which you set as bad."
    ]


def test_everything_breaks_the_rule(waits):
    """Verify that when every value matches the sentence starts with 'All'."""
    assert RuleDescriber("wait_hours", bad_above=0).describe(waits) == [
        "All 10 values in wait_hours are above 0, which you set as bad."
    ]


def test_exactly_one_value_uses_singular_verb():
    """Verify that one matching value out of several uses 'is', not 'are'."""
    df = pd.DataFrame({"x": [1, 2, 9]})
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "1 of 3 values in x (33.3%) is above 5, which you set as bad."
    ]


def test_a_column_with_one_value_that_breaks_the_rule():
    """Verify that a one-value column that breaks the rule gets the 'The only value' wording."""
    df = pd.DataFrame({"x": [9]})
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "The only value in x is above 5, which you set as bad."
    ]


def test_a_column_with_one_value_that_passes():
    """Verify that a one-value column that passes the rule says 'is not'."""
    df = pd.DataFrame({"x": [1]})
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "The only value in x is not above 5, which you set as bad."
    ]


def test_decimals_in_cutoffs_and_values():
    """Verify that decimal values work and a cutoff of 28.0 is shown as 28."""
    df = pd.DataFrame({"temp": [27.5, 28.5, 30.1, 22.0]})
    assert RuleDescriber("temp", good_between=(20, 28.0)).describe(df) == [
        "2 of 4 values in temp (50%) are between 20 and 28, which you set as good."
    ]


def test_small_cutoffs_are_not_shown_as_zero():
    """Verify that a cutoff of 0.0002 is written as 0.0002, not rounded to 0."""
    df = pd.DataFrame({"rate": [0.0001, 0.0003, 0.0005]})
    assert RuleDescriber("rate", bad_above=0.0002).describe(df) == [
        "2 of 3 values in rate (66.7%) are above 0.0002, which you set as bad."
    ]


# ---------- empty cells, infinity, no numbers ----------

def test_empty_cells_are_ignored():
    """Verify that empty cells are not counted in the total."""
    df = pd.DataFrame({"x": [1.0, None, 9.0, None, 2.0]})
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "1 of 3 values in x (33.3%) is above 5, which you set as bad."
    ]


def test_infinite_values_are_left_out_and_mentioned():
    """Verify that infinite values are not counted and a last sentence says they were left out."""
    df = pd.DataFrame({"x": [1.0, 9.0, np.inf]})
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "1 of 2 values in x (50%) is above 5, which you set as bad.",
        "1 infinite value was left out.",
    ]


def test_column_with_no_numbers():
    """Verify that an all-empty column gets one sentence saying there is nothing to check."""
    df = pd.DataFrame({"x": [None, None]}, dtype=float)
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "The x column has no numbers to check against your rules."
    ]


def test_only_infinite_values():
    """Verify that a column with only infinite values says it has no numbers, plus the note."""
    df = pd.DataFrame({"x": [np.inf, -np.inf]})
    assert RuleDescriber("x", bad_above=5).describe(df) == [
        "The x column has no numbers to check against your rules.",
        "2 infinite values were left out.",
    ]


def test_whole_number_columns_with_empty_cells_work():
    """Verify that a nullable Int64 column with an empty cell is handled."""
    df = pd.DataFrame({"x": pd.array([1, None, 9], dtype="Int64")})
    assert RuleDescriber("x", bad_above=5).describe(df)[0].startswith("1 of 2")


def test_the_table_is_not_changed(waits):
    """Verify that describe leaves the input DataFrame unchanged."""
    before = waits.copy()
    RuleDescriber("wait_hours", bad_above=3).describe(waits)
    pd.testing.assert_frame_equal(waits, before)


# ---------- errors when describing ----------

def test_missing_column_raises_key_error(waits):
    """Verify that a column that is not in the table raises KeyError."""
    with pytest.raises(KeyError):
        RuleDescriber("age", bad_above=3).describe(waits)


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"x": ["a", "b"]}),
        pd.DataFrame({"x": [True, False]}),
        pd.DataFrame({"x": pd.to_datetime(["2026-01-01", "2026-01-02"])}),
    ],
)
def test_non_number_column_raises_type_error(df):
    """Verify that text, True/False and date columns each raise TypeError."""
    with pytest.raises(TypeError):
        RuleDescriber("x", bad_above=3).describe(df)


def test_returns_list_of_strings(waits):
    """Verify that describe returns a list in which every item is a string."""
    result = RuleDescriber("wait_hours", bad_above=3, good_below=2).describe(waits)
    assert isinstance(result, list)
    assert all(isinstance(sentence, str) for sentence in result)


# ---------- the wording always says the user set the rule ----------

def test_every_rule_sentence_says_you_set_it(waits):
    """Verify that every sentence contains 'which you set as', so the judgment is clearly the user's."""
    rules = [
        dict(bad_above=3),
        dict(bad_below=2),
        dict(good_above=3),
        dict(good_below=2),
        dict(good_between=(1, 2)),
        dict(bad_above=10),
        dict(bad_above=0),
    ]
    for settings in rules:
        for sentence in RuleDescriber("wait_hours", **settings).describe(waits):
            assert "which you set as" in sentence


def test_never_says_anything_about_causes(waits):
    """Verify that a rule sentence never claims that one thing causes another."""
    text = " ".join(RuleDescriber("wait_hours", bad_above=3).describe(waits)).lower()
    assert "cause" not in text


# ---------- bad settings ----------

def test_no_rule_at_all_is_rejected():
    """Verify that creating a RuleDescriber with no rule raises ValueError."""
    with pytest.raises(ValueError):
        RuleDescriber("x")


@pytest.mark.parametrize("name", ["bad_above", "bad_below", "good_above", "good_below"])
@pytest.mark.parametrize(
    "bad_value",
    ["3", True, False, float("nan"), float("inf"), float("-inf"), [3]],
)
def test_cutoff_must_be_a_finite_number(name, bad_value):
    """Verify that text, True/False, nan, infinity and lists are rejected as cutoffs with ValueError."""
    with pytest.raises(ValueError):
        RuleDescriber("x", **{name: bad_value})


@pytest.mark.parametrize(
    "bad_pair",
    [
        (1,),
        (1, 2, 3),
        "ab",
        5,
        (5, 1),
        (3, 3),
        ("a", 2),
        (1, True),
        (1, float("inf")),
        (float("-inf"), 2),
    ],
)
def test_good_between_must_be_a_proper_pair(bad_pair):
    """Verify that good_between needs two finite numbers with the low one smaller than the high one."""
    with pytest.raises(ValueError):
        RuleDescriber("x", good_between=bad_pair)


def test_lower_cutoff_above_the_upper_one_is_rejected():
    """Verify that a lower cutoff above the upper cutoff raises ValueError."""
    with pytest.raises(ValueError):
        RuleDescriber("x", bad_above=2, bad_below=5)
    with pytest.raises(ValueError):
        RuleDescriber("x", good_above=2, good_below=5)


def test_equal_lower_and_upper_cutoffs_are_allowed():
    """Verify that the same number for both cutoffs is allowed (only that exact value passes)."""
    rule = RuleDescriber("x", bad_above=3, bad_below=3)
    assert rule.settings == {"bad_above": 3, "bad_below": 3}


def test_good_between_cannot_be_mixed_with_good_above_or_below():
    """Verify that good_between mixed with good_above or good_below raises ValueError."""
    with pytest.raises(ValueError):
        RuleDescriber("x", good_between=(1, 2), good_above=5)
    with pytest.raises(ValueError):
        RuleDescriber("x", good_between=(1, 2), good_below=0)


@pytest.mark.parametrize(
    "settings",
    [
        dict(bad_above=3, good_above=2),
        dict(bad_above=3, good_between=(2, 4)),
        dict(bad_below=3, good_below=4),
        dict(bad_below=3, good_between=(1, 5)),
        dict(bad_above=3, bad_below=1, good_above=0, good_below=10),
    ],
)
def test_a_value_that_is_both_good_and_bad_is_rejected(settings):
    """Verify that good and bad rules that overlap raise ValueError."""
    with pytest.raises(ValueError):
        RuleDescriber("x", **settings)


def test_good_and_bad_that_do_not_overlap_are_allowed():
    """Verify that good and bad rules that share no value are accepted."""
    RuleDescriber("x", bad_above=3, good_between=(1, 3))
    RuleDescriber("x", bad_above=3, good_below=2)
    RuleDescriber("x", bad_below=1, bad_above=9, good_between=(4, 6))


@pytest.mark.parametrize("bad_column", ["", "   ", None])
def test_empty_column_name_is_rejected(bad_column):
    """Verify that an empty, blank or missing column name raises ValueError."""
    with pytest.raises(ValueError):
        RuleDescriber(bad_column, bad_above=3)


# ---------- encapsulation ----------

def test_settings_are_read_only():
    """Verify that assigning to any rule property or to settings raises AttributeError."""
    rule = RuleDescriber("x", bad_above=3)
    for name in ("bad_above", "bad_below", "good_above", "good_below", "good_between", "settings"):
        with pytest.raises(AttributeError):
            setattr(rule, name, 1)


def test_unset_rules_read_as_none():
    """Verify that a rule that was not given reads as None."""
    rule = RuleDescriber("x", bad_above=3)
    assert rule.bad_above == 3
    assert rule.bad_below is None
    assert rule.good_above is None
    assert rule.good_below is None
    assert rule.good_between is None


def test_settings_lists_only_what_was_set_in_a_fixed_order():
    """Verify that settings lists only the rules that were set, in a fixed order."""
    rule = RuleDescriber("x", good_between=(1, 2), bad_below=0, bad_above=9)
    assert list(rule.settings) == ["bad_above", "bad_below", "good_between"]


def test_settings_gives_a_new_dict_each_time():
    """Verify that changing the dict returned by settings does not change the object."""
    rule = RuleDescriber("x", bad_above=3)
    rule.settings["bad_above"] = 99
    assert rule.bad_above == 3


def test_good_between_is_stored_as_an_immutable_tuple():
    """Verify that good_between is stored as a tuple copy, so editing the original list changes nothing."""
    pair = [1, 2]
    rule = RuleDescriber("x", good_between=pair)
    pair[0] = 99
    assert rule.good_between == (1, 2)
    assert isinstance(rule.good_between, tuple)


# ---------- dunder methods ----------

def test_repr_shows_only_the_rules_that_were_set():
    """Verify that repr shows the column and only the rules that were given."""
    assert repr(RuleDescriber("wait_hours", bad_above=3)) == (
        "RuleDescriber(column='wait_hours', bad_above=3)"
    )
    assert repr(RuleDescriber("g", good_between=(20, 28), bad_above=30)) == (
        "RuleDescriber(column='g', bad_above=30, good_between=(20, 28))"
    )


def test_equal_when_same_column_and_same_rules():
    """Verify that equality needs the same column and the same rules (3 and 3.0 match)."""
    assert RuleDescriber("x", bad_above=3) == RuleDescriber("x", bad_above=3)
    assert RuleDescriber("x", bad_above=3) == RuleDescriber("x", bad_above=3.0)
    assert RuleDescriber("x", bad_above=3) != RuleDescriber("x", bad_above=4)
    assert RuleDescriber("x", bad_above=3) != RuleDescriber("y", bad_above=3)
    assert RuleDescriber("x", bad_above=3) != RuleDescriber("x", bad_below=3)


def test_not_equal_to_other_kinds():
    """Verify that a RuleDescriber does not equal a NumberDescriber on the same column."""
    assert RuleDescriber("x", bad_above=3) != NumberDescriber("x")


def test_works_in_a_set():
    """Verify that equal describers count once in a set, because hash matches equality."""
    rules = {
        RuleDescriber("x", bad_above=3),
        RuleDescriber("x", bad_above=3),
        RuleDescriber("x", bad_above=4),
    }
    assert len(rules) == 2

def test_complex_number_column_raises_type_error():
    """Verify that a complex-number column raises TypeError."""
    df = pd.DataFrame({"z": [1 + 2j, 3 + 4j]})
    with pytest.raises(TypeError):
        RuleDescriber("z", bad_above=3).describe(df)


def test_duplicate_column_names_raise_value_error():
    """Verify that a table with two columns of the same name raises ValueError."""
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
    with pytest.raises(ValueError, match="more than one column"):
        RuleDescriber("x", bad_above=3).describe(df)

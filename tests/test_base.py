"""Tests for BaseDescriber. Run from the project folder with: python -m pytest"""

import pandas as pd
import pytest

from pandalogue.base import BaseDescriber


class DemoDescriber(BaseDescriber):
    """A tiny child class used only for testing."""

    def describe(self, df):
        """Return a fixed sentence after checking the column exists."""
        self._check_column(df)
        return ["demo sentence"]


class OtherDescriber(DemoDescriber):
    """A different kind of describer, to test equality."""


def test_cannot_create_base_describer_directly():
    """Verify that creating BaseDescriber directly raises TypeError."""
    with pytest.raises(TypeError):
        BaseDescriber("grade")


def test_child_can_be_created_and_describes():
    """Verify that a child class can be created and describe returns its sentence."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    assert DemoDescriber("grade").describe(df) == ["demo sentence"]


def test_column_property_returns_name():
    """Verify that the column property returns the name given at creation."""
    assert DemoDescriber("grade").column == "grade"


def test_column_is_read_only():
    """Verify that assigning to column raises AttributeError."""
    describer = DemoDescriber("grade")
    with pytest.raises(AttributeError):
        describer.column = "age"


@pytest.mark.parametrize("bad_name", [None, "", "   "])
def test_empty_column_name_is_rejected(bad_name):
    """Verify that None, empty and blank column names raise ValueError."""
    with pytest.raises(ValueError):
        DemoDescriber(bad_name)


def test_missing_column_gives_clear_error():
    """Verify that describing a frame without the named column raises KeyError."""
    df = pd.DataFrame({"grade": [1, 2, 3]})
    with pytest.raises(KeyError):
        DemoDescriber("age").describe(df)


def test_repr_shows_class_and_column():
    """Verify that repr is DemoDescriber(column='grade') for a demo describer."""
    assert repr(DemoDescriber("grade")) == "DemoDescriber(column='grade')"


def test_equal_when_same_kind_and_same_column():
    """Verify that describers of the same class and column are equal."""
    assert DemoDescriber("grade") == DemoDescriber("grade")


def test_not_equal_when_column_differs():
    """Verify that describers of the same class with different columns are not equal."""
    assert DemoDescriber("grade") != DemoDescriber("age")


def test_not_equal_when_kind_differs():
    """Verify that describers of different classes on one column are not equal."""
    assert DemoDescriber("grade") != OtherDescriber("grade")


def test_not_equal_to_other_types():
    """Verify that a describer does not equal a plain string."""
    assert DemoDescriber("grade") != "grade"


def test_equal_describers_work_in_a_set():
    """Verify that equal describers collapse to one entry in a set."""
    assert len({DemoDescriber("grade"), DemoDescriber("grade")}) == 1


def test_duplicate_column_names_raise_value_error():
    """Verify that a table with two columns of the describer's name raises
    ValueError."""
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["grade", "grade"])
    with pytest.raises(ValueError, match="more than one column"):
        DemoDescriber("grade").describe(df)

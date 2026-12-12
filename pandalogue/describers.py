"""The column describers: NumberDescriber, CategoryDescriber and DateDescriber.

Each class looks at ONE column of a table and writes short plain-English
sentences about it. They live together in this module because they are small
and work the same way: every one is a child of ``BaseDescriber`` and
overrides ``describe(df)`` to return a list of sentences.

- ``NumberDescriber``: the average, the middle value (the median), the lowest
  value and the highest value of a number column.
- ``CategoryDescriber``: the most common answer and how the answers are shared
  out, for a column of choices.
- ``DateDescriber``: where a date column starts, where it ends, and how many
  whole days that is.

Empty cells are ignored by all three, because counting them is the job of
``MissingDescriber`` (see ``missing.py``). Each class also offers one small
``@staticmethod`` that does a single step of its work, so the step can be used
and tested on its own.
"""

import numpy as np
from pandas.api.types import is_datetime64_any_dtype

from .base import BaseDescriber
from .utils import (
    count_text,
    drop_empty,
    format_number,
    format_percent,
    infinite_note,
    is_real_number_dtype,
    join_with_and,
)


class NumberDescriber(BaseDescriber):
    """Describe a column of numbers in short sentences.

    It reports the average (with the middle value, the median), the lowest
    value, and the highest value. Empty cells are ignored here; counting them
    is the job of ``MissingDescriber``. Infinite values (``inf``) cannot be
    averaged, so they are left out and mentioned in a last sentence.

    The first sentence says "but" when the average and the middle value are
    far apart (a few huge or tiny values are pulling the average), and "and"
    when they are close. "Far apart" means more than 10% of the range
    (highest minus lowest); see ``is_far_apart``.

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"grade": [62, 85, 98]})
        >>> NumberDescriber("grade").describe(df)
        ['The average grade is 81.67, and the middle value is 85.', 'The lowest grade is 62 and the highest is 98.']
    """

    def describe(self, df):
        """Write sentences about the number column.

        Args:
            df (pandas.DataFrame): The table that holds the column.

        Returns:
            list[str]: One to three sentences about the column.

        Raises:
            KeyError: If the column is not in the table.
            ValueError: If the table has two columns with this name.
            TypeError: If the column does not hold numbers (True/False and
                complex-number columns do not count).
        """
        self._check_column(df)
        values = df[self._column]
        if not is_real_number_dtype(values):
            raise TypeError(f"Column '{self._column}' does not hold numbers.")

        values = values.dropna()
        name = self._column

        infinite = np.isinf(values.astype(float).to_numpy())
        infinite_count = int(infinite.sum())
        values = values[~infinite]
        notes = []
        if infinite_count:
            notes.append(infinite_note(infinite_count))

        if values.empty:
            return [f"The {name} column has no numbers to describe."] + notes
        if len(values) == 1:
            return [f"The only value in {name} is {self._format_number(values.iloc[0])}."] + notes

        lowest = values.min()
        highest = values.max()
        if lowest == highest:
            return [f"Every value in {name} is {self._format_number(lowest)}."] + notes

        mean = float(values.mean())
        middle = float(values.median())
        joiner = "but" if self.is_far_apart(mean, middle, lowest, highest) else "and"

        return [
            f"The average {name} is {self._format_number(mean)}, "
            f"{joiner} the middle value is {self._format_number(middle)}.",
            f"The lowest {name} is {self._format_number(lowest)} "
            f"and the highest is {self._format_number(highest)}.",
        ] + notes

    @staticmethod
    def is_far_apart(mean, middle, lowest, highest):
        """Tell whether the average and the middle value are far apart.

        This is the rule behind "but" versus "and" in the first sentence: they
        are far apart when they differ by more than 10% of the range (the
        highest value minus the lowest value). The comparison is rounded to
        9 decimals so that a gap of exactly 10% counts as close.

        Args:
            mean (float): The average.
            middle (float): The middle value (the median).
            lowest (float): The lowest value.
            highest (float): The highest value.

        Returns:
            bool: True if the gap is more than 10% of the range.

        Example:
            >>> NumberDescriber.is_far_apart(10, 4, 1, 20)
            True
            >>> NumberDescriber.is_far_apart(5, 4, 1, 20)
            False
        """
        return round(abs(mean - middle) - 0.1 * float(highest - lowest), 9) > 0

    @staticmethod
    def _format_number(value):
        """Turn a number into friendly text, such as 85 instead of 85.0.

        This is a thin wrapper kept so ``NumberDescriber`` has its own
        formatting hook (it appears in the class design); the work is done by
        ``utils.format_number``, the same function every other describer uses.

        Args:
            value (float): The number to show.

        Returns:
            str: The number as text: commas for thousands, at most two
            decimals, small numbers keep their first two meaningful digits,
            and numbers below 0.000001 use scientific form.
        """
        return format_number(value)

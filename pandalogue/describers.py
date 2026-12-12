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


class CategoryDescriber(BaseDescriber):
    """Describe a column of choices (text, categories, or True/False).

    It reports the most common answer and how the answers are shared out.
    If every answer is different (such as names), it says so instead.
    Empty cells (including blank text) are ignored here. Counting them is the job of
    ``MissingDescriber``.

    Attributes:
        MAX_SHOWN (int): The most answers named in one sentence. Extra ones
            are summed up as "and N more", so long columns stay readable.

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"pet": ["cat", "dog", "cat", "bird"]})
        >>> CategoryDescriber("pet").describe(df)
        ['The most common pet is cat, with 2 of 4 answers (50%).', 'Here is how the answers split: cat 50%, bird 25% and dog 25%.']
    """

    MAX_SHOWN = 5

    def describe(self, df):
        """Write sentences about the choice column.

        Args:
            df (pandas.DataFrame): The table that holds the column.

        Returns:
            list[str]: One to two sentences about the column.

        Raises:
            KeyError: If the column is not in the table.
            ValueError: If the table has two columns with this name.
            TypeError: If the column holds numbers (use ``NumberDescriber``).
        """
        self._check_column(df)
        values = df[self._column]
        name = self._column
        if is_real_number_dtype(values):
            raise TypeError(
                f"Column '{name}' holds numbers, not choices. "
                "Use NumberDescriber instead."
            )

        values = drop_empty(values)
        if values.empty:
            return [f"The {name} column has no answers to describe."]

        total = len(values)
        groups = self.rank_answers(values)

        if total == 1:
            return [f"The only answer in {name} is {groups[0][0]}."]
        if len(groups) == 1:
            return [f"Every answer in {name} is {groups[0][0]}."]

        top_count = groups[0][1]
        if top_count == 1:
            return [f"All {total} answers in {name} are different from each other."]
        winners = [label for label, count in groups if count == top_count]
        share = f"{top_count} of {total} answers ({format_percent(top_count, total)})"
        if len(winners) == 1:
            first = f"The most common {name} is {winners[0]}, with {share}."
        else:
            names = join_with_and(winners, limit=self.MAX_SHOWN)
            first = f"The most common {name} answers are {names}, each with {share}."

        parts = [
            f"{label} {format_percent(count, total)}" for label, count in groups
        ]
        second = (
            "Here is how the answers split: "
            f"{join_with_and(parts, limit=self.MAX_SHOWN)}."
        )
        return [first, second]

    @staticmethod
    def rank_answers(values):
        """Count each answer and put the biggest group first.

        Groups with the same count are put in alphabetical order. Categories
        that no cell uses (a count of 0) are not answers, so they are left out.
        Empty cells are not removed here: pass a column that has already been
        cleaned (``utils.drop_empty``).

        Args:
            values (pandas.Series): The answers to count.

        Returns:
            list[tuple]: ``(answer, count)`` pairs, biggest group first.

        Example:
            >>> import pandas as pd
            >>> CategoryDescriber.rank_answers(pd.Series(["b", "a", "b", "c"]))
            [('b', 2), ('a', 1), ('c', 1)]
        """
        return sorted(
            ((label, count) for label, count in values.value_counts().items() if count > 0),
            key=lambda pair: (-pair[1], str(pair[0])),
        )


  class DateDescriber(BaseDescriber):
    """Describe a column of dates by the stretch of time it covers.

    It says where the dates start, where they end, and how many whole days
    that is (a stretch of 1.5 days reads "1 day", and a stretch inside one day
    reads "less than a day"). Empty cells (``NaT``) are ignored here; counting
    them is the job of ``MissingDescriber``. Times of day are shown only when
    the column has some that are not midnight. Time-zone-aware columns work
    too.

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"when": pd.to_datetime(["2026-01-01", "2026-03-05"])})
        >>> DateDescriber("when").describe(df)
        ['The dates in when run from 2026-01-01 to 2026-03-05 (63 days).']
    """

    def describe(self, df):
        """Write a sentence about the date column.

        Args:
            df (pandas.DataFrame): The table that holds the column.

        Returns:
            list[str]: Exactly one sentence.

        Raises:
            KeyError: If the column is not in the table.
            ValueError: If the table has two columns with this name.
            TypeError: If the column does not hold dates (text that merely
                looks like a date is not a date column).
        """
        self._check_column(df)
        values = df[self._column]
        name = self._column
        if not is_datetime64_any_dtype(values):
            raise TypeError(f"Column '{name}' does not hold dates.")

        values = values.dropna()
        if values.empty:
            return [f"The {name} column has no dates to describe."]

        pattern = "%Y-%m-%d"
        if (values != values.dt.normalize()).any():
            pattern = "%Y-%m-%d %H:%M"
        first = values.min()
        last = values.max()

        if len(values) == 1:
            return [f"The only date in {name} is {first.strftime(pattern)}."]
        if first == last:
            return [f"Every date in {name} is {first.strftime(pattern)}."]

        length = self.length_text(first, last)
        return [
            f"The dates in {name} run from {first.strftime(pattern)} "
            f"to {last.strftime(pattern)} ({length})."
        ]

    @staticmethod
    def length_text(first, last):
        """Write how long the stretch between two dates is, in whole days.

        Args:
            first (pandas.Timestamp): The earlier date.
            last (pandas.Timestamp): The later date.

        Returns:
            str: ``"1 day"``, ``"63 days"`` and so on, or ``"less than a
            day"`` when the two dates are less than 24 hours apart. Part of a
            day is not counted, so 1.5 days reads ``"1 day"``.

        Example:
            >>> import pandas as pd
            >>> DateDescriber.length_text(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-03-05"))
            '63 days'
            >>> DateDescriber.length_text(pd.Timestamp("2026-01-01 09:00"), pd.Timestamp("2026-01-01 17:00"))
            'less than a day'
        """
        days = (last - first).days
        return count_text(days, "day") if days >= 1 else "less than a day"

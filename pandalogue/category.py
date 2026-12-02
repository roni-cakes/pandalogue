"""CategoryDescriber: writes plain-English sentences for a choice column."""

from .base import BaseDescriber
from .utils import drop_empty, format_percent, is_real_number_dtype, join_with_and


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
        # Biggest group first; equal groups are put in alphabetical order.
        # Categories that no cell uses (count 0) are not answers, so they are left out.
        groups = sorted(
            ((label, count) for label, count in values.value_counts().items() if count > 0),
            key=lambda pair: (-pair[1], str(pair[0])),
        )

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


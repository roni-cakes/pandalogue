"""Describer for category, text, and boolean columns."""

from collections import Counter
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .base import BaseDescriber
from .interfaces import ICategoryDescriber
from .utils import count_text, empty_mask, format_number, format_percent


def _join_items(items: list[str]) -> str:
    """Join strings naturally with commas and 'and'."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


class CategoryDescriber(BaseDescriber, ICategoryDescriber):
    """Describes text, category, and True/False columns (not numbers)."""

    MAX_SHOWN = 5

    def describe(self, df: pd.DataFrame) -> list[str]:
        """Generate a summary of non-empty categorical or boolean values.

        Args:
            df: Input DataFrame containing the target column.

        Returns:
            A list of human-readable sentences describing frequencies and splits.

        Raises:
            KeyError: If the configured column is not present in ``df``.
            TypeError: If the column holds non-boolean numeric values.
        """
        self._check_column(df)

        series = df[self.column]

        # True/False is allowed; other numeric types (int/float/etc.) are not.
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            raise TypeError(f"Column {self.column!r} holds numbers, not categories.")

        non_empty_values = [str(value) for value in series[~empty_mask(series)]]
        non_empty_total = len(non_empty_values)

        if non_empty_total == 0:
            return [f"The {self.column} column has no answers to describe."]

        counts = Counter(non_empty_values)
        # Sort by count descending, then alphabetically ascending for ties.
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))

        distinct_count = len(ordered)
        if distinct_count == 1:
            only_value, _ = ordered[0]
            if non_empty_total == 1:
                return [f"The only answer in {self.column} is {only_value}."]
            return [f"Every answer in {self.column} is {only_value}."]

        total_fmt = format_number(non_empty_total)
        if distinct_count == non_empty_total:
            answer_phrase = count_text(non_empty_total, "answer", "answers")
            return [f"All {total_fmt} {answer_phrase} in {self.column} are different from each other."]

        top_count = ordered[0][1]
        top_tied = [value for value, count in ordered if count == top_count]
        pct_top = format_percent(top_count, non_empty_total)
        top_count_fmt = format_number(top_count)
        answer_phrase = count_text(non_empty_total, "answer", "answers")

        if len(top_tied) >= 2:
            tied_list = _join_items(top_tied)
            first = (
                f"The most common {self.column} answers are {tied_list}, "
                f"each with {top_count_fmt} of {total_fmt} {answer_phrase} ({pct_top})."
            )
        else:
            top_value = ordered[0][0]
            first = (
                f"The most common {self.column} is {top_value}, "
                f"with {top_count_fmt} of {total_fmt} {answer_phrase} ({pct_top})."
            )

        shown = ordered[: self.MAX_SHOWN]
        remaining = distinct_count - len(shown)
        parts = [f"{value} {format_percent(count, non_empty_total)}" for value, count in shown]

        if remaining > 0:
            remaining_phrase = count_text(remaining, "more", "more")
            split_text = ", ".join(parts) + f", and {format_number(remaining)} {remaining_phrase}"
        else:
            split_text = _join_items(parts)

        second = f"Here is how the answers split: {split_text}."
        return [first, second]
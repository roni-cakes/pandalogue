"""Describer for missing/empty cells in any column."""

import pandas as pd

from .base import BaseDescriber
from .utils import count_text, empty_mask, format_number, format_percent


class MissingDescriber(BaseDescriber):
    """Counts empty cells in a column without raising TypeError."""

    def describe(self, df: pd.DataFrame) -> list[str]:
        """Generate a human-readable summary of empty values in the target column.

        Args:
            df: Input DataFrame containing the target column.

        Returns:
            A single-item list describing the count and share of empty cells.

        Raises:
            KeyError: If the configured column is not present in ``df``.
        """
        self._check_column(df)

        series = df[self.column]
        total = len(series)

        if total == 0:
            return [f"The {self.column} column has no rows."]

        empty_count = int(empty_mask(series).sum())
        total_fmt = format_number(total)
        k_fmt = format_number(empty_count)

        if empty_count == 0:
            return [f"No cells in {self.column} are empty."]

        if empty_count == total:
            return [f"Every cell in {self.column} is empty ({k_fmt} of {k_fmt})."]

        pct = format_percent(empty_count, total)
        empty_phrase = count_text(empty_count, "empty cell", "empty cells")
        return [f"The {self.column} column has {empty_phrase} out of {total_fmt} ({pct})."]
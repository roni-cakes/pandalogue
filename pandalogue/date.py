"""DateDescriber: writes a plain-English sentence for a date column."""

from pandas.api.types import is_datetime64_any_dtype

from .base import BaseDescriber
from .utils import count_text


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

        days = (last - first).days
        length = count_text(days, "day") if days >= 1 else "less than a day"
        return [
            f"The dates in {name} run from {first.strftime(pattern)} "
            f"to {last.strftime(pattern)} ({length})."
        ]

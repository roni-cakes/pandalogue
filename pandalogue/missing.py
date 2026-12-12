"""MissingDescriber: writes a plain-English sentence about empty cells."""

from .base import BaseDescriber
from .utils import count_empty, count_text, format_percent


class MissingDescriber(BaseDescriber):
    """Describe how many cells in a column are empty.

    It works on any kind of column. A cell is empty when it is missing
    (``None``, ``NaN``, ``NaT``) or when it is blank text (``""`` or only
    spaces). The rule is shared with the other describers through
    ``utils.empty_mask``.

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"grade": [62, None, 98, 85]})
        >>> MissingDescriber("grade").describe(df)
        ['The grade column has 1 empty cell out of 4 (25%).']
    """

    def describe(self, df):
        """Write one sentence about the empty cells in the column.

        Args:
            df (pandas.DataFrame): The table that holds the column.

        Returns:
            list[str]: Exactly one sentence.

        Raises:
            KeyError: If the column is not in the table.
            ValueError: If the table has two columns with this name.
        """
        self._check_column(df)
        name = self._column
        total = len(df)
        if total == 0:
            return [f"The {name} column has no rows."]

        missing = self.count_missing(df[name])
        if missing == 0:
            return [f"No cells in {name} are empty."]
        if missing == total:
            return [f"Every cell in {name} is empty ({missing} of {total})."]

        return [
            f"The {name} column has {count_text(missing, 'empty cell')} "
            f"out of {total} ({format_percent(missing, total)})."
        ]

    @staticmethod
    def count_missing(series):
        """Count the empty cells in one column.

        A cell is empty when it is missing (``None``, ``NaN``, ``NaT``) or is
        blank text (``""`` or only spaces). It is the same rule every
        describer uses (``utils.count_empty``).

        Args:
            series (pandas.Series): The column to check.

        Returns:
            int: How many cells are empty.

        Example:
            >>> import pandas as pd
            >>> MissingDescriber.count_missing(pd.Series(["a", "", None, "b"]))
            2
        """
        return count_empty(series)

    @staticmethod
    def columns_with_gaps(df):
        """List the columns of a whole table that have at least one empty cell.

        This checks the table in one go, so you do not have to look at the
        columns one at a time.

        Args:
            df (pandas.DataFrame): The table to check.

        Returns:
            list: The names of the columns that have empty cells, in table
            order (an empty list when nothing is missing).

        Example:
            >>> import pandas as pd
            >>> df = pd.DataFrame({"a": [1, 2], "b": [None, 3], "c": ["x", ""]})
            >>> MissingDescriber.columns_with_gaps(df)
            ['b', 'c']
        """
        return [
            name
            for position, name in enumerate(df.columns)
            if count_empty(df.iloc[:, position]) > 0
        ]
        

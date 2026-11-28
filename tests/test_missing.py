import unittest
import pandas as pd

from missing import MissingDescriber


class TestMissingDescriber(unittest.TestCase):
    def test_missing_column_raises_key_error(self):
        df = pd.DataFrame({"a": [1, 2]})
        with self.assertRaises(KeyError):
            MissingDescriber("b").describe(df)

    def test_no_rows(self):
        df = pd.DataFrame({"col": pd.Series([], dtype="object")})
        self.assertEqual(
            MissingDescriber("col").describe(df),
            ["The col column has no rows."],
        )

    def test_no_empty_cells(self):
        df = pd.DataFrame({"col": ["x", "y", "z"]})
        self.assertEqual(
            MissingDescriber("col").describe(df),
            ["No cells in col are empty."],
        )

    def test_all_empty_cells_including_whitespace_and_nan(self):
        df = pd.DataFrame({"col": [None, "", "   ", float("nan")]})
        self.assertEqual(
            MissingDescriber("col").describe(df),
            ["Every cell in col is empty (4 of 4)."],
        )

    def test_some_empty_cells(self):
        df = pd.DataFrame({"col": ["a", "", "b", None]})
        self.assertEqual(
            MissingDescriber("col").describe(df),
            ["The col column has 2 empty cell(s) out of 4 (50%)."],
        )

    def test_does_not_mutate_dataframe(self):
        df = pd.DataFrame({"col": [1, None, 3]})
        snapshot = df.copy(deep=True)
        MissingDescriber("col").describe(df)
        pd.testing.assert_frame_equal(df, snapshot)


if __name__ == "__main__":
    unittest.main()

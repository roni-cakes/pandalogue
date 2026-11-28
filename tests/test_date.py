import unittest
import pandas as pd

from date import DateDescriber


class TestDateDescriber(unittest.TestCase):
    def test_missing_column_raises_key_error(self):
        df = pd.DataFrame({"created": pd.to_datetime(["2026-01-01"])})
        with self.assertRaises(KeyError):
            DateDescriber("other").describe(df)

    def test_string_date_raises_type_error(self):
        df = pd.DataFrame({"created": ["2026-01-01", "2026-01-02"]})
        with self.assertRaises(TypeError):
            DateDescriber("created").describe(df)

    def test_no_dates_when_all_nat(self):
        df = pd.DataFrame({"created": pd.to_datetime([None, pd.NaT])})
        self.assertEqual(
            DateDescriber("created").describe(df),
            ["The created column has no dates to describe."],
        )

    def test_one_date_and_all_same(self):
        df_one = pd.DataFrame({"d": pd.to_datetime(["2026-05-10", pd.NaT])})
        self.assertEqual(
            DateDescriber("d").describe(df_one),
            ["The only date in d is 2026-05-10."],
        )

        df_same = pd.DataFrame({"d": pd.to_datetime(["2026-05-10", "2026-05-10"])})
        self.assertEqual(
            DateDescriber("d").describe(df_same),
            ["Every date in d is 2026-05-10."],
        )

    def test_range_days_and_time_included_when_non_midnight(self):
        df_days = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-03-05"])})
        self.assertEqual(
            DateDescriber("d").describe(df_days),
            ["The dates in d run from 2026-01-01 to 2026-03-05 (63 days)."],
        )

        df_time = pd.DataFrame({"d": pd.to_datetime(["2026-01-01 08:30", "2026-01-01 12:00"])})
        self.assertEqual(
            DateDescriber("d").describe(df_time),
            ["The dates in d run from 2026-01-01 08:30 to 2026-01-01 12:00 (less than a day)."],
        )

    def test_timezone_aware_column(self):
        df = pd.DataFrame({"d": pd.date_range("2026-01-01", periods=2, freq="1D", tz="UTC")})
        self.assertEqual(
            DateDescriber("d").describe(df),
            ["The dates in d run from 2026-01-01 to 2026-01-02 (1 day)."],
        )

    def test_does_not_mutate_dataframe(self):
        df = pd.DataFrame({"d": pd.to_datetime(["2026-01-01", "2026-01-02"])})
        snapshot = df.copy(deep=True)
        DateDescriber("d").describe(df)
        pd.testing.assert_frame_equal(df, snapshot)


if __name__ == "__main__":
    unittest.main()

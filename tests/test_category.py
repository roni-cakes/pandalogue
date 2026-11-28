import unittest
import pandas as pd

from category import CategoryDescriber


class TestCategoryDescriber(unittest.TestCase):
    def test_missing_column_raises_key_error(self):
        df = pd.DataFrame({"color": ["red", "blue"]})
        desc = CategoryDescriber("missing_col")
        with self.assertRaises(KeyError):
            desc.describe(df)

    def test_numeric_column_raises_type_error(self):
        df = pd.DataFrame({"score": [10, 20, 30]})
        desc = CategoryDescriber("score")
        with self.assertRaises(TypeError):
            desc.describe(df)

    def test_boolean_column_is_allowed(self):
        df = pd.DataFrame({"passed": [True, False, True]})
        desc = CategoryDescriber("passed")
        sentences = desc.describe(df)
        self.assertEqual(len(sentences), 2)
        self.assertIn("True", sentences[0])

    def test_no_answers_and_empty_strings_ignored(self):
        df = pd.DataFrame({"city": [None, "", "   ", float("nan")]})
        desc = CategoryDescriber("city")
        self.assertEqual(desc.describe(df), ["The city column has no answers to describe."])

    def test_one_answer_and_all_same(self):
        df_one = pd.DataFrame({"role": ["admin", None]})
        self.assertEqual(
            CategoryDescriber("role").describe(df_one),
            ["The only answer in role is admin."],
        )

        df_same = pd.DataFrame({"role": ["user", "user", ""]})
        self.assertEqual(
            CategoryDescriber("role").describe(df_same),
            ["Every answer in role is user."],
        )

    def test_all_different(self):
        df = pd.DataFrame({"code": ["A", "B", "C"]})
        self.assertEqual(
            CategoryDescriber("code").describe(df),
            ["All 3 answers in code are different from each other."],
        )

    def test_tie_for_first_alphabetical(self):
        df = pd.DataFrame({"fruit": ["pear", "apple", "pear", "apple", "banana"]})
        sentences = CategoryDescriber("fruit").describe(df)
        self.assertEqual(
            sentences[0],
            "The most common fruit answers are apple and pear, each with 2 of 5 answers (40%).",
        )

    def test_max_shown_truncates_with_more(self):
        df = pd.DataFrame({"tag": ["t1", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]})
        sentences = CategoryDescriber("tag").describe(df)
        self.assertEqual(len(sentences), 2)
        self.assertIn("and 2 more.", sentences[1])

    def test_does_not_mutate_dataframe(self):
        df = pd.DataFrame({"dept": ["hr", "it", "hr"]})
        snapshot = df.copy(deep=True)
        CategoryDescriber("dept").describe(df)
        pd.testing.assert_frame_equal(df, snapshot)


if __name__ == "__main__":
    unittest.main()

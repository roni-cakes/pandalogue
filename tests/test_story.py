"""Tests for Story and DataStory. Run from the project folder with: python -m pytest

Story is the finished summary, and DataStory is the teller that writes it.
These tests check how a Story collects and prints sentences, how DataStory
picks a describer for each column, the extras (empty cells, ID columns, numbers
saved as text, mixed columns, linked columns), the max_sentences limit, the
optional rules, the errors, the read-only settings, and the special methods
(repr, len, iter, str).
"""


import pandas as pd
import pytest

from pandalogue.describers import CategoryDescriber, NumberDescriber
from pandalogue.story import DataStory, Story, describe


@pytest.fixture
def students():
    """Provide a six-row table with number, text, missing and true/false columns."""
    return pd.DataFrame({
        "hours_studied": [2, 5, 8, 10, 4, 7],
        "grade": [62, 78, 88, 98, None, 85],
        "club": ["art", "art", "chess", "chess", "drama", None],
        "passed": [True, True, True, True, False, True],
    })


# ---------- Story ----------

def test_new_story_is_empty():
    """Verify that a new Story is empty, falsy and prints as empty text."""
    story = Story()
    assert len(story) == 0
    assert story.columns == []
    assert story.sentences == []
    assert not story
    assert str(story) == ""


def test_add_a_list_of_sentences():
    """Verify that adding a list of sentences stores them under the column in order."""
    story = Story()
    story.add("grade", ["One.", "Two."])
    assert story.for_column("grade") == ["One.", "Two."]
    assert len(story) == 2


def test_add_a_single_sentence_as_text():
    """Verify that a single sentence given as text is stored as a one-item list."""
    story = Story()
    story.add("grade", "Only one.")
    assert story.for_column("grade") == ["Only one."]


def test_adding_to_the_same_column_keeps_old_sentences_first():
    """Verify that adding to an existing column appends after its old sentences without
    listing the column twice."""
    story = Story()
    story.add("grade", ["One."])
    story.add("grade", ["Two."])
    assert story.for_column("grade") == ["One.", "Two."]
    assert story.columns == ["grade"]


def test_columns_keep_the_order_they_were_added():
    """Verify that columns and sentences are listed in the order they were added."""
    story = Story()
    story.add("b", ["B."])
    story.add("a", ["A."])
    assert story.columns == ["b", "a"]
    assert story.sentences == ["B.", "A."]


def test_iterating_gives_every_sentence():
    """Verify that iterating over a Story yields every sentence in column order."""
    story = Story()
    story.add("a", ["A1.", "A2."])
    story.add("b", ["B1."])
    assert list(story) == ["A1.", "A2.", "B1."]


def test_for_column_gives_a_copy():
    """Verify that changing the list returned by for_column does not alter the Story."""
    story = Story()
    story.add("a", ["A1."])
    story.for_column("a").append("hacked")
    assert story.for_column("a") == ["A1."]


def test_for_column_unknown_raises_key_error():
    """Verify that for_column raises KeyError for a column that was never added."""
    with pytest.raises(KeyError):
        Story().for_column("nope")


def test_str_is_a_readable_report():
    """Verify that str(Story) gives 'About <column>:' blocks with bulleted sentences."""
    story = Story()
    story.add("grade", ["The average grade is 80."])
    story.add("pet", ["Every answer in pet is cat.", "Another."])
    assert str(story) == (
        "About grade:\n"
        "  - The average grade is 80.\n"
        "\n"
        "About pet:\n"
        "  - Every answer in pet is cat.\n"
        "  - Another."
    )


def test_repr_counts_columns_and_sentences():
    """Verify that repr(Story) reports the number of columns and sentences."""
    story = Story()
    story.add("a", ["1", "2"])
    story.add("b", ["3"])
    assert repr(story) == "Story(2 columns, 3 sentences)"


# ---------- DataStory ----------

def test_tell_returns_a_story(students):
    """Verify that DataStory.tell returns a Story instance."""
    assert isinstance(DataStory().tell(students), Story)


def test_every_column_is_described_in_table_order(students):
    """Verify that without relationships the story lists every column in table order."""
    story = DataStory(include_relationships=False).tell(students)
    assert story.columns == ["hours_studied", "grade", "club", "passed"]


def test_number_columns_get_number_sentences(students):
    """Verify that a number column gets average/middle and lowest/highest sentences."""
    story = DataStory().tell(students)
    assert story.for_column("hours_studied") == [
        "The average hours_studied is 6, and the middle value is 6.",
        "The lowest hours_studied is 2 and the highest is 10.",
    ]


def test_text_columns_get_category_sentences(students):
    """Verify that a tied text column gets the 'most common ... answers' sentence."""
    story = DataStory().tell(students)
    assert story.for_column("club")[0] == (
        "The most common club answers are art and chess, "
        "each with 2 of 5 answers (40%)."
    )


def test_true_false_columns_get_category_sentences(students):
    """Verify that a true/false column is described as a category by its top value."""
    story = DataStory().tell(students)
    assert story.for_column("passed")[0] == (
        "The most common passed is True, with 5 of 6 answers (83.3%)."
    )


def test_empty_cells_add_a_missing_sentence(students):
    """Verify that columns with empty cells end with a sentence counting those cells."""
    story = DataStory().tell(students)
    assert story.for_column("grade")[-1] == (
        "The grade column has 1 empty cell out of 6 (16.7%)."
    )
    assert story.for_column("club")[-1] == (
        "The club column has 1 empty cell out of 6 (16.7%)."
    )


def test_full_columns_stay_quiet_about_missing(students):
    """Verify that columns without empty cells have no sentence mentioning 'empty'."""
    story = DataStory().tell(students)
    assert not any("empty" in sentence for sentence in story.for_column("hours_studied"))
    assert not any("empty" in sentence for sentence in story.for_column("passed"))


def test_include_missing_false_turns_missing_sentences_off(students):
    """Verify that include_missing=False leaves every 'empty' sentence out."""
    story = DataStory(include_missing=False).tell(students)
    assert not any("empty" in sentence for sentence in story)


def test_columns_option_limits_and_orders_the_story(students):
    """Verify that the columns option limits the story to those columns, in order."""
    story = DataStory(columns=["club", "grade"]).tell(students)
    assert story.columns == ["club", "grade"]


def test_a_single_column_name_can_be_given_as_text(students):
    """Verify that the columns option accepts a single column name as a plain string."""
    story = DataStory(columns="grade").tell(students)
    assert story.columns == ["grade"]


def test_unknown_column_raises_key_error(students):
    """Verify that asking for a column missing from the table raises KeyError."""
    with pytest.raises(KeyError):
        DataStory(columns=["grade", "age"]).tell(students)


def test_not_a_table_raises_type_error():
    """Verify that telling a story about a plain list raises TypeError."""
    with pytest.raises(TypeError):
        DataStory().tell([1, 2, 3])


def test_table_with_no_columns_gives_empty_story():
    """Verify that an empty DataFrame produces a story with no sentences."""
    story = DataStory().tell(pd.DataFrame())
    assert len(story) == 0


def test_all_empty_column_still_works():
    """Verify that an all-empty column gets 'no numbers' and 'all empty' sentences."""
    df = pd.DataFrame({"grade": [None, None]}, dtype=float)
    story = DataStory().tell(df)
    assert story.for_column("grade") == [
        "The grade column has no numbers to describe.",
        "Every cell in grade is empty (2 of 2).",
    ]


def test_describer_for_picks_the_right_kind(students):
    """Verify that describer_for picks number and category describers by column kind."""
    assert DataStory.describer_for(students, "grade") == NumberDescriber("grade")
    assert DataStory.describer_for(students, "club") == CategoryDescriber("club")
    assert DataStory.describer_for(students, "passed") == CategoryDescriber("passed")


def test_describer_for_unknown_column_raises_key_error(students):
    """Verify that describer_for raises KeyError for a column not in the table."""
    with pytest.raises(KeyError):
        DataStory.describer_for(students, "age")


def test_settings_can_be_read_back():
    """Verify that settings given at creation can be read back, and that columns,
    skip_ids and max_sentences default to None, True and None."""
    teller = DataStory(
        columns=["a"],
        include_missing=False,
        skip_ids=False,
        include_relationships=False,
        max_sentences=5,
    )
    assert teller.columns == ["a"]
    assert teller.include_missing is False
    assert teller.skip_ids is False
    assert teller.include_relationships is False
    assert teller.max_sentences == 5
    assert DataStory().columns is None
    assert DataStory().skip_ids is True
    assert DataStory().max_sentences is None


def test_repr_shows_settings():
    """Verify that repr of a default DataStory lists every setting and its default."""
    assert repr(DataStory()) == (
        "DataStory(columns=None, include_missing=True, skip_ids=True, "
        "include_relationships=True, max_sentences=None, rules={})"
    )


def test_the_table_is_not_changed(students):
    """Verify that telling a story leaves the original DataFrame unchanged."""
    before = students.copy()
    DataStory().tell(students)
    pd.testing.assert_frame_equal(students, before)


# ---------- Story: skipped and left_out ----------

def test_new_story_has_nothing_skipped_or_left_out():
    """Verify that a new Story has an empty skipped list and left_out of zero."""
    story = Story()
    assert story.skipped == []
    assert story.left_out == 0


def test_add_can_mark_a_column_as_skipped():
    """Verify that add(skipped=True) marks a column skipped but keeps it in columns."""
    story = Story()
    story.add("student_id", ["student_id looks like an ID, so it was skipped."], skipped=True)
    story.add("grade", ["Hello."])
    assert story.skipped == ["student_id"]
    assert story.columns == ["student_id", "grade"]


def test_marking_skipped_twice_lists_it_once():
    """Verify that marking the same column as skipped twice lists it only once."""
    story = Story()
    story.add("id", "One.", skipped=True)
    story.add("id", "Two.", skipped=True)
    assert story.skipped == ["id"]


def test_skipped_gives_a_copy():
    """Verify that changing the list returned by skipped does not alter the Story."""
    story = Story()
    story.add("id", "One.", skipped=True)
    story.skipped.append("hacked")
    assert story.skipped == ["id"]


def test_left_out_can_be_set():
    """Verify that the left_out value given to Story can be read back."""
    assert Story(left_out=3).left_out == 3


@pytest.mark.parametrize("bad", [-1, 2.5, "3", True, None])
def test_bad_left_out_is_rejected(bad):
    """Verify that a left_out that is not a whole number of 0 or more raises ValueError."""
    with pytest.raises(ValueError):
        Story(left_out=bad)


def test_left_out_is_read_only():
    """Verify that assigning to Story.left_out raises AttributeError."""
    with pytest.raises(AttributeError):
        Story().left_out = 5


# ---------- DataStory: date columns ----------

def test_date_columns_get_date_sentences():
    """Verify that a date column gets a date-range sentence and a missing sentence."""
    df = pd.DataFrame({"when": pd.to_datetime(["2026-01-01", "2026-03-05", None])})
    story = DataStory().tell(df)
    assert story.for_column("when") == [
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days).",
        "The when column has 1 empty cell out of 3 (33.3%).",
    ]


def test_describer_for_picks_date_describer():
    """Verify that describer_for returns a DateDescriber for a datetime column."""
    from pandalogue.describers import DateDescriber

    df = pd.DataFrame({"when": pd.to_datetime(["2026-01-01"])})
    assert DataStory.describer_for(df, "when") == DateDescriber("when")


# ---------- blank text ----------

def test_blank_text_gets_a_missing_sentence_and_is_ignored_by_category():
    """Verify that blank text counts as empty and is ignored by the category line."""
    df = pd.DataFrame({"note": ["ok", "", "ok", "  "]})
    story = DataStory().tell(df)
    assert story.for_column("note") == [
        "Every answer in note is ok.",
        "The note column has 2 empty cells out of 4 (50%).",
    ]


# ---------- ID-like columns ----------

def test_id_like_columns_are_skipped():
    """Verify that an ID-like column gets one 'looks like an ID' line and is skipped."""
    df = pd.DataFrame({"student_id": [2024001, 2024002, 2024003], "grade": [80, 90, 70]})
    story = DataStory().tell(df)
    assert story.for_column("student_id") == [
        "student_id looks like an ID, so it was skipped."
    ]
    assert story.skipped == ["student_id"]


def test_id_columns_get_no_missing_sentence():
    """Verify that a skipped ID column gets no missing sentence despite a gap."""
    df = pd.DataFrame({"id": [1, None, 3]})
    assert len(DataStory().tell(df).for_column("id")) == 1


def test_text_id_columns_are_skipped_too():
    """Verify that a text column named like an ID (StudentID) is skipped as well."""
    df = pd.DataFrame({"StudentID": ["S1", "S2", "S3"]})
    assert DataStory().tell(df).skipped == ["StudentID"]


def test_skip_ids_false_describes_them():
    """Verify that skip_ids=False describes ID-named columns instead of skipping."""
    df = pd.DataFrame({"student_id": [10, 20, 30]})
    story = DataStory(skip_ids=False).tell(df)
    assert story.skipped == []
    assert story.for_column("student_id")[0].startswith("The average student_id is 20")


def test_names_that_only_contain_id_letters_are_not_skipped():
    """Verify that a name that only contains 'id' letters (paid) is not skipped."""
    df = pd.DataFrame({"paid": [1, 2, 3], "grade": [4, 5, 6]})
    assert DataStory().tell(df).skipped == []


def test_id_columns_do_not_join_relationships():
    """Verify that an ID column is left out of relationship sentences (5 rows are
    enough)."""
    df = pd.DataFrame({"id": [1, 2, 3, 4, 5], "grade": [60, 70, 80, 90, 100]})
    assert DataStory().tell(df).columns == ["id", "grade"]
    # Proof the table is long and linked enough: with IDs switched on, the link shows.
    linked = DataStory(skip_ids=False).tell(df)
    assert "id and grade" in linked.columns


# ---------- numbers saved as text ----------

def test_numbers_saved_as_text_are_read_as_numbers():
    """Verify that numbers saved as text are described as numbers, with a text note."""
    df = pd.DataFrame({"score": ["78", "90", "85", "85"]})
    assert DataStory().tell(df).for_column("score") == [
        "The average score is 84.5, and the middle value is 85.",
        "The lowest score is 78 and the highest is 90.",
        "The numbers in score were saved as text, so they were read as numbers.",
    ]


def test_text_numbers_with_spaces_and_blanks():
    """Verify that text numbers with spaces parse and blank cells count as empty."""
    df = pd.DataFrame({"score": [" 78", "90 ", "", None]})
    sentences = DataStory().tell(df).for_column("score")
    assert sentences[0].startswith("The average score is 84,")
    assert sentences[2].startswith("The numbers in score were saved as text")
    assert sentences[3] == "The score column has 2 empty cells out of 4 (50%)."


def test_text_numbers_with_thousands_commas():
    """Verify that text numbers with thousands commas are read and shown with commas."""
    df = pd.DataFrame({"pay": ["1,000", "3,000"]})
    assert DataStory().tell(df).for_column("pay")[1] == (
        "The lowest pay is 1,000 and the highest is 3,000."
    )


def test_codes_with_leading_zeros_stay_text():
    """Verify that codes with leading zeros are described as text, not numbers."""
    df = pd.DataFrame({"zip": ["01234", "02345", "01234"]})
    sentences = DataStory().tell(df).for_column("zip")
    assert sentences[0].startswith("The most common zip is 01234")


def test_describer_for_text_numbers_is_a_number_describer():
    """Verify that describer_for gives a NumberDescriber for numeric strings."""
    df = pd.DataFrame({"score": ["1", "2"]})
    assert DataStory.describer_for(df, "score") == NumberDescriber("score")


def test_text_numbers_are_not_changed_in_the_table():
    """Verify that reading text numbers as numbers leaves the table's strings intact."""
    df = pd.DataFrame({"score": ["78", "90"]})
    DataStory().tell(df)
    assert df["score"].tolist() == ["78", "90"]


def test_text_numbers_join_relationships():
    """Verify that text numbers take part in a relationship sentence with numbers."""
    df = pd.DataFrame({"hours": [1, 2, 3, 4, 5], "score": ["50", "60", "70", "80", "90"]})
    story = DataStory().tell(df)
    assert story.for_column("hours and score") == [
        "hours and score tend to go up together (a strong link)."
    ]


# ---------- mixed columns ----------

def test_mixed_column_gets_a_warning_after_the_normal_sentences():
    """Verify that a numbers-and-words column gets a mixed warning after its lines."""
    df = pd.DataFrame({"mix": ["1", "apple", "3", "pear"]})
    assert DataStory().tell(df).for_column("mix") == [
        "All 4 answers in mix are different from each other.",
        "The mix column mixes numbers and words.",
    ]


def test_mixed_warning_comes_before_the_missing_sentence():
    """Verify that the mixed-column warning precedes the missing-cells sentence."""
    df = pd.DataFrame({"mix": ["1", "apple", None, "pear"]})
    sentences = DataStory().tell(df).for_column("mix")
    assert sentences[1] == "The mix column mixes numbers and words."
    assert sentences[2].startswith("The mix column has 1 empty cell")


def test_real_numbers_mixed_with_words_are_warned_about():
    """Verify that real numbers mixed with words in an object column are also warned."""
    df = pd.DataFrame({"mix": pd.Series([1, "apple", 2.5, "pear"], dtype=object)})
    assert "The mix column mixes numbers and words." in DataStory().tell(df).for_column("mix")


def test_plain_text_column_has_no_warning():
    """Verify that a plain text column produces no 'mixes' warning."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat"]})
    assert not any("mixes" in sentence for sentence in DataStory().tell(df))


# ---------- relationships ----------

def test_linked_number_columns_get_a_sentence(students):
    """Verify that two strongly linked number columns get a 'go up together' sentence
    under a combined entry that comes last in the story."""
    story = DataStory().tell(students)
    assert story.for_column("hours_studied and grade") == [
        "hours_studied and grade tend to go up together (a strong link)."
    ]
    assert story.columns[-1] == "hours_studied and grade"


def test_relationships_can_be_turned_off(students):
    """Verify that include_relationships=False leaves out the combined column entry."""
    story = DataStory(include_relationships=False).tell(students)
    assert "hours_studied and grade" not in story.columns


def test_unlinked_columns_get_no_relationship_sentence():
    """Verify that two number columns with no clear link get no relationship entry."""
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5, 6, 7, 8],
        "b": [4, 6, 2, 8, 3, 1, 7, 5],
    })
    assert DataStory().tell(df).columns == ["a", "b"]


def test_tiny_tables_get_no_relationship_sentence():
    """Verify that a four-row table gets no relationship entry even if linked."""
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]})
    assert DataStory().tell(df).columns == ["a", "b"]


def test_relationships_need_two_number_columns():
    """Verify that one number column plus one text column (5 rows) gets no link
    entry."""
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "pet": ["x", "y", "z", "x", "y"]})
    assert DataStory().tell(df).columns == ["a", "pet"]


def test_negative_links_are_reported():
    """Verify that a strong negative link reads 'When a goes up, b tends to go down'."""
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 8, 6, 4, 2]})
    assert DataStory().tell(df).for_column("a and b") == [
        "When a goes up, b tends to go down (a strong link)."
    ]


def test_columns_option_limits_relationships_too(students):
    """Verify that a relationship is only added when both of its columns were chosen."""
    both = DataStory(columns=["hours_studied", "grade"]).tell(students)
    assert both.columns == ["hours_studied", "grade", "hours_studied and grade"]
    one = DataStory(columns=["hours_studied", "club"]).tell(students)
    assert one.columns == ["hours_studied", "club"]


# ---------- max_sentences ----------

@pytest.fixture
def messy():
    """Provide a table with ID, number, text-number, mixed, date and blank columns."""
    return pd.DataFrame({
        "student_id": [2024001, 2024002, 2024003, 2024004, 2024005],
        "hours_studied": [2, 5, 8, 10, 4],
        "score": ["78", " 90", "85", "85", "80"],
        "grade": [62, 78, 88, 98, 70],
        "mix": ["1", "apple", "3", "pear", "5"],
        "when": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-05", None, "2026-02-10"]),
        "note": ["ok", "  ", "ok", "", "ok"],
    })


def test_no_limit_keeps_everything(messy):
    """Verify that with no max_sentences the messy table has 17 sentences, none cut."""
    story = DataStory().tell(messy)
    assert len(story) == 17
    assert story.left_out == 0


def test_limit_keeps_only_that_many_sentences(messy):
    """Verify that max_sentences=8 keeps 8 sentences and reports 9 as left out."""
    story = DataStory(max_sentences=8).tell(messy)
    assert len(story) == 8
    assert story.left_out == 9


def test_every_columns_first_sentence_is_kept_first(messy):
    """Verify that a limit keeps each column's first sentence ahead of any extras."""
    story = DataStory(max_sentences=8).tell(messy)
    for column in ["hours_studied", "score", "grade", "mix", "when", "note"]:
        assert column in story.columns
    assert story.for_column("hours_studied")[0].startswith("The average hours_studied")
    assert story.for_column("note") == ["Every answer in note is ok."]


def test_skipped_id_sentence_is_dropped_first(messy):
    """Verify that a limit drops the skipped-ID sentence first, so no ID is listed."""
    story = DataStory(max_sentences=8).tell(messy)
    assert "student_id" not in story.columns
    assert story.skipped == []


def test_kept_sentences_stay_in_their_normal_order(messy):
    """Verify that kept sentences stay in the same relative order as the full story."""
    story = DataStory(max_sentences=8).tell(messy)
    full = DataStory().tell(messy).sentences
    kept = story.sentences
    positions = [full.index(sentence) for sentence in kept]
    assert positions == sorted(positions)


def test_second_sentences_fill_the_rest_in_table_order(messy):
    """Verify that leftover slots go to second sentences of earlier columns first."""
    story = DataStory(max_sentences=8).tell(messy)
    assert len(story.for_column("hours_studied")) == 2
    assert len(story.for_column("score")) == 2
    assert len(story.for_column("grade")) == 1


def test_limit_smaller_than_column_count_keeps_earlier_columns(messy):
    """Verify that a limit below the column count keeps only the earliest columns."""
    story = DataStory(max_sentences=3).tell(messy)
    assert story.columns == ["hours_studied", "score", "grade"]
    assert len(story) == 3


def test_limit_of_one(messy):
    """Verify that max_sentences=1 keeps only the first column's first sentence."""
    story = DataStory(max_sentences=1).tell(messy)
    assert len(story) == 1
    assert story.columns == ["hours_studied"]


def test_limit_bigger_than_story_changes_nothing(messy):
    """Verify that a limit of 100 keeps all 17 sentences and leaves none out."""
    story = DataStory(max_sentences=100).tell(messy)
    assert len(story) == 17
    assert story.left_out == 0


def test_limit_equal_to_story_size_changes_nothing(messy):
    """Verify that a limit of exactly 17 keeps all sentences and leaves none out."""
    story = DataStory(max_sentences=17).tell(messy)
    assert len(story) == 17
    assert story.left_out == 0


def test_link_sentence_beats_third_sentences():
    """Verify that a limit keeps the relationship sentence over a third missing one."""
    df = pd.DataFrame({
        "hours": [1, 2, 3, 4, 5, 6],
        "grade": [50, 60, 70, 80, 90, None],
    })
    # hours: 2 sentences. grade: 2 + 1 missing = 3 sentences. link: 1.
    story = DataStory(max_sentences=5).tell(df)
    assert "hours and grade" in story.columns
    assert not any("empty cell" in sentence for sentence in story)


@pytest.mark.parametrize("bad", [0, -1, 2.5, "8", True])
def test_bad_max_sentences_is_rejected(bad):
    """Verify that max_sentences of 0, -1, 2.5, '8' or True raises ValueError."""
    with pytest.raises(ValueError):
        DataStory(max_sentences=bad)


# ---------- everything together ----------

def test_messy_table_full_story(messy):
    """Verify that the messy table's full story has the expected columns and note."""
    story = DataStory().tell(messy)
    assert story.columns == [
        "student_id", "hours_studied", "score", "grade",
        "mix", "when", "note",
        "hours_studied and score", "hours_studied and grade", "score and grade",
    ]
    assert story.skipped == ["student_id"]
    assert story.for_column("note") == [
        "Every answer in note is ok.",
        "The note column has 2 empty cells out of 5 (40%).",
    ]


# ---------- Optional rules ----------

@pytest.fixture
def waits():
    """Provide a ten-row table of wait_hours and grade number columns for rule tests."""
    return pd.DataFrame({
        "wait_hours": [1, 2, 4, 5, 1, 2, 1, 2, 1, 2],
        "grade": [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 1.25, 2.25, 3.0, 1.75],
    })


def test_no_rules_means_no_good_or_bad_wording(waits):
    """Verify that without rules no sentence contains the 'you set' good/bad wording."""
    story = DataStory().tell(waits)
    assert not any("you set" in sentence for sentence in story)


def test_empty_rules_change_nothing(waits):
    """Verify that rules of {} or None give the same sentences as no rules."""
    assert DataStory(rules={}).tell(waits).sentences == DataStory().tell(waits).sentences
    assert DataStory(rules=None).tell(waits).sentences == DataStory().tell(waits).sentences


def test_a_rule_adds_a_sentence_to_its_column(waits):
    """Verify that a bad_above rule adds a final sentence to its column only."""
    story = DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits)
    assert story.for_column("wait_hours")[-1] == (
        "2 of 10 values in wait_hours (20%) are above 3, which you set as bad."
    )
    assert len(story.for_column("grade")) == 2


def test_the_normal_sentences_are_still_there(waits):
    """Verify that a rule leaves the column's normal sentences at the list start."""
    plain = DataStory().tell(waits).for_column("wait_hours")
    ruled = DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits).for_column("wait_hours")
    assert ruled[: len(plain)] == plain


def test_rules_on_two_columns(waits):
    """Verify that grade's rule sentences end with the bad_above sentence, then the
    good_below sentence, when wait_hours also has a rule."""
    story = DataStory(
        rules={"wait_hours": {"bad_above": 3}, "grade": {"good_below": 2, "bad_above": 3}}
    ).tell(waits)
    assert story.for_column("grade")[-2:] == [
        "1 of 10 values in grade (10%) is above 3, which you set as bad.",
        "4 of 10 values in grade (40%) are below 2, which you set as good.",
    ]


def test_rule_comes_before_the_next_column(waits):
    """Verify that a rule sentence stays under its own column, so the column order is unchanged."""
    story = DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits)
    assert story.columns[:2] == ["wait_hours", "grade"]


def test_rules_work_on_numbers_saved_as_text():
    """Verify that a bad_above rule works on a column of numbers saved as text."""
    df = pd.DataFrame({"wait": ["1", "2", "4", "5", "1"]})
    story = DataStory(rules={"wait": {"bad_above": 3}}).tell(df)
    assert story.for_column("wait")[-1] == (
        "2 of 5 values in wait (40%) are above 3, which you set as bad."
    )


def test_rules_property_gives_a_copy():
    """Verify that editing the dict returned by rules does not alter the teller."""
    teller = DataStory(rules={"a": {"bad_above": 3}})
    assert teller.rules == {"a": {"bad_above": 3}}
    teller.rules["a"]["bad_above"] = 99
    teller.rules["b"] = {}
    assert teller.rules == {"a": {"bad_above": 3}}


def test_rules_default_is_empty():
    """Verify that a DataStory created without rules has an empty rules dictionary."""
    assert DataStory().rules == {}


def test_rules_are_not_changed_by_changing_the_original_dictionary():
    """Verify that editing the original rule dict later does not alter the teller."""
    settings = {"bad_above": 3}
    teller = DataStory(rules={"a": settings})
    settings["bad_above"] = 99
    assert teller.rules == {"a": {"bad_above": 3}}


def test_rule_on_an_unknown_column_raises_key_error(waits):
    """Verify that a rule for a column missing from the table raises KeyError."""
    with pytest.raises(KeyError):
        DataStory(rules={"nope": {"bad_above": 3}}).tell(waits)


def test_rule_on_a_text_column_raises_type_error():
    """Verify that a rule on a text column raises TypeError."""
    df = pd.DataFrame({"pet": ["cat", "dog"]})
    with pytest.raises(TypeError):
        DataStory(rules={"pet": {"bad_above": 3}}).tell(df)


def test_rule_for_a_column_that_is_not_being_described_is_ignored(waits):
    """Verify that a rule for a column left out by the columns option is ignored."""
    story = DataStory(columns=["grade"], rules={"wait_hours": {"bad_above": 3}}).tell(waits)
    assert story.columns == ["grade"]
    assert not any("you set" in sentence for sentence in story)


def test_skipped_id_columns_ignore_their_rules():
    """Verify that a skipped ID column keeps only its skipped sentence despite rules."""
    df = pd.DataFrame({"id": [1, 2, 3], "x": [1, 2, 3]})
    story = DataStory(rules={"id": {"bad_above": 1}}).tell(df)
    assert story.for_column("id") == ["id looks like an ID, so it was skipped."]


@pytest.mark.parametrize(
    "bad_rules",
    [
        [("wait", {"bad_above": 3})],  # not a dictionary
        "bad_above",
        {"wait": 3},
        {"wait": {"bad_over": 3}},
        {"wait": {}},
        {"wait": {"good_between": (5, 1)}},
        {"wait": {"bad_above": 2, "bad_below": 5}},
        {"wait": {"bad_above": 3, "good_above": 2}},
    ],
)
def test_bad_rules_are_rejected_when_the_teller_is_created(bad_rules):
    """Verify that malformed rules (types, keys, empty, conflicts) raise ValueError."""
    with pytest.raises(ValueError):
        DataStory(rules=bad_rules)


def test_rule_sentences_rank_like_second_sentences(waits):
    """Verify that with max_sentences=4 and bad_above rules on both columns, only the
    first column's rule sentence is kept and the second column's is dropped."""
    # wait_hours: 2 + 1 rule sentence, grade: 2 + 1 rule sentence = 6 in all.
    story = DataStory(
        include_relationships=False,
        rules={"wait_hours": {"bad_above": 3}, "grade": {"bad_above": 3}},
        max_sentences=4,
    ).tell(waits)
    assert len(story) == 4
    assert story.left_out == 2
    # both first sentences, then (by column order) wait_hours's second sentence
    # and wait_hours's rule sentence; grade's rule sentence is dropped.
    assert len(story.for_column("wait_hours")) == 3
    assert len(story.for_column("grade")) == 1
    assert any("you set as bad" in s for s in story.for_column("wait_hours"))


def test_rule_sentence_ranks_like_a_second_sentence(waits):
    """Verify that with max_sentences=3 and a rule on grade, wait_hours's second
    sentence is kept and grade's rule sentence is dropped."""
    story = DataStory(
        include_relationships=False,
        rules={"grade": {"bad_above": 3}},
        max_sentences=3,
    ).tell(waits)
    # firsts: wait_hours, grade. Next kept: wait_hours's 2nd (earlier column).
    assert [len(story.for_column(c)) for c in story.columns] == [2, 1]


# ---------- unusual columns ----------


def test_unused_categories_do_not_appear_in_the_story():
    """Verify that a category no cell uses is left out of the story's sentences."""
    df = pd.DataFrame({"c": pd.Categorical(["a", "a"], categories=["a", "b"])})
    assert DataStory().tell(df).for_column("c") == ["Every answer in c is a."]


def test_complex_number_column_does_not_crash_the_story():
    """Verify that a complex-number column is described as choices, not as numbers."""
    df = pd.DataFrame({"z": [1 + 2j, 3j]})
    story = DataStory().tell(df)
    assert story.for_column("z") == ["All 2 answers in z are different from each other."]


def test_duplicate_column_names_raise_value_error():
    """Verify that tell and describer_for raise ValueError for a repeated column
    name."""
    df = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
    with pytest.raises(ValueError, match="same name"):
        DataStory().tell(df)
    with pytest.raises(ValueError, match="more than one column"):
        DataStory.describer_for(df, "a")


def test_repeated_columns_are_described_once():
    """Verify that a column named twice in the columns option is deduplicated
    and described only once."""
    df = pd.DataFrame({"b": [10, 20, 30]})
    story = DataStory(columns=["b", "b"], include_relationships=False).tell(df)
    assert len(story.for_column("b")) == 2
    assert DataStory(columns=["b", "b"]).columns == ["b"]


def test_duplicate_names_are_refused_even_when_columns_are_chosen():
    """Verify that a repeated column name raises ValueError even if only other columns are chosen."""
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["a", "a", "b"])
    with pytest.raises(ValueError):
        DataStory(columns=["b"]).tell(df)


def test_a_limit_can_drop_the_skipped_id_sentence():
    """Verify that a limit can drop the skipped-ID sentence: skipped is then empty and left_out counts it."""
    df = pd.DataFrame({"id": [1, 2, 3], "x": [1, 2, 4]})
    story = DataStory(max_sentences=2, include_relationships=False).tell(df)
    assert story.skipped == []
    assert story.left_out == 1
    assert story.columns == ["x"]


# ---------- describe_column: one column in one call ----------
def test_describe_column_picks_the_right_describer_and_adds_missing():
    """Verify that describe_column gives the category sentences plus the empty-cell sentence."""
    pets = pd.DataFrame({"pet": ["cat", "cat", "bird", "dog", None]})
    assert DataStory.describe_column(pets, "pet") == [
        "The most common pet is cat, with 2 of 4 answers (50%).",
        "Here is how the answers split: cat 50%, bird 25% and dog 25%.",
        "The pet column has 1 empty cell out of 5 (20%).",
    ]


def test_describe_column_matches_that_columns_part_of_a_full_story(students):
    """Verify that describe_column gives the same sentences as the column's part of a full story."""
    story = DataStory(include_relationships=False).tell(students)
    for column in ("grade", "club"):
        assert DataStory.describe_column(students, column) == story.for_column(column)


def test_describe_column_handles_dates_and_numbers_saved_as_text():
    """Verify that date columns and numbers saved as text get the sentences of their own kind."""
    df = pd.DataFrame({
        "when": pd.to_datetime(["2026-01-01", "2026-03-05"]),
        "score": ["80", "90"],
    })
    assert DataStory.describe_column(df, "when") == [
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days)."
    ]
    assert "saved as text" in DataStory.describe_column(df, "score")[-1]


def test_describe_column_does_not_skip_id_like_names():
    """Verify that a column named like an ID is described, because the user asked for it."""
    df = pd.DataFrame({"student_id": [1, 2, 3]})
    assert DataStory.describe_column(df, "student_id")[0].startswith("The average student_id")


def test_describe_column_adds_no_relationship_sentences():
    """Verify that describe_column writes about the one column only, never about a pair."""
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [2, 4, 6, 8, 10, 12]})
    assert all(" and b " not in sentence for sentence in DataStory.describe_column(df, "a"))


def test_describe_column_errors():
    """Verify the errors: KeyError for a missing column, TypeError for a non-table, ValueError for repeated names."""
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(KeyError):
        DataStory.describe_column(df, "zz")
    with pytest.raises(TypeError):
        DataStory.describe_column([1, 2], "a")
    repeated = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
    with pytest.raises(ValueError):
        DataStory.describe_column(repeated, "x")


def test_describe_column_does_not_change_the_table(students):
    """Verify that describe_column leaves the input DataFrame unchanged."""
    snapshot = students.copy(deep=True)
    DataStory.describe_column(students, "grade")
    pd.testing.assert_frame_equal(students, snapshot)


# ---------- describe(): the shortest way in ----------
def test_describe_of_a_table_equals_a_default_story(students):
    """Verify that describe(df) gives the same story as DataStory().tell(df)."""
    assert str(describe(students)) == str(DataStory().tell(students))


def test_describe_always_returns_a_story(students):
    """Verify that describe returns a Story both for a table and for one column."""
    assert isinstance(describe(students), Story)
    assert isinstance(describe(students, "grade"), Story)


def test_describe_one_column_gives_that_columns_sentences_and_missing_ones():
    """Verify that describe(df, column) has only that column, with the empty-cell sentence."""
    pets = pd.DataFrame({"pet": ["cat", "cat", "bird", "dog", None], "n": [1, 2, 3, 4, 5]})
    story = describe(pets, "pet")
    assert story.columns == ["pet"]
    assert story.for_column("pet") == [
        "The most common pet is cat, with 2 of 4 answers (50%).",
        "Here is how the answers split: cat 50%, bird 25% and dog 25%.",
        "The pet column has 1 empty cell out of 5 (20%).",
    ]


def test_describe_one_column_matches_describe_column(students):
    """Verify that describe(df, column) holds the same sentences as DataStory.describe_column."""
    for column in ("grade", "club"):
        assert describe(students, column).for_column(column) == DataStory.describe_column(students, column)


def test_describe_one_column_does_not_skip_ids_or_add_links():
    """Verify that a single named column is described even if it looks like an ID, with no link sentences."""
    df = pd.DataFrame({"student_id": [1, 2, 3, 4, 5, 6], "x": [2, 4, 6, 8, 10, 12]})
    story = describe(df, "student_id")
    assert story.skipped == []
    assert story.columns == ["student_id"]


def test_describe_passes_settings_to_datastory(students):
    """Verify that settings such as include_missing and max_sentences reach DataStory."""
    assert all("empty cell" not in s for s in describe(students, include_missing=False))
    assert len(describe(students, max_sentences=3)) == 3
    assert describe(students, "grade", include_missing=False).for_column("grade")[-1].startswith("The lowest grade")


def test_describe_one_column_with_a_rule():
    """Verify that a rule can be given together with a single column."""
    waits = pd.DataFrame({"wait_hours": [1, 2, 4, 5, 1, 2, 1, 2, 1, 2]})
    story = describe(waits, "wait_hours", rules={"wait_hours": {"bad_above": 3}})
    assert any("which you set as bad" in s for s in story)


def test_describe_errors(students):
    """Verify the errors: both column and columns, a missing column, a non-table, a bad setting."""
    with pytest.raises(ValueError):
        describe(students, "grade", columns=["club"])
    with pytest.raises(KeyError):
        describe(students, "zz")
    with pytest.raises(TypeError):
        describe([1, 2, 3])
    with pytest.raises(TypeError):
        describe(students, colour="red")


def test_describe_does_not_change_the_table(students):
    """Verify that describe leaves the input DataFrame unchanged."""
    snapshot = students.copy(deep=True)
    describe(students)
    describe(students, "grade")
    pd.testing.assert_frame_equal(students, snapshot)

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

from pandalogue.category import CategoryDescriber
from pandalogue.number import NumberDescriber
from pandalogue.story import DataStory, Story


@pytest.fixture
def students():
    """A small table of 6 students: hours studied, grade, club and passed."""
    return pd.DataFrame({
        "hours_studied": [2, 5, 8, 10, 4, 7],
        "grade": [62, 78, 88, 98, None, 85],
        "club": ["art", "art", "chess", "chess", "drama", None],
        "passed": [True, True, True, True, False, True],
    })


# ---------- Story ----------

def test_new_story_is_empty():
    """A new Story has no sentences and no columns, and it prints as empty text."""
    story = Story()
    assert len(story) == 0
    assert story.columns == []
    assert story.sentences == []
    assert not story
    assert str(story) == ""


def test_add_a_list_of_sentences():
    """add() accepts a list of sentences for a topic."""
    story = Story()
    story.add("grade", ["One.", "Two."])
    assert story.for_column("grade") == ["One.", "Two."]
    assert len(story) == 2


def test_add_a_single_sentence_as_text():
    """add() accepts one sentence given as plain text."""
    story = Story()
    story.add("grade", "Only one.")
    assert story.for_column("grade") == ["Only one."]


def test_adding_to_the_same_column_keeps_old_sentences_first():
    """Adding to a topic that already exists puts the new sentences after the old ones."""
    story = Story()
    story.add("grade", ["One."])
    story.add("grade", ["Two."])
    assert story.for_column("grade") == ["One.", "Two."]
    assert story.columns == ["grade"]


def test_columns_keep_the_order_they_were_added():
    """Topics stay in the order they were added."""
    story = Story()
    story.add("b", ["B."])
    story.add("a", ["A."])
    assert story.columns == ["b", "a"]
    assert story.sentences == ["B.", "A."]


def test_iterating_gives_every_sentence():
    """Looping over a Story gives every sentence one by one."""
    story = Story()
    story.add("a", ["A1.", "A2."])
    story.add("b", ["B1."])
    assert list(story) == ["A1.", "A2.", "B1."]


def test_for_column_gives_a_copy():
    """for_column() returns a copy, so changing it does not change the Story."""
    story = Story()
    story.add("a", ["A1."])
    story.for_column("a").append("hacked")
    assert story.for_column("a") == ["A1."]


def test_for_column_unknown_raises_key_error():
    """Asking for a topic that is not in the Story raises KeyError."""
    with pytest.raises(KeyError):
        Story().for_column("nope")


def test_str_is_a_readable_report():
    """str() gives a readable report with one block per topic."""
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
    """repr shows how many columns and sentences the Story holds."""
    story = Story()
    story.add("a", ["1", "2"])
    story.add("b", ["3"])
    assert repr(story) == "Story(2 columns, 3 sentences)"


# ---------- DataStory ----------

def test_tell_returns_a_story(students):
    """tell() returns a Story."""
    assert isinstance(DataStory().tell(students), Story)


def test_every_column_is_described_in_table_order(students):
    """Every column is described, in the same order as the table."""
    story = DataStory(include_relationships=False).tell(students)
    assert story.columns == ["hours_studied", "grade", "club", "passed"]


def test_number_columns_get_number_sentences(students):
    """Number columns get the NumberDescriber sentences."""
    story = DataStory().tell(students)
    assert story.for_column("hours_studied") == [
        "The average hours_studied is 6, and the middle value is 6.",
        "The lowest hours_studied is 2 and the highest is 10.",
    ]


def test_text_columns_get_category_sentences(students):
    """Text columns get the CategoryDescriber sentences."""
    story = DataStory().tell(students)
    assert story.for_column("club")[0] == (
        "The most common club answers are art and chess, "
        "each with 2 of 5 answers (40%)."
    )


def test_true_false_columns_get_category_sentences(students):
    """True/False columns are described like categories."""
    story = DataStory().tell(students)
    assert story.for_column("passed")[0] == (
        "The most common passed is True, with 5 of 6 answers (83.3%)."
    )


def test_empty_cells_add_a_missing_sentence(students):
    """A column with empty cells gets an extra sentence that counts them."""
    story = DataStory().tell(students)
    assert story.for_column("grade")[-1] == (
        "The grade column has 1 empty cell out of 6 (16.7%)."
    )
    assert story.for_column("club")[-1] == (
        "The club column has 1 empty cell out of 6 (16.7%)."
    )


def test_full_columns_stay_quiet_about_missing(students):
    """A column with no empty cells gets no missing-cell sentence."""
    story = DataStory().tell(students)
    assert not any("empty" in sentence for sentence in story.for_column("hours_studied"))
    assert not any("empty" in sentence for sentence in story.for_column("passed"))


def test_include_missing_false_turns_missing_sentences_off(students):
    """include_missing=False turns the missing-cell sentences off."""
    story = DataStory(include_missing=False).tell(students)
    assert not any("empty" in sentence for sentence in story)


def test_columns_option_limits_and_orders_the_story(students):
    """The columns option describes only those columns, in the order given."""
    story = DataStory(columns=["club", "grade"]).tell(students)
    assert story.columns == ["club", "grade"]


def test_a_single_column_name_can_be_given_as_text(students):
    """A single column name can be given as text instead of a list."""
    story = DataStory(columns="grade").tell(students)
    assert story.columns == ["grade"]


def test_unknown_column_raises_key_error(students):
    """Asking for a column that is not in the table raises KeyError."""
    with pytest.raises(KeyError):
        DataStory(columns=["grade", "age"]).tell(students)


def test_not_a_table_raises_type_error():
    """Giving tell() something that is not a DataFrame raises TypeError."""
    with pytest.raises(TypeError):
        DataStory().tell([1, 2, 3])


def test_table_with_no_columns_gives_empty_story():
    """A table with no columns gives an empty Story."""
    story = DataStory().tell(pd.DataFrame())
    assert len(story) == 0


def test_all_empty_column_still_works():
    """A column that is entirely empty still gets sentences instead of an error."""
    df = pd.DataFrame({"grade": [None, None]}, dtype=float)
    story = DataStory().tell(df)
    assert story.for_column("grade") == [
        "The grade column has no numbers to describe.",
        "Every cell in grade is empty (2 of 2).",
    ]


def test_describer_for_picks_the_right_kind(students):
    """describer_for() picks NumberDescriber for numbers and CategoryDescriber for text and True/False."""
    assert DataStory.describer_for(students, "grade") == NumberDescriber("grade")
    assert DataStory.describer_for(students, "club") == CategoryDescriber("club")
    assert DataStory.describer_for(students, "passed") == CategoryDescriber("passed")


def test_describer_for_unknown_column_raises_key_error(students):
    """describer_for() raises KeyError for a column that is not in the table."""
    with pytest.raises(KeyError):
        DataStory.describer_for(students, "age")


def test_settings_can_be_read_back():
    """Every setting can be read back through its property, and the defaults are right."""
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
    """repr shows every setting, including the rules."""
    assert repr(DataStory()) == (
        "DataStory(columns=None, include_missing=True, skip_ids=True, "
        "include_relationships=True, max_sentences=None, rules={})"
    )


def test_the_table_is_not_changed(students):
    """Telling the story never changes the table it is given."""
    before = students.copy()
    DataStory().tell(students)
    pd.testing.assert_frame_equal(students, before)


# ---------- Story: skipped and left_out ----------

def test_new_story_has_nothing_skipped_or_left_out():
    """A new Story has nothing skipped and nothing left out."""
    story = Story()
    assert story.skipped == []
    assert story.left_out == 0


def test_add_can_mark_a_column_as_skipped():
    """add(..., skipped=True) marks a topic as skipped on purpose."""
    story = Story()
    story.add("student_id", ["student_id looks like an ID, so it was skipped."], skipped=True)
    story.add("grade", ["Hello."])
    assert story.skipped == ["student_id"]
    assert story.columns == ["student_id", "grade"]


def test_marking_skipped_twice_lists_it_once():
    """Marking the same topic as skipped twice lists it only once."""
    story = Story()
    story.add("id", "One.", skipped=True)
    story.add("id", "Two.", skipped=True)
    assert story.skipped == ["id"]


def test_skipped_gives_a_copy():
    """skipped returns a copy, so changing it does not change the Story."""
    story = Story()
    story.add("id", "One.", skipped=True)
    story.skipped.append("hacked")
    assert story.skipped == ["id"]


def test_left_out_can_be_set():
    """left_out can be set when the Story is created."""
    assert Story(left_out=3).left_out == 3


# ---------- DataStory: date columns ----------

def test_date_columns_get_date_sentences():
    """Date columns get the DateDescriber sentences."""
    df = pd.DataFrame({"when": pd.to_datetime(["2026-01-01", "2026-03-05", None])})
    story = DataStory().tell(df)
    assert story.for_column("when") == [
        "The dates in when run from 2026-01-01 to 2026-03-05 (63 days).",
        "The when column has 1 empty cell out of 3 (33.3%).",
    ]


def test_describer_for_picks_date_describer():
    """describer_for() picks DateDescriber for a date column."""
    from pandalogue.date import DateDescriber

    df = pd.DataFrame({"when": pd.to_datetime(["2026-01-01"])})
    assert DataStory.describer_for(df, "when") == DateDescriber("when")


# ---------- blank text ----------

def test_blank_text_gets_a_missing_sentence_and_is_ignored_by_category():
    """Blank text counts as empty: it gets a missing sentence and is ignored by the category sentences."""
    df = pd.DataFrame({"note": ["ok", "", "ok", "  "]})
    story = DataStory().tell(df)
    assert story.for_column("note") == [
        "Every answer in note is ok.",
        "The note column has 2 empty cells out of 4 (50%).",
    ]


# ---------- ID-like columns ----------

def test_id_like_columns_are_skipped():
    """A column whose name looks like an ID is skipped, with one sentence saying so."""
    df = pd.DataFrame({"student_id": [2024001, 2024002, 2024003], "grade": [80, 90, 70]})
    story = DataStory().tell(df)
    assert story.for_column("student_id") == [
        "student_id looks like an ID, so it was skipped."
    ]
    assert story.skipped == ["student_id"]


def test_id_columns_get_no_missing_sentence():
    """A skipped ID column gets no missing-cell sentence, even when it has empty cells."""
    df = pd.DataFrame({"id": [1, None, 3]})
    assert len(DataStory().tell(df).for_column("id")) == 1


def test_text_id_columns_are_skipped_too():
    """ID columns that hold text are skipped as well."""
    df = pd.DataFrame({"StudentID": ["S1", "S2", "S3"]})
    assert DataStory().tell(df).skipped == ["StudentID"]


def test_skip_ids_false_describes_them():
    """skip_ids=False describes ID-like columns like any other column."""
    df = pd.DataFrame({"student_id": [10, 20, 30]})
    story = DataStory(skip_ids=False).tell(df)
    assert story.skipped == []
    assert story.for_column("student_id")[0].startswith("The average student_id is 20")


def test_names_that_only_contain_id_letters_are_not_skipped():
    """A name that only contains the letters 'id' inside a word, such as 'paid', is not an ID."""
    df = pd.DataFrame({"paid": [1, 2, 3], "grade": [4, 5, 6]})
    assert DataStory().tell(df).skipped == []


def test_id_columns_do_not_join_relationships():
    """Skipped ID columns are not used when looking for linked columns."""
    df = pd.DataFrame({"id": [1, 2, 3, 4], "grade": [60, 70, 80, 90]})
    assert DataStory().tell(df).columns == ["id", "grade"]


# ---------- numbers saved as text ----------

def test_numbers_saved_as_text_are_read_as_numbers():
    """Numbers saved as text are described as numbers, with a note saying so."""
    df = pd.DataFrame({"score": ["78", "90", "85", "85"]})
    assert DataStory().tell(df).for_column("score") == [
        "The average score is 84.5, and the middle value is 85.",
        "The lowest score is 78 and the highest is 90.",
        "The numbers in score were saved as text, so they were read as numbers.",
    ]


def test_text_numbers_with_spaces_and_blanks():
    """Text numbers with spaces or blank cells are still read as numbers."""
    df = pd.DataFrame({"score": [" 78", "90 ", "", None]})
    sentences = DataStory().tell(df).for_column("score")
    assert sentences[0].startswith("The average score is 84,")
    assert sentences[2].startswith("The numbers in score were saved as text")
    assert sentences[3] == "The score column has 2 empty cells out of 4 (50%)."


def test_text_numbers_with_thousands_commas():
    """Text numbers with thousands commas are still read as numbers."""
    df = pd.DataFrame({"pay": ["1,000", "3,000"]})
    assert DataStory().tell(df).for_column("pay")[1] == (
        "The lowest pay is 1,000 and the highest is 3,000."
    )


def test_codes_with_leading_zeros_stay_text():
    """Codes with leading zeros, such as zip codes, stay text."""
    df = pd.DataFrame({"zip": ["01234", "02345", "01234"]})
    sentences = DataStory().tell(df).for_column("zip")
    assert sentences[0].startswith("The most common zip is 01234")


def test_describer_for_text_numbers_is_a_number_describer():
    """describer_for() gives a NumberDescriber for numbers saved as text."""
    df = pd.DataFrame({"score": ["1", "2"]})
    assert DataStory.describer_for(df, "score") == NumberDescriber("score")


def test_text_numbers_are_not_changed_in_the_table():
    """Reading text as numbers never changes the table itself."""
    df = pd.DataFrame({"score": ["78", "90"]})
    DataStory().tell(df)
    assert df["score"].tolist() == ["78", "90"]


def test_text_numbers_join_relationships():
    """Numbers saved as text can still take part in linked-column sentences."""
    df = pd.DataFrame({"hours": [1, 2, 3, 4, 5], "score": ["50", "60", "70", "80", "90"]})
    story = DataStory().tell(df)
    assert story.for_column("hours and score") == [
        "hours and score tend to go up together (a strong link)."
    ]


# ---------- mixed columns (numbers and words) ----------

def test_mixed_column_gets_a_warning_after_the_normal_sentences():
    """A column that mixes numbers and words gets a warning after its normal sentences."""
    df = pd.DataFrame({"mix": ["1", "apple", "3", "pear"]})
    assert DataStory().tell(df).for_column("mix") == [
        "All 4 answers in mix are different from each other.",
        "The mix column mixes numbers and words.",
    ]


def test_mixed_warning_comes_before_the_missing_sentence():
    """The mixed-column warning comes before the missing-cell sentence."""
    df = pd.DataFrame({"mix": ["1", "apple", None, "pear"]})
    sentences = DataStory().tell(df).for_column("mix")
    assert sentences[1] == "The mix column mixes numbers and words."
    assert sentences[2].startswith("The mix column has 1 empty cell")


def test_real_numbers_mixed_with_words_are_warned_about():
    """Real numbers mixed with words (not just text numbers) are warned about too."""
    df = pd.DataFrame({"mix": pd.Series([1, "apple", 2.5, "pear"], dtype=object)})
    assert "The mix column mixes numbers and words." in DataStory().tell(df).for_column("mix")


def test_plain_text_column_has_no_warning():
    """A plain text column gets no mixed-column warning."""
    df = pd.DataFrame({"pet": ["cat", "dog", "cat"]})
    assert not any("mixes" in sentence for sentence in DataStory().tell(df))


# ---------- linked number columns (relationships) ----------

def test_linked_number_columns_get_a_sentence(students):
    """Two number columns that clearly move together get a sentence, filed at the end."""
    story = DataStory().tell(students)
    assert story.for_column("hours_studied and grade") == [
        "hours_studied and grade tend to go up together (a strong link)."
    ]
    assert story.columns[-1] == "hours_studied and grade"


def test_relationships_can_be_turned_off(students):
    """include_relationships=False turns the linked-column sentences off."""
    story = DataStory(include_relationships=False).tell(students)
    assert "hours_studied and grade" not in story.columns


def test_unlinked_columns_get_no_relationship_sentence():
    """Number columns with no clear link get no relationship sentence."""
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5, 6, 7, 8],
        "b": [4, 6, 2, 8, 3, 1, 7, 5],
    })
    assert DataStory().tell(df).columns == ["a", "b"]


def test_tiny_tables_get_no_relationship_sentence():
    """A table that is too small to judge a link gets no relationship sentence."""
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]})
    assert DataStory().tell(df).columns == ["a", "b"]


def test_relationships_need_two_number_columns():
    """A relationship needs two number columns; a number column and a text column do not make one."""
    df = pd.DataFrame({"a": [1, 2, 3], "pet": ["x", "y", "z"]})
    assert DataStory().tell(df).columns == ["a", "pet"]


def test_negative_links_are_reported():
    """A link where one column goes up as the other goes down is reported too."""
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 8, 6, 4, 2]})
    assert DataStory().tell(df).for_column("a and b") == [
        "When a goes up, b tends to go down (a strong link)."
    ]


def test_columns_option_limits_relationships_too(students):
    """The columns option also limits which columns can be linked."""
    story = DataStory(columns=["grade", "club"]).tell(students)
    assert story.columns == ["grade", "club"]


# ---------- limiting the story with max_sentences ----------

@pytest.fixture
def messy():
    """A table with every kind of column: an ID, numbers, numbers saved as text, a mixed column, dates and blank text."""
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
    """With no limit, every sentence is kept and nothing is left out."""
    story = DataStory().tell(messy)
    assert len(story) == 17
    assert story.left_out == 0


def test_limit_keeps_only_that_many_sentences(messy):
    """A limit keeps exactly that many sentences and counts the rest as left out."""
    story = DataStory(max_sentences=8).tell(messy)
    assert len(story) == 8
    assert story.left_out == 9


def test_every_columns_first_sentence_is_kept_first(messy):
    """Every column's first sentence is kept before any second sentence."""
    story = DataStory(max_sentences=8).tell(messy)
    for column in ["hours_studied", "score", "grade", "mix", "when", "note"]:
        assert column in story.columns
    assert story.for_column("hours_studied")[0].startswith("The average hours_studied")
    assert story.for_column("note") == ["Every answer in note is ok."]


def test_skipped_id_sentence_is_dropped_first(messy):
    """The sentence about a skipped ID column is dropped first."""
    story = DataStory(max_sentences=8).tell(messy)
    assert "student_id" not in story.columns
    assert story.skipped == []


def test_kept_sentences_stay_in_their_normal_order(messy):
    """The kept sentences stay in their normal order."""
    story = DataStory(max_sentences=8).tell(messy)
    full = DataStory().tell(messy).sentences
    kept = story.sentences
    positions = [full.index(sentence) for sentence in kept]
    assert positions == sorted(positions)


def test_second_sentences_fill_the_rest_in_table_order(messy):
    """Second sentences fill the remaining space in table order."""
    story = DataStory(max_sentences=8).tell(messy)
    assert len(story.for_column("hours_studied")) == 2
    assert len(story.for_column("score")) == 2
    assert len(story.for_column("grade")) == 1


def test_limit_smaller_than_column_count_keeps_earlier_columns(messy):
    """A limit smaller than the number of columns keeps the earlier columns."""
    story = DataStory(max_sentences=3).tell(messy)
    assert story.columns == ["hours_studied", "score", "grade"]
    assert len(story) == 3


def test_limit_of_one(messy):
    """A limit of 1 keeps only the first column's first sentence."""
    story = DataStory(max_sentences=1).tell(messy)
    assert len(story) == 1
    assert story.columns == ["hours_studied"]


def test_limit_bigger_than_story_changes_nothing(messy):
    """A limit bigger than the story changes nothing."""
    story = DataStory(max_sentences=100).tell(messy)
    assert len(story) == 17
    assert story.left_out == 0


def test_limit_equal_to_story_size_changes_nothing(messy):
    """A limit equal to the size of the story changes nothing."""
    story = DataStory(max_sentences=17).tell(messy)
    assert len(story) == 17
    assert story.left_out == 0


def test_link_sentence_beats_third_sentences():
    """A linked-column sentence is kept before a column's third sentence."""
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
    """A limit that is zero, negative, a decimal, text or True/False raises ValueError."""
    with pytest.raises(ValueError):
        DataStory(max_sentences=bad)


# ---------- everything together ----------

def test_messy_table_full_story(messy):
    """The messy table gives the expected full story, with every extra working together."""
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
    """A table with two number columns: wait_hours and grade."""
    return pd.DataFrame({
        "wait_hours": [1, 2, 4, 5, 1, 2, 1, 2, 1, 2],
        "grade": [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 1.25, 2.25, 3.0, 1.75],
    })


def test_no_rules_means_no_good_or_bad_wording(waits):
    """With no rules, no sentence says that anything is good or bad."""
    story = DataStory().tell(waits)
    assert not any("you set" in sentence for sentence in story)


def test_empty_rules_change_nothing(waits):
    """An empty rules dictionary changes nothing."""
    assert DataStory(rules={}).tell(waits).sentences == DataStory().tell(waits).sentences
    assert DataStory(rules=None).tell(waits).sentences == DataStory().tell(waits).sentences


def test_a_rule_adds_a_sentence_to_its_column(waits):
    """A rule adds its sentence to the column it was set for."""
    story = DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits)
    assert story.for_column("wait_hours")[-1] == (
        "2 of 10 values in wait_hours (20%) are above 3, which you set as bad."
    )
    assert len(story.for_column("grade")) == 2


def test_the_normal_sentences_are_still_there(waits):
    """A column with a rule still has its normal sentences."""
    plain = DataStory().tell(waits).for_column("wait_hours")
    ruled = DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits).for_column("wait_hours")
    assert ruled[: len(plain)] == plain


def test_rules_on_two_columns(waits):
    """Rules can be set on more than one column."""
    story = DataStory(
        rules={"wait_hours": {"bad_above": 3}, "grade": {"good_below": 2, "bad_above": 3}}
    ).tell(waits)
    assert story.for_column("grade")[-2:] == [
        "1 of 10 values in grade (10%) is above 3, which you set as bad.",
        "4 of 10 values in grade (40%) are below 2, which you set as good.",
    ]


def test_rule_comes_before_the_next_column(waits):
    """A column's rule sentence comes right after that column, before the next one."""
    story = DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits)
    assert story.columns[:2] == ["wait_hours", "grade"]


def test_rules_work_on_numbers_saved_as_text():
    """Rules also work on numbers saved as text."""
    df = pd.DataFrame({"wait": ["1", "2", "4", "5", "1"]})
    story = DataStory(rules={"wait": {"bad_above": 3}}).tell(df)
    assert story.for_column("wait")[-1] == (
        "2 of 5 values in wait (40%) are above 3, which you set as bad."
    )


def test_rules_property_gives_a_copy():
    """rules returns a copy, so changing it does not change the DataStory."""
    teller = DataStory(rules={"a": {"bad_above": 3}})
    assert teller.rules == {"a": {"bad_above": 3}}
    teller.rules["a"]["bad_above"] = 99
    teller.rules["b"] = {}
    assert teller.rules == {"a": {"bad_above": 3}}


def test_rules_default_is_empty():
    """With no rules given, rules is an empty dictionary."""
    assert DataStory().rules == {}


def test_rules_are_not_changed_by_changing_the_original_dictionary():
    """Changing the dictionary you passed in later does not change the DataStory."""
    settings = {"bad_above": 3}
    teller = DataStory(rules={"a": settings})
    settings["bad_above"] = 99
    assert teller.rules == {"a": {"bad_above": 3}}


def test_rule_on_an_unknown_column_raises_key_error(waits):
    """A rule for a column that is not in the table raises KeyError."""
    with pytest.raises(KeyError):
        DataStory(rules={"nope": {"bad_above": 3}}).tell(waits)


def test_rule_on_a_text_column_raises_type_error():
    """A rule on a text column raises TypeError."""
    df = pd.DataFrame({"pet": ["cat", "dog"]})
    with pytest.raises(TypeError):
        DataStory(rules={"pet": {"bad_above": 3}}).tell(df)


def test_rule_for_a_column_that_is_not_being_described_is_ignored(waits):
    """A rule for a column left out by the columns option is ignored."""
    story = DataStory(columns=["grade"], rules={"wait_hours": {"bad_above": 3}}).tell(waits)
    assert story.columns == ["grade"]
    assert not any("you set" in sentence for sentence in story)


def test_skipped_id_columns_ignore_their_rules():
    """A skipped ID column ignores its rules."""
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
    """Mistaken rules raise ValueError as soon as the DataStory is created."""
    with pytest.raises(ValueError):
        DataStory(rules=bad_rules)


def test_rule_sentences_rank_like_second_sentences(waits):
    """Rule sentences rank like second sentences when max_sentences drops some."""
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
    """A single rule sentence ranks like a second sentence and loses to an earlier column's second sentence."""
    story = DataStory(
        include_relationships=False,
        rules={"grade": {"bad_above": 3}},
        max_sentences=3,
    ).tell(waits)
    # firsts: wait_hours, grade. Next kept: wait_hours's 2nd (earlier column).
    assert [len(story.for_column(c)) for c in story.columns] == [2, 1]


def test_repeated_columns_are_described_once():
    """A column named twice in the columns option is described only once."""
    df = pd.DataFrame({"b": [10, 20, 30]})
    story = DataStory(columns=["b", "b"], include_relationships=False).tell(df)
    assert len(story.for_column("b")) == 2
    assert DataStory(columns=["b", "b"]).columns == ["b"]


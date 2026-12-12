"""Demo of pandalogue: a table that talks.

Run it from the project's main folder with::

    python demo.py

The demo walks through the library in the same order a new user would meet it:

1. one describer per kind of column (numbers, choices, dates, empty cells),
2. how two number columns move together,
3. the OPTIONAL rules you set yourself (the library never guesses),
4. ``DataStory``, which describes a whole table in one call,
5. real and messy tables (a real CSV file, then a deliberately messy table),
6. the OOP ideas behind the design (inheritance, polymorphism, special
   methods, encapsulation), and
7. the clear errors you get when something is wrong.

Most parts use small, made-up tables, so the output is the same on every
run. Part 5 also reads a real CSV file, ``data/penguins_raw.csv`` (the Palmer
Penguins data, CC0), which sits next to this file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pandalogue import (
    BaseDescriber,
    CategoryDescriber,
    DataStory,
    DateDescriber,
    MissingDescriber,
    NumberDescriber,
    RelationshipDescriber,
    RuleDescriber,
    Story,
    __version__,
    describe,
)


# The real CSV file used in part 5 (it sits in the data folder next to this file).
PENGUINS_CSV = Path(__file__).parent / "data" / "penguins_raw.csv"


# ---------------------------------------------------------------------------
# Small printing helpers, so the demo itself stays easy to read
# ---------------------------------------------------------------------------

def section(title):
    """Print a heading that separates one part of the demo from the next.

    Args:
        title (str): The heading text.
    """
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def show(label, sentences):
    """Print a label and the sentences a describer wrote, one bullet each.

    Args:
        label (str): What the sentences are about.
        sentences (list[str]): The plain-English sentences to print.
    """
    print(f"{label}:")
    for sentence in sentences:
        print(f"  - {sentence}")
    print()


def attempt(label, action):
    """Run an action that is expected to fail and print the clear error it gives.

    Args:
        label (str): A short description of the mistake being made.
        action (callable): A function with no arguments that should raise
            ``KeyError``, ``TypeError`` or ``ValueError``.
    """
    try:
        action()
    except (KeyError, TypeError, ValueError) as error:
        message = error.args[0] if error.args else error
        print(f"  {label} -> {type(error).__name__}: {message}")
    else:
        print(f"  {label} -> (no error was raised)")


# ---------------------------------------------------------------------------
# The sample tables
# ---------------------------------------------------------------------------

def make_students():
    """Build a tidy ten-row class table (one grade and one club left empty).

    Returns:
        pandas.DataFrame: Columns ``student_id``, ``hours_studied``,
        ``absences``, ``grade``, ``club``, ``passed`` and ``enrolled_on``.
    """
    return pd.DataFrame({
        "student_id": [2026001 + number for number in range(10)],
        "hours_studied": [2, 5, 8, 10, 4, 7, 6, 9, 3, 8],
        "absences": [6, 4, 1, 0, 5, 2, 3, 1, 6, 2],
        "grade": [62, 75, 88, 94, None, 85, 82, 96, 70, 80],
        "club": ["art", "art", "chess", "chess", "drama",
                 None, "art", "chess", "drama", "art"],
        "passed": [True, True, True, True, False, True, True, True, True, True],
        "enrolled_on": pd.to_datetime([
            "2026-06-01", "2026-06-03", "2026-06-03", "2026-06-10", "2026-06-15",
            "2026-06-15", "2026-06-22", "2026-07-01", "2026-07-06", "2026-07-20",
        ]),
    })


def make_waits():
    """Build a ten-row clinic table of waiting times in hours.

    Returns:
        pandas.DataFrame: One column, ``wait_hours``.
    """
    return pd.DataFrame({"wait_hours": [1, 2, 4, 5, 1, 2, 1, 2, 1, 2]})


def make_orders():
    """Build a small, deliberately MESSY shop-orders table, like real data.

    The comments name the problem each column is carrying.

    Returns:
        pandas.DataFrame: Eight orders with eight untidy columns.
    """
    return pd.DataFrame({
        "order_id": range(1001, 1009),                                   # an ID
        "ordered_on": pd.to_datetime([
            "2026-01-01", "2026-01-20", None, "2026-02-14",
            "2026-03-05", "2026-02-02", "2026-02-20", "2026-03-01",
        ]),                                                              # one date missing
        "pay": [100, 105, 110, 95, 120, 102, 98, 107],                   # ordinary numbers
        "rate": [0.0001, 0.0003, 0.0002, 0.0002, 0.0001, 0.0003, 0.0002, 0.0001],  # tiny numbers
        "ratio": [1.0, 2.0, 3.0, np.inf, 2.0, 1.0, 2.0, 3.0],            # an infinity
        "rating": ["4", " 5", "3", "4", "", "5", "4", "3"],              # numbers saved as text
        "comment": ["great", "  ", "ok", "", "ok", "great", "ok", "great"],  # blank text
        "code": ["1", "A7", "3", "B2", "5", "C9", "7", "D4"],            # numbers AND words
    })


# ---------------------------------------------------------------------------
# The parts of the demo
# ---------------------------------------------------------------------------

def demo_single_describers(students):
    """Show each describer on its own, one kind of column at a time.

    Args:
        students (pandas.DataFrame): The tidy class table from ``make_students``.
    """
    section("1. One describer per kind of column")
    print(students[["hours_studied", "grade", "club", "enrolled_on"]])
    print()

    show("Numbers (the empty grade is ignored)",
         NumberDescriber("grade").describe(students))
    show("Choices", CategoryDescriber("club").describe(students))
    show("Dates", DateDescriber("enrolled_on").describe(students))
    show("Empty cells in grade", MissingDescriber("grade").describe(students))
    show("Empty cells in club", MissingDescriber("club").describe(students))
    show("Empty cells in hours_studied",
         MissingDescriber("hours_studied").describe(students))

    print("You do not have to remember which describer to use. describe() picks it,")
    print("and it also adds the empty-cell sentence when the column has gaps:")
    print(describe(students, "club"))
    print()
    show("The same sentences as a plain list: DataStory.describe_column(students, 'club')",
         DataStory.describe_column(students, "club"))
    print("A static method checks the whole table for gaps in one go:")
    print(f"  MissingDescriber.columns_with_gaps(students) -> "
          f"{MissingDescriber.columns_with_gaps(students)}")


def demo_relationships(students):
    """Show how RelationshipDescriber reports two columns moving together.

    Args:
        students (pandas.DataFrame): The tidy class table from ``make_students``.
    """
    section("2. How two number columns move together (never \"causes\")")
    show("Study hours and grades",
         RelationshipDescriber("hours_studied", "grade").describe(students))
    show("Absences and grades",
         RelationshipDescriber("absences", "grade").describe(students))

    describer = RelationshipDescriber("hours_studied", "grade")
    print(f"The number behind the first sentence (Spearman correlation): "
          f"{describer.correlation(students):.2f}")
    print(f"It needs at least {RelationshipDescriber.MIN_ROWS} rows where both "
          "values are filled in, so four rows are not enough:")
    show("First four students only", describer.describe(students.head(4)))


def demo_rules():
    """Show the OPTIONAL rules: the user decides what counts as good or bad."""
    section("3. Optional: YOU say what counts as good or bad")
    waits = make_waits()
    print("Without a rule the library only describes:")
    show("Wait times", NumberDescriber("wait_hours").describe(waits))

    print("A 3-hour wait is bad at a clinic but fine for a delivery, so you set the rule:")
    show("bad_above=3", RuleDescriber("wait_hours", bad_above=3).describe(waits))
    show("good_between=(1, 2) and bad_above=4",
         RuleDescriber("wait_hours", good_between=(1, 2), bad_above=4).describe(waits))

    grades = pd.DataFrame(
        {"grade": [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 1.25, 2.25, 3.0, 1.75]}
    )
    print("Philippine 1.0 to 5.0 grading scale, where LOWER is better:")
    show("good_below=2, bad_above=3",
         RuleDescriber("grade", good_below=2, bad_above=3).describe(grades))

    print("A rule that makes no sense is refused right away:")
    attempt("bad_below=5, bad_above=3",
            lambda: RuleDescriber("wait_hours", bad_below=5, bad_above=3))
    attempt("good and bad rules overlap",
            lambda: RuleDescriber("wait_hours", bad_above=3, good_above=2))


def demo_data_story(students):
    """Show DataStory and Story: the whole table in one call.

    Args:
        students (pandas.DataFrame): The tidy class table from ``make_students``.
    """
    section("4. The whole table in one call: DataStory and Story")
    story = describe(students)   # the same as DataStory().tell(students)
    print(story)
    print()
    print(f"A Story knows its size: len(story) = {len(story)}, repr = {story!r}")
    print(f"Skipped on purpose: {story.skipped}")
    print(f"Topics: {story.columns}")
    print()
    show("story.for_column('grade')", story.for_column("grade"))

    print("A Story can be looped over, one sentence at a time. The first two:")
    for position, sentence in enumerate(story):
        if position == 2:
            break
        print(f"  {position + 1}. {sentence}")

    print()
    print("Settings: only some columns, and no empty-cell sentences.")
    print(DataStory(columns=["grade", "club"], include_missing=False).tell(students))

    print()
    print("max_sentences=6 keeps only the most useful sentences:")
    short = DataStory(max_sentences=6).tell(students)
    print(short)
    print(f"({short.left_out} sentences were left out.)")

    print()
    print("Rules inside a story are optional too (you set them, the library never guesses):")
    rules = {"grade": {"good_above": 89, "bad_below": 75}}
    print(DataStory(columns=["grade"], rules=rules).tell(students))


def demo_real_csv():
    """Read a real CSV file (Palmer Penguins) and describe it with DataStory.

    The file is read with ``pandas.read_csv``. Two light clean-ups are made
    first: the egg dates are turned into real dates, and each species name is
    shortened to its first word. If the file is not found, a note is printed
    and this part is skipped.
    """
    print("Part A: a real CSV file (Palmer Penguins, 344 penguins, CC0 data)")
    print("Source: Gorman, Williams & Fraser (2014), Palmer Station LTER.")
    print()
    if not PENGUINS_CSV.is_file():
        print(f"(Skipped: {PENGUINS_CSV} was not found.)")
        print()
        return

    penguins = pd.read_csv(PENGUINS_CSV)
    penguins["Date Egg"] = pd.to_datetime(penguins["Date Egg"])
    penguins["Species"] = penguins["Species"].str.split().str[0]
    print(f"{penguins.shape[0]} rows and {penguins.shape[1]} columns. "
          f"Columns with empty cells: {MissingDescriber.columns_with_gaps(penguins)}")
    print()

    columns = ["Species", "Island", "Sex", "Date Egg",
               "Body Mass (g)", "Flipper Length (mm)"]
    print(DataStory(columns=columns).tell(penguins))
    print()
    print("The same call works on any table. Here is one column on its own:")
    show("DataStory.describe_column(penguins, 'Sex')",
         DataStory.describe_column(penguins, "Sex"))


def demo_messy_table():
    """Show a real CSV, then DataStory on a messy table where each column has a different problem."""
    section("5. Real and messy tables")
    demo_real_csv()
    print("Part B: a deliberately MESSY made-up table, like real data can be")
    print()
    orders = make_orders()
    print(orders)
    print()
    # Relationships are switched off here: eight made-up rows are too few for
    # a "link" between columns to mean anything.
    story = DataStory(include_relationships=False).tell(orders)
    print(story)
    print()
    print(f"That is {len(story)} sentences. Skipped on purpose: {story.skipped}")
    print()
    print("Reading the story: the ID was skipped, tiny rates keep their digits, the")
    print("infinity is mentioned and left out, numbers saved as text were read as")
    print("numbers, blank text counts as empty, and the column that mixes numbers and")
    print("words carries a warning.")


def demo_oop_ideas(students):
    """Show the OOP ideas behind the library, using the real classes.

    Args:
        students (pandas.DataFrame): The tidy class table from ``make_students``.
    """
    section("6. The OOP ideas behind the design")

    print("Inheritance: every describer is a child of BaseDescriber.")
    for describer_class in (NumberDescriber, CategoryDescriber, MissingDescriber,
                            DateDescriber, RelationshipDescriber, RuleDescriber):
        print(f"  {describer_class.__name__:<22} is a BaseDescriber: "
              f"{issubclass(describer_class, BaseDescriber)}")
    print()

    print("Abstraction: BaseDescriber is abstract, so it cannot be created directly.")
    attempt("BaseDescriber('grade')", lambda: BaseDescriber("grade"))
    print()

    print("Polymorphism: one loop calls describe() on different kinds of describer.")
    describers = [
        NumberDescriber("grade"),
        CategoryDescriber("club"),
        DateDescriber("enrolled_on"),
        MissingDescriber("club"),
        RelationshipDescriber("hours_studied", "grade"),
        RuleDescriber("grade", bad_below=70),
    ]
    for describer in describers:
        print(f"  {describer!r}")
        print(f"      -> {describer.describe(students)[0]}")
    print()

    print("Special methods: repr, ==, and hash (so describers work in sets).")
    print("  NumberDescriber('grade') == NumberDescriber('grade'):",
          NumberDescriber("grade") == NumberDescriber("grade"))
    print("  NumberDescriber('grade') == MissingDescriber('grade'):",
          NumberDescriber("grade") == MissingDescriber("grade"))
    unique = {NumberDescriber("grade"), NumberDescriber("grade"), CategoryDescriber("club")}
    print(f"  A set built from 3 describers, one of them a repeat, keeps {len(unique)}.")
    print()

    print("Encapsulation: settings are protected and can only be read.")
    describer = RelationshipDescriber("hours_studied", "grade")
    print(f"  column = {describer.column!r}, other = {describer.other!r}")
    try:
        describer.column = "absences"
    except AttributeError as error:
        print(f"  Changing column -> AttributeError: {error}")
    print()

    print("Composition: DataStory chooses a describer for each column and builds a Story.")
    for column in ("grade", "club", "enrolled_on"):
        print(f"  DataStory.describer_for(students, {column!r}) -> "
              f"{DataStory.describer_for(students, column)!r}")
    print(f"  DataStory().tell(students) is a Story: "
          f"{isinstance(DataStory().tell(students), Story)}")


def demo_errors(students):
    """Show the clear errors a user gets from common mistakes.

    Args:
        students (pandas.DataFrame): The tidy class table from ``make_students``.
    """
    section("7. Clear errors, never a confusing crash")
    attempt("A text column given to NumberDescriber",
            lambda: NumberDescriber("club").describe(students))
    attempt("A True/False column given to NumberDescriber",
            lambda: NumberDescriber("passed").describe(students))
    attempt("A column that is not in the table",
            lambda: NumberDescriber("age").describe(students))
    attempt("Numbers given to DateDescriber",
            lambda: DateDescriber("grade").describe(students))
    attempt("A number column given to CategoryDescriber",
            lambda: CategoryDescriber("grade").describe(students))
    attempt("An empty column name",
            lambda: NumberDescriber(""))
    attempt("The same column twice in a relationship",
            lambda: RelationshipDescriber("grade", "grade"))
    attempt("A table with two columns of the same name",
            lambda: NumberDescriber("grade").describe(
                pd.concat([students, students[["grade"]]], axis=1)))
    attempt("A list instead of a table",
            lambda: DataStory().tell([1, 2, 3]))
    attempt("max_sentences=0",
            lambda: DataStory(max_sentences=0))


def main():
    """Run every part of the demo in order."""
    print(f"pandalogue {__version__}: a table of data in, a short plain-English summary out.")
    students = make_students()
    demo_single_describers(students)
    demo_relationships(students)
    demo_rules()
    demo_data_story(students)
    demo_messy_table()
    demo_oop_ideas(students)
    demo_errors(students)
    print()
    print("End of demo. Try it on your own table:  DataStory().tell(your_dataframe)")


if __name__ == "__main__":
    main()

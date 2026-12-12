# pandalogue

A Python library that turns a table of data into a short summary in plain English.

Tables and charts are hard to read for people who do not code. pandalogue looks at a column and writes simple sentences about it, so programmers can explain their data and everyone else can understand it.

> **Status: version 0.2.0.** All features below are ready. 

## What it does

### Features

- Number columns: average, middle value (median), lowest, highest (`NumberDescriber`)
- Small numbers shown properly (`0.0002`, not `0`) and infinite values left out with a note
- Choice columns: most common answer and each share (`CategoryDescriber`)
- Empty cells, including blank text: how many and what percent (`MissingDescriber`)
- Date columns: where they start, end, and how many days (`DateDescriber`)
- How two number columns move together, never "causes" (`RelationshipDescriber`)
- Whole-table summary in one call (`DataStory` and `Story`)
- The shortest way in: `describe(df)` for a whole table, `describe(df, "col")` for one column, no describer to choose
- One column as a plain list of sentences (`DataStory.describe_column`)
- `DataStory` skips ID-like columns, reads numbers saved as text, warns about mixed columns
- `DataStory(max_sentences=8)` keeps only the most useful sentences
- **Optional** rules: you say what counts as good or bad (`RuleDescriber`)

## Installation

Install it from PyPI:

```
pip install pandalogue
```

To install the latest development version from GitHub:

```
pip install git+https://github.com/roni-cakes/pandalogue.git
```

It needs Python 3.11 or newer and pandas 3.x (which also brings numpy). `pip` installs them for you.

## Quick example

```python
import pandas as pd
from pandalogue import describe

students = pd.DataFrame({
    "hours_studied": [2, 5, 8, 10, 4, 7],
    "grade": [62, 78, 88, 98, None, 85],
})

print(describe(students))
```

Output:

```
About hours_studied:
  - The average hours_studied is 6, and the middle value is 6.
  - The lowest hours_studied is 2 and the highest is 10.

About grade:
  - The average grade is 82.2, and the middle value is 85.
  - The lowest grade is 62 and the highest is 98.
  - The grade column has 1 empty cell out of 6 (16.7%).

About hours_studied and grade:
  - hours_studied and grade tend to go up together (a strong link).
```

`describe(students, "grade")` describes just one column. Empty cells are left out of the numbers and reported in their own sentence. For more control, the sections below show each describer on its own.

### Describe a whole table in one call

```python
from pandalogue import DataStory

story = DataStory().tell(students)
print(story)
```

`DataStory` picks the right describer for each column and collects the sentences into a `Story`:

| The column holds... | It gets... |
|---|---|
| numbers | `NumberDescriber` |
| dates | `DateDescriber` |
| numbers saved as text (`"85"`, `"90"`) | `NumberDescriber`, plus a note that they were saved as text |
| text, categories, True/False | `CategoryDescriber` |
| a mix of numbers and words | `CategoryDescriber`, plus a "mixes numbers and words" warning |
| a name that looks like an ID (`student_id`) | nothing: one sentence says it was skipped |

Other things it does:

- A column with empty cells (including blank text such as `""` or spaces) gets one extra sentence about them.
- Two number columns that clearly move together get a sentence such as `hours_studied and grade tend to go up together (a strong link).` It never says that one causes the other. A link needs at least 5 rows where both values are filled in, and with only a handful of rows a link can be a coincidence.
- Rules are optional: `DataStory(rules={"wait_hours": {"bad_above": 3}})` (see the next section). Without rules the story has no good or bad wording.
- Settings: `DataStory(columns=[...])` describes only some columns, `include_missing=False` leaves out empty-cell sentences, `skip_ids=False` describes ID-like columns anyway, `include_relationships=False` leaves out link sentences, and `max_sentences=8` keeps only the 8 most useful sentences (every column's first sentence first, then the rest in table order; skipped-ID sentences go last). After a trimmed story, `story.left_out` says how many sentences were dropped, and `story.skipped` lists the skipped columns.

### Optional: say what counts as good or bad

The library never decides what is good or bad. A temperature of 30 is hot in one place and normal in another, and a 3-hour wait is bad at a clinic but fine for a delivery. So by default it only describes. If you want it to say what the numbers mean for you, you set the rule yourself:

```python
from pandalogue import RuleDescriber

waits = pd.DataFrame({"wait_hours": [1, 2, 4, 5, 1, 2, 1, 2, 1, 2]})

RuleDescriber("wait_hours", bad_above=3).describe(waits)
# ['2 of 10 values in wait_hours (20%) are above 3, which you set as bad.']
```

The ending "which you set as bad" shows that the judgment came from you. The rules:

| Setting | Meaning |
|---|---|
| `bad_above=3` / `bad_below=1` | values above / below this number are bad (use both for "bad outside a range") |
| `good_above=4` / `good_below=2` | values above / below this number are good |
| `good_between=(20, 28)` | values from 20 up to and including 28 are good |

"Above" and "below" do not include the cutoff itself. A rule that makes no sense is refused right away with a `ValueError`: a lower cutoff above the upper one (`bad_below=5, bad_above=3`), a reversed range (`good_between=(28, 20)`), or good and bad rules that overlap.

To use rules inside a whole-table story, pass them to `DataStory`:

```python
DataStory(rules={"wait_hours": {"bad_above": 3}}).tell(waits)
```

For the Philippine 1.0 to 5.0 grading scale, where lower is better, `RuleDescriber("grade", good_below=2, bad_above=3)` says how many grades are good and how many are failing.

Rules only work on number columns, and only on columns being described (a skipped ID column ignores its rule).

### The describers on their own

```python
from pandalogue import (
    CategoryDescriber, MissingDescriber, NumberDescriber, RelationshipDescriber,
)

pets = pd.DataFrame({"pet": ["cat", "dog", "cat", "bird", None]})

NumberDescriber("grade").describe(students)
# ['The average grade is 82.2, and the middle value is 85.',
#  'The lowest grade is 62 and the highest is 98.']

CategoryDescriber("pet").describe(pets)
# ['The most common pet is cat, with 2 of 4 answers (50%).',
#  'Here is how the answers split: cat 50%, bird 25% and dog 25%.']

MissingDescriber("pet").describe(pets)
# ['The pet column has 1 empty cell out of 5 (20%).']

RelationshipDescriber("hours_studied", "grade").describe(students)
# ['hours_studied and grade tend to go up together (a strong link).']
```

A few things to know about each describer:

- **`NumberDescriber`** is for columns of numbers.
  - Empty cells are ignored (they are reported by `MissingDescriber`). Infinite values are left out, with a note.
  - The first sentence says "but" instead of "and" when a few huge or tiny values pull the average far from the middle value.
  - A text, True/False or complex-number column gives a `TypeError`.
- **`CategoryDescriber`** is for columns of choices, such as pets or clubs.
  - A sentence names at most 5 answers. If there are more, the rest are counted, like "... E 10% and 3 more."
  - A category that no row uses is ignored. If a column allows `a`, `b` and `z` but nobody picked `z`, `z` is not mentioned.
  - Percentages have at most one decimal, like 66.7%. A share above zero is never shown as `0%`; it reads `<0.1%`.
  - A column of numbers gives a `TypeError`. Use `NumberDescriber` for numbers.
- **`DateDescriber`** is for columns of dates.
  - A column that does not hold real dates gives a `TypeError`. Text such as `"2026-01-01"` is not a date column until you convert it with `pd.to_datetime`.
  - It counts whole days only: 1.5 days reads "1 day", and less than 24 hours reads "less than a day".
- **`RelationshipDescriber`** needs two columns of real numbers. If either column holds text, True/False, dates or complex numbers, it gives a `TypeError`.

Every describer gives a `KeyError` if the column is not in the table, and a `ValueError` if two columns of the table have the same name. The same rules apply to `DataStory.tell`.

### Letting pandalogue choose the describer

You do not have to choose a describer. The function `describe` from the quick example is the shortest way in: give it a table, or a table and one column name, and it picks the right describer for you and adds the empty-cell sentence when there are gaps. It always returns a `Story`, so you can print it:

```python
from pandalogue import describe

print(describe(pets, "pet"))       # one column, whatever kind it is
print(describe(pets))              # the whole table
describe(pets, "pet", include_missing=False)   # any DataStory setting works too
```

```
About pet:
  - The most common pet is cat, with 2 of 4 answers (50%).
  - Here is how the answers split: cat 50%, bird 25% and dog 25%.
  - The pet column has 1 empty cell out of 5 (20%).
```

When you name a column, `describe` describes only that column. Because you chose it yourself, it is not skipped even if its name looks like an ID, and it adds no sentences about links between columns (a link needs two columns).

If you would rather have a plain list of sentences than a `Story`, use `DataStory.describe_column`. `MissingDescriber.columns_with_gaps` lists which columns of a table have empty cells. Both can be called directly on the class, without creating an object first:

```python
from pandalogue import DataStory, MissingDescriber

DataStory.describe_column(pets, "pet")
# ['The most common pet is cat, with 2 of 4 answers (50%).',
#  'Here is how the answers split: cat 50%, bird 25% and dog 25%.',
#  'The pet column has 1 empty cell out of 5 (20%).']

MissingDescriber.columns_with_gaps(pets)   # which columns of a table have empty cells
# ['pet']
```

For a longer walk-through, run the demo from the project folder. It covers every describer, the optional rules, `DataStory` and `Story`, a real CSV file (the Palmer Penguins data in `data/penguins_raw.csv`), a messy table, the OOP ideas behind the design, and the clear errors:

```
python demo.py
```

The CSV file is only used by the demo. It is in the GitHub repository but is not installed with `pip install pandalogue`.

## How the code is organized

```
pandalogue/
├── pandalogue/
│   ├── __init__.py       version information and the public names
│   ├── base.py           BaseDescriber (the parent class)
│   ├── describers.py     NumberDescriber, CategoryDescriber, DateDescriber
│   ├── missing.py        MissingDescriber
│   ├── relationship.py   RelationshipDescriber
│   ├── rule.py           RuleDescriber (optional)
│   ├── story.py          Story and DataStory
│   └── utils.py          shared helpers (see below)
├── tests/                unit tests (one file per module)
├── data/
│   └── penguins_raw.csv  real data used by the demo
├── demo.py               example usage (run it: python demo.py)
├── setup.py              packaging
├── requirements.txt
└── LICENSE
```

- `BaseDescriber` is the parent. It stores the column name and requires every child to write its own `describe()`, which always returns a list of sentences.
- Each describer is a child that writes sentences in its own way. `RelationshipDescriber` is the only one with two columns: the first is `column`, the second is `other`. `RuleDescriber` is the optional one: it only speaks when you give it rules.
- `DataStory` picks a describer for each column and collects the sentences into a `Story`.
- `Story` keeps the sentences grouped by column. Print it for a readable report.
- `utils.py` holds the helpers every part shares, most importantly one agreed rule for "is this cell empty?" (`None`, `NaN`, `NaT`, `""` and blank spaces all count), so the missing, category and story code always agree.

## Class Diagram

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'primaryColor': '#ffffff', 'primaryTextColor': '#000000', 'primaryBorderColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff', 'lineColor': '#000000', 'textColor': '#000000', 'mainBkg': '#ffffff', 'nodeBorder': '#000000', 'classText': '#000000', 'noteBkgColor': '#ffffff', 'noteTextColor': '#000000', 'noteBorderColor': '#000000'}}}%%
classDiagram
    direction TB

    class BaseDescriber {
        <<abstract>>
        #_column : str
        +column : str
        +describe(df)* list~str~
        #_check_column(df)
        +__repr__() str
        +__eq__(other) bool
        +__hash__() int
    }

    class NumberDescriber {
        +describe(df) list~str~
        +is_far_apart(mean, middle, lowest, highest)$ bool
        -_format_number(value)$ str
    }

    class CategoryDescriber {
        +MAX_SHOWN : int = 5
        +describe(df) list~str~
        +rank_answers(values)$ list
    }

    class DateDescriber {
        +describe(df) list~str~
        +length_text(first, last)$ str
    }

    class MissingDescriber {
        +describe(df) list~str~
        +count_missing(series)$ int
        +columns_with_gaps(df)$ list
    }

    class RelationshipDescriber {
        +MIN_ROWS : int = 5
        -_other : str
        +other : str
        +correlation(df) float
        +describe(df) list~str~
        +strength_word(correlation)$ str
        +__repr__() str
        +__eq__(other) bool
        +__hash__() int
    }

    class RuleDescriber {
        <<optional>>
        -_bad_above
        -_bad_below
        -_good_above
        -_good_below
        -_good_between
        +settings : dict
        +describe(df) list~str~
        +__repr__() str
        +__eq__(other) bool
        +__hash__() int
    }

    class Story {
        -_parts : dict
        -_skipped : list
        -_left_out : int
        +columns : list
        +sentences : list
        +skipped : list
        +left_out : int
        +add(column, sentences, skipped)
        +for_column(column) list~str~
        +__len__() int
        +__iter__()
        +__str__() str
        +__repr__() str
    }

    class DataStory {
        +MIN_LINK : float = 0.4
        -_columns : list
        -_include_missing : bool
        -_skip_ids : bool
        -_include_relationships : bool
        -_max_sentences : int
        -_rules : dict
        +tell(df) Story
        +describe_column(df, column)$ list~str~
        +describer_for(df, column)$ BaseDescriber
        +kind_of(series)$ str
        -_keep_most_useful(parts)
        +__repr__() str
    }

    class describe {
        <<function>>
        +describe(df, column, settings) Story
    }

    BaseDescriber <|-- NumberDescriber : inherits
    BaseDescriber <|-- CategoryDescriber : inherits
    BaseDescriber <|-- DateDescriber : inherits
    BaseDescriber <|-- MissingDescriber : inherits
    BaseDescriber <|-- RelationshipDescriber : inherits
    BaseDescriber <|-- RuleDescriber : inherits

    DataStory ..> BaseDescriber : chooses and uses
    DataStory ..> Story : creates and returns
    DataStory o-- RuleDescriber : holds the user's rules
    describe ..> DataStory : calls

    note for BaseDescriber "utils.py holds the shared helper functions used by every describer and by DataStory"
```


## What's new in 0.2.0

- `NumberDescriber`, `CategoryDescriber` and `DateDescriber` now live together in one module, `pandalogue/describers.py`. The three old files (`number.py`, `category.py`, `date.py`) are gone. Importing from the package, such as `from pandalogue import NumberDescriber`, works exactly as before.
- New function `describe(df)` / `describe(df, "col")`: one short call for a whole table or one column, so you do not have to choose a describer class first.
- New static helpers: `DataStory.describe_column`, `MissingDescriber.count_missing`, `MissingDescriber.columns_with_gaps`, `NumberDescriber.is_far_apart`, `CategoryDescriber.rank_answers` and `DateDescriber.length_text`.
- The demo reads a real CSV file.

## Running the tests

```
pip install pytest
python -m pytest
python -m pytest --doctest-modules pandalogue
```

## Contributors


| Member | Owns | Tests |
|---|---|---|
| Marc Ahron C. Alfar | `base.py` (`BaseDescriber`), `rule.py` (`RuleDescriber`), `demo.py`, README, narrative reports, `setup.py`, PyPI upload | `test_base.py`, `test_rule.py` |
| Mark Jay Macaya | `describers.py` (`CategoryDescriber`, `DateDescriber`), `missing.py` (`MissingDescriber`) | `test_category.py`, `test_missing.py`, `test_date.py` |
| Maria Taboclaon | `story.py` (`Story`, `DataStory`), `describers.py` (`NumberDescriber`) | `test_story.py`, `test_number.py` |
| Mc Lloyd Murillo | `utils.py`, `relationship.py` (`RelationshipDescriber`), `__init__.py` | `test_utils.py`, `test_relationship.py`, `test_init.py` |


## Sample data

`data/penguins_raw.csv` is the Palmer Penguins data (CC0, no rights reserved), collected by Dr. Kristen Gorman at Palmer Station LTER. Gorman KB, Williams TD, Fraser WR (2014) Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*). *PLoS ONE* 9(3): e90081. The data are distributed in the `palmerpenguins` package (Horst AM, Hill AP, Gorman KB, 2020, doi:10.5281/zenodo.3960218).

pandalogue is an independent library built on pandas. It is not part of the pandas project.

## License

MIT. See the `LICENSE` file.

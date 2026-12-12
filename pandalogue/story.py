"""Story and DataStory: a summary for a whole table in one call.

DataStory looks at every column, picks the right describer for it, and
collects the sentences into a Story that prints as a short, readable report.
It only describes the data. It never says what is good or bad unless the user
gives it rules.
"""

from collections import namedtuple
from itertools import combinations

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from .describers import CategoryDescriber, DateDescriber, NumberDescriber
from .missing import MissingDescriber
from .relationship import RelationshipDescriber
from .rule import RuleDescriber
from .utils import (
    count_empty,
    is_real_number_dtype,
    looks_like_id,
    mixes_numbers_and_words,
    text_to_numbers,
)


class Story:
    """The finished summary: sentences grouped by topic.

    A topic is usually a column name. A sentence about how two columns move
    together is filed under a topic such as ``"hours and grade"``.

    A ``Story`` remembers the order in which topics were added. Printing it
    gives a short, readable report.

    Attributes:
        columns (list): The topics in the story, in order.
        sentences (list[str]): Every sentence, as one flat list.
        skipped (list): The columns that were skipped on purpose (such as ID
            columns). Each one still has a sentence saying so.
        left_out (int): How many sentences were dropped to fit a
            ``max_sentences`` limit (0 when nothing was dropped).

    Example:
        >>> story = Story()
        >>> story.add("grade", ["The average grade is 80."])
        >>> print(story)
        About grade:
          - The average grade is 80.
    """

    def __init__(self, left_out=0):
        """Create an empty story.

        Args:
            left_out (int): How many sentences were dropped before the story
                was built. Default is 0.

        Raises:
            ValueError: If ``left_out`` is not a whole number of 0 or more
                (True/False do not count).
        """
        if isinstance(left_out, bool) or not isinstance(left_out, int) or left_out < 0:
            raise ValueError("left_out must be a whole number of 0 or more.")
        self._parts = {}
        self._skipped = []
        self._left_out = left_out

    def add(self, column, sentences, skipped=False):
        """Add sentences about a topic.

        Adding to a topic that is already in the story puts the new
        sentences after the old ones.

        Args:
            column (str): The topic the sentences are about.
            sentences (str or list[str]): One sentence or a list of them.
            skipped (bool): True when the column was skipped on purpose and
                the sentence only says so. A column is listed in
                ``skipped`` only once, however often it is marked.

        Raises:
            TypeError: If ``sentences`` is neither text nor something that
                can be looped over (such as a list).
        """
        if isinstance(sentences, str):
            sentences = [sentences]
        self._parts.setdefault(column, []).extend(sentences)
        if skipped and column not in self._skipped:
            self._skipped.append(column)

    @property
    def columns(self):
        """list: The topics in this story, in the order they were added."""
        return list(self._parts)

    @property
    def sentences(self):
        """list[str]: Every sentence in the story, as one flat list."""
        return [sentence for parts in self._parts.values() for sentence in parts]

    @property
    def skipped(self):
        """list: The columns that were skipped on purpose."""
        return list(self._skipped)

    @property
    def left_out(self):
        """int: How many sentences were dropped to fit ``max_sentences``."""
        return self._left_out

    def for_column(self, column):
        """Get the sentences written about one topic.

        Args:
            column (str): The topic to look up.

        Returns:
            list[str]: A copy of that topic's sentences.

        Raises:
            KeyError: If the topic is not in the story.
        """
        if column not in self._parts:
            raise KeyError(f"Column '{column}' is not in this story.")
        return list(self._parts[column])

    def __len__(self):
        """Return the number of sentences in the story."""
        return len(self.sentences)

    def __iter__(self):
        """Go through the sentences one by one."""
        return iter(self.sentences)

    def __str__(self):
        """Return the story as a readable report, one block per topic."""
        blocks = []
        for column, parts in self._parts.items():
            lines = [f"About {column}:"] + [f"  - {sentence}" for sentence in parts]
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def __repr__(self):
        """Return a short text such as ``Story(2 columns, 5 sentences)``."""
        return f"Story({len(self._parts)} columns, {len(self)} sentences)"


# One block of sentences before they go into the Story.
# kind is "column", "skipped" (an ID column) or "link" (two columns together).
_Part = namedtuple("_Part", ["topic", "sentences", "kind"])


class DataStory:
    """Pick a describer for every column and collect the sentences.

    Which describer each column gets:

    * number columns -> ``NumberDescriber``
    * date columns -> ``DateDescriber``
    * text that is really numbers (``"85"``, ``"90"``) -> ``NumberDescriber``,
      with a note that the numbers were saved as text
    * everything else (text, categories, True/False) -> ``CategoryDescriber``,
      with a warning if the column mixes numbers and words

    Extras (each can be turned off with a setting below): a column with empty
    cells (including blank text) gets a ``MissingDescriber`` sentence; a
    column whose name looks like an ID is skipped with a one-line
    explanation; and pairs of number columns that clearly move together get
    a ``RelationshipDescriber`` sentence.

    Args:
        columns (list[str], optional): Only describe these columns.
            By default every column in the table is described.
        include_missing (bool): Add the empty-cell sentence when a column has
            empty cells. Default is True.
        skip_ids (bool): Skip columns whose name looks like an ID, such as
            ``student_id``. Default is True. It also applies to columns named
            in ``columns``; set it to False to describe them anyway.
        include_relationships (bool): Add a sentence for each pair of number
            columns with at least a moderate link. Default is True.
        max_sentences (int, optional): Keep only this many sentences. Every
            column's first sentence is kept first, then the rest in table
            order; skipped-ID sentences go last. The kept sentences stay in
            their normal order. By default nothing is dropped.
        rules (dict, optional): What counts as good or bad, set by you. Maps a
            column name to its rule settings, for example
            ``{"wait_hours": {"bad_above": 3}}``. The settings are the ones
            ``RuleDescriber`` takes. Rules are optional: with none, the story
            has no good or bad wording at all. A rule only makes sense for a
            number column (or numbers saved as text): giving a rule to a text
            column raises a ``TypeError`` when you call ``tell``. Skipped ID
            columns ignore their rules.

    Example:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"pet": ["cat", "dog", "cat"], "age": [3, 5, None]})
        >>> print(DataStory().tell(df))
        About pet:
          - The most common pet is cat, with 2 of 3 answers (66.7%).
          - Here is how the answers split: cat 66.7% and dog 33.3%.
        <BLANKLINE>
        About age:
          - The average age is 4, and the middle value is 4.
          - The lowest age is 3 and the highest is 5.
          - The age column has 1 empty cell out of 3 (33.3%).
    """

    MIN_LINK = 0.4  # how strong a link must be (0 to 1) to be mentioned

    def __init__(
        self,
        columns=None,
        include_missing=True,
        skip_ids=True,
        include_relationships=True,
        max_sentences=None,
        rules=None,
    ):
        """Set up the story teller. See the class help for the arguments.

        A single column name given as text is treated as a list of one, and a
        column named twice in ``columns`` is described once.

        Raises:
            ValueError: If ``max_sentences`` is not a whole number of 1 or
                more (True/False do not count), or ``rules`` is not a
                dictionary of rule settings (the settings, including unknown
                setting names, are checked right away, so a mistake shows up
                here and not later).
            TypeError: If ``columns`` is not text, None or something that can
                be looped over (a list, for example).
        """
        if isinstance(columns, str):
            columns = [columns]
        if max_sentences is not None and (
            isinstance(max_sentences, bool)
            or not isinstance(max_sentences, int)
            or max_sentences < 1
        ):
            raise ValueError("max_sentences must be a whole number of 1 or more.")
        # A column named twice is described once; first-given order is kept.
        self._columns = None if columns is None else list(dict.fromkeys(columns))
        self._include_missing = bool(include_missing)
        self._skip_ids = bool(skip_ids)
        self._include_relationships = bool(include_relationships)
        self._max_sentences = max_sentences
        self._rules = self._build_rules(rules)

    _RULE_SETTINGS = (
        "bad_above", "bad_below", "good_above", "good_below", "good_between",
    )

    @classmethod
    def _build_rules(cls, rules):
        """Turn the ``rules`` setting into ready ``RuleDescriber`` objects.

        Args:
            rules (dict or None): Column name -> dictionary of rule settings.

        Returns:
            dict: Column name -> ``RuleDescriber`` (empty when there are no rules).
            Each ``RuleDescriber`` is built here, so its own checks run now.

        Raises:
            ValueError: If ``rules`` or any of its settings are not valid.
        """
        if rules is None:
            return {}
        if not isinstance(rules, dict):
            raise ValueError(
                "rules must be a dictionary like {'wait_hours': {'bad_above': 3}}."
            )
        built = {}
        for column, settings in rules.items():
            if not isinstance(settings, dict):
                raise ValueError(
                    f"The rules for '{column}' must be a dictionary "
                    "like {'bad_above': 3}."
                )
            unknown = [key for key in settings if key not in cls._RULE_SETTINGS]
            if unknown:
                raise ValueError(
                    f"Unknown rule '{unknown[0]}' for '{column}'. "
                    f"Use: {', '.join(cls._RULE_SETTINGS)}."
                )
            built[column] = RuleDescriber(column, **settings)
        return built

    @property
    def columns(self):
        """list or None: The columns to describe (None means all of them)."""
        return None if self._columns is None else list(self._columns)

    @property
    def include_missing(self):
        """bool: Whether empty-cell sentences are added."""
        return self._include_missing

    @property
    def skip_ids(self):
        """bool: Whether ID-like columns are skipped."""
        return self._skip_ids

    @property
    def include_relationships(self):
        """bool: Whether sentences about linked number columns are added."""
        return self._include_relationships

    @property
    def max_sentences(self):
        """int or None: The most sentences a story keeps (None means no limit)."""
        return self._max_sentences

    @property
    def rules(self):
        """dict: The rules you set, as ``{column: {setting: value}}`` (a copy)."""
        return {column: rule.settings for column, rule in self._rules.items()}

    @staticmethod
    def kind_of(series):
        """Work out what a column really holds.

        Args:
            series (pandas.Series): The column to look at.

        Returns:
            str: ``"number"``, ``"date"``, ``"text_number"`` (numbers saved as
            text), ``"mixed"`` (numbers and words together), or ``"category"``.
            True/False columns (and anything else, such as complex numbers)
            are ``"category"``.
        """
        if is_real_number_dtype(series):
            return "number"
        if is_datetime64_any_dtype(series):
            return "date"
        if text_to_numbers(series) is not None:
            return "text_number"
        if mixes_numbers_and_words(series):
            return "mixed"
        return "category"

    @staticmethod
    def describer_for(df, column):
        """Choose the right describer for a column.

        For numbers saved as text the ``NumberDescriber`` is returned too,
        but it needs the column converted first (``tell`` does this for you).

        Args:
            df (pandas.DataFrame): The table that holds the column.
            column (str): The column to look at.

        Returns:
            BaseDescriber: A ``NumberDescriber``, ``DateDescriber`` or
            ``CategoryDescriber``.

        Raises:
            KeyError: If the column is not in the table.
            ValueError: If the table has two columns with this name.
        """
        if column not in df.columns:
            raise KeyError(f"Column '{column}' was not found in the table.")
        if list(df.columns).count(column) > 1:
            raise ValueError(
                f"The table has more than one column named '{column}'. "
                "Rename the columns so each name is used once."
            )
        kind = DataStory.kind_of(df[column])
        if kind in ("number", "text_number"):
            return NumberDescriber(column)
        if kind == "date":
            return DateDescriber(column)
        return CategoryDescriber(column)

    def tell(self, df):
        """Write the story for a table.

        Args:
            df (pandas.DataFrame): The table to describe.

        Returns:
            Story: The sentences, grouped by column. The table itself is
            never changed.

        Raises:
            TypeError: If ``df`` is not a pandas DataFrame, or a rule was set
                for a column that does not hold numbers.
            KeyError: If a requested column, or a column named in ``rules``,
                is not in the table.
            ValueError: If the table has two columns with the same name.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("DataStory needs a pandas DataFrame.")
        if df.columns.duplicated().any():
            raise ValueError(
                "The table has columns with the same name. "
                "Rename the columns so each name is used once."
            )

        columns = list(df.columns) if self._columns is None else self._columns
        unknown = [column for column in columns if column not in df.columns]
        if unknown:
            raise KeyError(f"Column '{unknown[0]}' was not found in the table.")
        for column in self._rules:
            if column not in df.columns:
                raise KeyError(
                    f"Column '{column}' (in rules) was not found in the table."
                )

        parts = []
        numeric = {}  # column -> its values as plain floats, for relationships
        for column in columns:
            if self._skip_ids and looks_like_id(column):
                sentence = f"{column} looks like an ID, so it was skipped."
                parts.append(_Part(column, [sentence], "skipped"))
                continue

            series = df[column]
            kind = self.kind_of(series)

            if kind == "text_number":
                numbers = text_to_numbers(series)
                rule_frame = pd.DataFrame({column: numbers})
                sentences = NumberDescriber(column).describe(rule_frame)
                sentences.append(
                    f"The numbers in {column} were saved as text, "
                    "so they were read as numbers."
                )
                numeric[column] = numbers.to_numpy()
            else:
                rule_frame = df
                sentences = self.describer_for(df, column).describe(df)
                if kind == "number":
                    numeric[column] = series.astype(float).to_numpy()
                elif kind == "mixed":
                    sentences.append(f"The {column} column mixes numbers and words.")

            if self._include_missing and count_empty(series) > 0:
                sentences = sentences + MissingDescriber(column).describe(df)
            parts.append(_Part(column, sentences, "column"))
            if column in self._rules:
                rule_sentences = self._rules[column].describe(rule_frame)
                parts.append(_Part(column, rule_sentences, "rule"))

        if self._include_relationships:
            for first, second in combinations(numeric, 2):
                pair = pd.DataFrame({first: numeric[first], second: numeric[second]})
                describer = RelationshipDescriber(first, second)
                link = describer.correlation(pair)
                if link is not None and abs(link) >= self.MIN_LINK:
                    parts.append(
                        _Part(f"{first} and {second}", describer.describe(pair), "link")
                    )

        parts, left_out = self._keep_most_useful(parts)
        story = Story(left_out=left_out)
        for part in parts:
            story.add(part.topic, part.sentences, skipped=part.kind == "skipped")
        return story

    @staticmethod
    def describe_column(df, column):
        """Describe ONE column in a single call, whatever kind of column it is.

        This is a shortcut for people who do not want to remember which
        describer to use. It picks the right describer for the column and also
        adds the empty-cell sentence when the column has empty cells, so you
        get the same sentences as the column's part of a full story. Nothing
        is skipped (a column named like an ID is described too), and no
        relationship sentences are added, because they involve two columns.

        Args:
            df (pandas.DataFrame): The table that holds the column.
            column (str): The name of the column to describe.

        Returns:
            list[str]: The sentences about that column.

        Raises:
            TypeError: If ``df`` is not a pandas DataFrame.
            KeyError: If the column is not in the table.
            ValueError: If the table has two columns with the same name.

        Example:
            >>> import pandas as pd
            >>> pets = pd.DataFrame({"pet": ["cat", "cat", "bird", "dog", None]})
            >>> for sentence in DataStory.describe_column(pets, "pet"):
            ...     print(sentence)
            The most common pet is cat, with 2 of 4 answers (50%).
            Here is how the answers split: cat 50%, bird 25% and dog 25%.
            The pet column has 1 empty cell out of 5 (20%).
        """
        story = DataStory(
            columns=[column], skip_ids=False, include_relationships=False
        ).tell(df)
        return story.for_column(column)

    def _keep_most_useful(self, parts):
        """Apply ``max_sentences``.

        Sentences are ranked by their place in their column (every column's
        first sentence, then every second sentence, and so on). A link or
        rule sentence ranks like a second sentence (rules are asked for, so
        they are not dropped early), and the sentence about a skipped ID
        column ranks last. Ties go to the earlier column. The
        winners are put back in their normal order.

        Args:
            parts (list): The ``_Part`` blocks built by ``tell``, in order.

        Returns:
            tuple: ``(parts, left_out)`` where ``parts`` only holds the kept
            sentences (blocks that lost every sentence are removed) and
            ``left_out`` is how many sentences were dropped (0 when there is
            no limit or the story already fits).
        """
        total = sum(len(part.sentences) for part in parts)
        limit = self._max_sentences
        if limit is None or total <= limit:
            return parts, 0

        ranked = []
        for order, part in enumerate(parts):
            for position in range(len(part.sentences)):
                if part.kind == "skipped":
                    place = total + 1
                elif part.kind in ("link", "rule"):
                    place = 1
                else:
                    place = position
                ranked.append((place, order, position))
        keep = {(order, position) for _, order, position in sorted(ranked)[:limit]}

        kept_parts = []
        for order, part in enumerate(parts):
            sentences = [
                sentence
                for position, sentence in enumerate(part.sentences)
                if (order, position) in keep
            ]
            if sentences:
                kept_parts.append(_Part(part.topic, sentences, part.kind))
        return kept_parts, total - limit

    def __repr__(self):
        """Return a short text that shows the settings."""
        return (
            f"DataStory(columns={self._columns!r}, "
            f"include_missing={self._include_missing!r}, "
            f"skip_ids={self._skip_ids!r}, "
            f"include_relationships={self._include_relationships!r}, "
            f"max_sentences={self._max_sentences!r}, "
            f"rules={self.rules!r})"
        )


def describe(df, column=None, **settings):
    """Describe a table, or one column of it, without choosing a describer.

    This is the shortest way to use pandalogue. You do not need to know which
    describer fits: the right one is picked for every column, and the empty-cell
    sentence is added when a column has gaps. It always returns a ``Story``, so
    you can print it, loop over it, or ask it for one column.

    Args:
        df (pandas.DataFrame): The table to describe.
        column (str, optional): Describe only this column. When it is given,
            the column is described even if its name looks like an ID, and no
            relationship sentences are added (they involve two columns). By
            default the whole table is described.
        **settings: Any setting that ``DataStory`` takes, such as
            ``include_missing``, ``max_sentences`` or ``rules``. With a single
            ``column``, ``columns`` cannot also be given.

    Returns:
        Story: The sentences, grouped by column. The table itself is never
        changed.

    Raises:
        ValueError: If both ``column`` and ``columns`` are given, or the table
            has two columns with the same name.
        TypeError: If ``df`` is not a pandas DataFrame, or a setting name is
            not one that ``DataStory`` knows.
        KeyError: If ``column`` is not in the table.

    Example:
        >>> import pandas as pd
        >>> pets = pd.DataFrame({"pet": ["cat", "cat", "bird", "dog", None]})
        >>> print(describe(pets, "pet"))
        About pet:
          - The most common pet is cat, with 2 of 4 answers (50%).
          - Here is how the answers split: cat 50%, bird 25% and dog 25%.
          - The pet column has 1 empty cell out of 5 (20%).
    """
    if column is None:
        return DataStory(**settings).tell(df)
    if "columns" in settings:
        raise ValueError("Give either column or columns, not both.")
    settings.setdefault("skip_ids", False)
    settings.setdefault("include_relationships", False)
    return DataStory(columns=[column], **settings).tell(df)

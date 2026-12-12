"""The main package for pandalogue.

Pandalogue turns tabular data into short, plain-English summaries.
It provides describer classes for numerical, categorical, date,
missing-value, relationship, and rule-based analysis.

The package also provides Story and DataStory for organizing
and presenting data descriptions, and the function describe() as the
shortest way in: describe(df) for a whole table, describe(df, "col") for one column.

Public classes and the package version are exposed here so users
can import them directly from pandalogue.
"""

from .base import BaseDescriber
from .describers import CategoryDescriber, DateDescriber, NumberDescriber
from .missing import MissingDescriber
from .relationship import RelationshipDescriber
from .rule import RuleDescriber
from .story import DataStory, Story, describe

__version__ = "0.2.0"

__all__ = [
    "BaseDescriber",
    "CategoryDescriber",
    "DataStory",
    "DateDescriber",
    "MissingDescriber",
    "NumberDescriber",
    "RelationshipDescriber",
    "RuleDescriber",
    "Story",
    "__version__",
    "describe",
]



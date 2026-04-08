"""
ForexGuard: Base Transformer.

Interface contract for all feature transformers.
"""

from abc import ABC, abstractmethod
import polars as pl


class BaseTransformer(ABC):
    """
    Abstract feature transformer.

    All transformers receive the full event DataFrame and return it
    with new columns appended. They never remove existing columns.
    """

    @abstractmethod
    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        Add feature columns to the DataFrame.

        Args:
            df: LazyFrame with events sorted by (timestamp, user_id, event_id)

        Returns:
            LazyFrame with new feature columns appended
        """
        ...

    @property
    @abstractmethod
    def feature_names(self) -> list[str]:
        """Return list of feature column names produced by this transformer."""
        ...

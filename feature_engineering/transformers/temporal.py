"""
ForexGuard: Temporal Feature Transformer.

Features T1-T7 (temporal) and F1-F3 (freshness).
All lookback-only, no future data.
"""

import numpy as np
import polars as pl

from .base import BaseTransformer
from ..config import DEFAULT_FRESHNESS


class TemporalTransformer(BaseTransformer):
    """Compute temporal and freshness features."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "inter_event_delta_s",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "days_since_registration",
            "is_weekend",
            "age_since_last_trade_h",
            "age_since_last_deposit_h",
            "age_since_last_login_h",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add temporal and freshness features."""
        df = df.with_columns(
            [
                # T1: Inter-event delta (seconds) per user
                (
                    pl.col("timestamp")
                    .diff()
                    .over("user_id")
                    .dt.total_seconds()
                    .fill_null(0.0)
                    .alias("inter_event_delta_s")
                ),
                # T2-T3: Cyclical hour encoding
                (
                    (
                        pl.col("timestamp").dt.hour().cast(pl.Float64)
                        * 2.0
                        * np.pi
                        / 24.0
                    )
                    .sin()
                    .alias("hour_sin")
                ),
                (
                    (
                        pl.col("timestamp").dt.hour().cast(pl.Float64)
                        * 2.0
                        * np.pi
                        / 24.0
                    )
                    .cos()
                    .alias("hour_cos")
                ),
                # T4-T5: Cyclical day-of-week encoding
                (
                    (
                        pl.col("timestamp").dt.weekday().cast(pl.Float64)
                        * 2.0
                        * np.pi
                        / 7.0
                    )
                    .sin()
                    .alias("dow_sin")
                ),
                (
                    (
                        pl.col("timestamp").dt.weekday().cast(pl.Float64)
                        * 2.0
                        * np.pi
                        / 7.0
                    )
                    .cos()
                    .alias("dow_cos")
                ),
                # T7: Weekend flag
                (
                    (pl.col("timestamp").dt.weekday() >= 5)
                    .cast(pl.Int8)
                    .alias("is_weekend")
                ),
            ]
        )

        # T6: Days since registration (requires join with user metadata, done in pipeline)
        # Will be computed in pipeline after metadata join

        # F1-F3: Freshness features: time since last event of specific types
        # These require per-user stateful lookback
        df = self._add_freshness_features(df)

        return df

    def _add_freshness_features(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Compute hours since last trade/deposit/login per user."""
        # For each event type, get the timestamp of the last occurrence per user
        # using a forward-fill approach on filtered columns

        for event_type, col_name in [
            ("trade", "age_since_last_trade_h"),
            ("deposit", "age_since_last_deposit_h"),
            ("login", "age_since_last_login_h"),
        ]:
            # Create a column with timestamp only for matching event types, null otherwise
            # Then forward-fill within user to get last occurrence timestamp
            # Then compute hours since
            df = df.with_columns(
                pl.when(pl.col("event_type") == event_type)
                .then(pl.col("timestamp"))
                .otherwise(None)
                .alias(f"_last_{event_type}_ts")
            )

            df = df.with_columns(
                pl.col(f"_last_{event_type}_ts")
                .forward_fill()
                .over("user_id")
                .alias(f"_last_{event_type}_ts")
            )

            df = df.with_columns(
                pl.when(pl.col(f"_last_{event_type}_ts").is_not_null())
                .then(
                    (
                        pl.col("timestamp") - pl.col(f"_last_{event_type}_ts")
                    ).dt.total_seconds()
                    / 3600.0
                )
                .otherwise(DEFAULT_FRESHNESS)
                .alias(col_name)
            )

            # Drop temp column
            df = df.drop(f"_last_{event_type}_ts")

        return df

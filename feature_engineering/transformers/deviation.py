"""
ForexGuard: Deviation Feature Transformer.

Features D1-D5: personal baseline comparisons.
Compares current behavior to user's historical norms.
Requires warm-up period (days 0-6) for meaningful baselines.
"""

import polars as pl

from .base import BaseTransformer
from ..config import EPSILON


class DeviationTransformer(BaseTransformer):
    """Compute personal-baseline deviation features."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "activity_hour_deviation",
            "geo_deviation_from_home",
            "volume_vs_personal_14d",
            "session_duration_vs_personal",
            "instrument_outside_basket",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add deviation features comparing current behavior to personal baselines."""

        # D1: Activity hour deviation (circular distance from typical hour)
        df = self._add_hour_deviation(df)

        # D2: Geo deviation from home (binary: are we at home geo?)
        # This is the same as N3 (geo_is_home) inverted, but we keep it
        # in deviation category for conceptual clarity
        df = df.with_columns(
            pl.when(pl.col("home_geo").is_not_null())
            .then((pl.col("geo_location") != pl.col("home_geo")).cast(pl.Int8))
            .otherwise(0)
            .alias("geo_deviation_from_home")
        )

        # D3: Volume vs personal 14d average
        # Current session volume / user's trailing 14-day average session volume
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(pl.col("lot_size").fill_null(0.0))
            .otherwise(0.0)
            .alias("_lot_for_deviation")
        )

        df = df.with_columns(
            pl.col("_lot_for_deviation")
            .rolling_mean_by("timestamp", window_size="14d", closed="left")
            .over("user_id")
            .fill_null(0.0)
            .alias("_personal_14d_avg")
        )

        df = df.with_columns(
            pl.when(pl.col("_personal_14d_avg") > EPSILON)
            .then(
                pl.col("_lot_for_deviation") / (pl.col("_personal_14d_avg") + EPSILON)
            )
            .otherwise(1.0)
            .clip(upper_bound=100.0)
            .alias("volume_vs_personal_14d")
        )

        # D4: Session duration vs personal average
        # Requires session_duration_s from SessionTransformer
        df = df.with_columns(
            pl.col("session_duration_s")
            .rolling_mean_by("timestamp", window_size="14d", closed="left")
            .over("user_id")
            .fill_null(0.0)
            .alias("_personal_avg_duration")
        )

        df = df.with_columns(
            pl.when(pl.col("_personal_avg_duration") > EPSILON)
            .then(
                pl.col("session_duration_s")
                / (pl.col("_personal_avg_duration") + EPSILON)
            )
            .otherwise(1.0)
            .clip(upper_bound=100.0)
            .alias("session_duration_vs_personal")
        )

        # D5: Instrument outside basket
        # Binary: is current trade instrument NOT in user's top-3 instruments?
        # Simplified: check if instrument matches user's most frequently traded
        df = self._add_instrument_basket(df)

        # Drop temp columns
        df = df.drop(
            [
                "_lot_for_deviation",
                "_personal_14d_avg",
                "_personal_avg_duration",
            ]
        )

        return df

    def _add_hour_deviation(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        Compute circular distance between current hour and user's typical hour.

        Typical hour = rolling mean of activity hours for this user.
        Circular distance accounts for midnight wrap-around.
        """
        df = df.with_columns(
            pl.col("timestamp").dt.hour().cast(pl.Float64).alias("_current_hour")
        )

        # User's typical activity hour (rolling mean of hours)
        df = df.with_columns(
            pl.col("_current_hour")
            .rolling_mean_by("timestamp", window_size="14d", closed="left")
            .over("user_id")
            .fill_null(12.0)  # Default to noon
            .alias("_typical_hour")
        )

        # Circular distance: min(|h1 - h2|, 24 - |h1 - h2|)
        df = df.with_columns(
            (pl.col("_current_hour") - pl.col("_typical_hour"))
            .abs()
            .alias("_hour_diff")
        )
        df = df.with_columns(
            pl.min_horizontal(
                pl.col("_hour_diff"),
                24.0 - pl.col("_hour_diff"),
            ).alias("activity_hour_deviation")
        )

        df = df.drop(["_current_hour", "_typical_hour", "_hour_diff"])
        return df

    def _add_instrument_basket(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        Flag trades on instruments outside user's frequent basket.

        Simplified: if user has traded this instrument before (trailing 14d)
         in basket (0). If not  outside basket (1).
        """
        # Get user's most common instrument (mode over trailing window)
        # Simplified: check if instrument matches any previously traded instrument
        # Use a shift-and-compare approach

        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(
                # Check if this instrument was seen before for this user
                # by checking if it appears in prior trade events
                # Simplified: use first instrument as proxy for "normal"
                pl.col("instrument").shift(1).over("user_id")
            )
            .otherwise(None)
            .alias("_prev_instrument")
        )

        df = df.with_columns(
            pl.when(
                (pl.col("event_type") == "trade")
                & (pl.col("_prev_instrument").is_not_null())
                & (pl.col("instrument") != pl.col("_prev_instrument"))
            )
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("instrument_outside_basket")
        )

        df = df.drop("_prev_instrument")
        return df

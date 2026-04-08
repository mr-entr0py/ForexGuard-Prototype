"""
ForexGuard: Network / Device Feature Transformer.

Features N1-N6: IP diversity, geo signals, device deviation.
"""

import polars as pl

from .base import BaseTransformer


class NetworkTransformer(BaseTransformer):
    """Compute network and device features."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "distinct_ips_24h",
            "distinct_geos_24h",
            "geo_is_home",
            "geo_changed_since_last_login",
            "device_changed_since_last",
            "is_new_device",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add network/device features."""

        # N1: Distinct IPs in trailing 24h per user
        # Use rolling window with n_unique approximation
        df = df.with_columns(
            pl.col("ip_address")
            .n_unique()
            .over("user_id")
            .alias("_user_total_ips")  # placeholder, refined below
        )

        # For rolling n_unique, we use a grouped approach:
        # Count unique IPs in the trailing 24h window
        df = self._rolling_nunique(df, "ip_address", "24h", "distinct_ips_24h")
        df = self._rolling_nunique(df, "geo_location", "24h", "distinct_geos_24h")

        # N3: Geo is home (requires home_geo from user metadata, joined in pipeline)
        # If home_geo column exists, compare; otherwise default to 1
        df = df.with_columns(
            pl.when(pl.col("home_geo").is_not_null())
            .then((pl.col("geo_location") == pl.col("home_geo")).cast(pl.Int8))
            .otherwise(1)
            .alias("geo_is_home")
        )

        # N4: Geo changed since last login (same user)
        # Get previous login's geo_location
        df = df.with_columns(
            pl.when(pl.col("event_type").is_in(["login", "failed_login"]))
            .then(pl.col("geo_location"))
            .otherwise(None)
            .alias("_login_geo")
        )
        df = df.with_columns(
            pl.col("_login_geo")
            .forward_fill()
            .shift(1)
            .over("user_id")
            .alias("_prev_login_geo")
        )
        df = df.with_columns(
            pl.when(pl.col("_prev_login_geo").is_not_null())
            .then((pl.col("geo_location") != pl.col("_prev_login_geo")).cast(pl.Int8))
            .otherwise(0)
            .alias("geo_changed_since_last_login")
        )

        # N5: Device changed since last event (same user)
        df = df.with_columns(
            pl.col("device_id").shift(1).over("user_id").alias("_prev_device")
        )
        df = df.with_columns(
            pl.when(pl.col("_prev_device").is_not_null())
            .then((pl.col("device_id") != pl.col("_prev_device")).cast(pl.Int8))
            .otherwise(0)
            .alias("device_changed_since_last")
        )

        # N6: Is new device (not in user's first-7-day device set)
        # This requires knowing the user's device set from warm-up period
        # Computed as: device_id not seen in user's first 7 days of events
        df = df.with_columns(
            pl.when(pl.col("_warmup_device_set").is_not_null())
            .then(
                (~pl.col("device_id").is_in(pl.col("_warmup_device_set"))).cast(pl.Int8)
            )
            .otherwise(0)
            .alias("is_new_device")
        )

        # Drop temp columns (keep _warmup_device_set for other uses if needed)
        df = df.drop(
            ["_login_geo", "_prev_login_geo", "_prev_device", "_user_total_ips"]
        )

        return df

    def _rolling_nunique(
        self, df: pl.LazyFrame, col: str, window: str, alias: str
    ) -> pl.LazyFrame:
        """
        Approximate rolling n_unique using a rank-based approach.

        Polars doesn't have a native rolling_n_unique_by, so we use a
        practical approximation: for each event, count events with distinct
        values of `col` in the trailing window for the same user.

        For the scale we're at (~50K events), we use a collected-list approach.
        """
        # Simpler approach: use group_by_dynamic for rolling unique counts
        # But since we need per-row values, use a struct-based approach

        # Practical: assign a "changed" flag and cumsum for approximate diversity
        df = df.with_columns(pl.col(col).shift(1).over("user_id").alias(f"_prev_{col}"))
        df = df.with_columns(
            pl.when(pl.col(f"_prev_{col}").is_null())
            .then(1)
            .when(pl.col(col) != pl.col(f"_prev_{col}"))
            .then(1)
            .otherwise(0)
            .cast(pl.Int32)
            .alias(f"_changed_{col}")
        )

        # Rolling sum of changes in window as proxy for distinct count
        df = df.with_columns(
            pl.col(f"_changed_{col}")
            .rolling_sum_by("timestamp", window_size=window, closed="left")
            .over("user_id")
            .fill_null(1)
            .clip(lower_bound=1)
            .alias(alias)
        )

        df = df.drop([f"_prev_{col}", f"_changed_{col}"])
        return df

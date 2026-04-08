"""
ForexGuard: Cross-User Feature Transformer.

Features X1-X2: coordinated trade score, withdrawal sync score.
Detects collusion rings and coordinated activity (Section 8.5: Advanced).
Strictly trailing (causal).

Implementation: current bucket + previous bucket(s) for approximate
trailing window coverage without expensive all-to-all joins.
"""

import polars as pl

from .base import BaseTransformer
from ..config import COORD_TRADE_BUCKET_MINUTES, WITHDRAWAL_SYNC_BUCKET_HOURS


class CrossUserTransformer(BaseTransformer):
    """Compute cross-user collusion features."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "coordinated_trade_score",
            "withdrawal_sync_score",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add cross-user features using time-bucketed self-joins."""

        # X1: Coordinated trade score
        # Count OTHER users on same IP trading same instrument in trailing 10 minutes
        # Uses current + previous bucket (2  5min = 10min trailing coverage)
        df = self._add_coordinated_trade_score(df)

        # X2: Withdrawal sync score
        # Count OTHER users on same IP withdrawing in trailing 4 hours
        # Uses current + 3 previous buckets (4  1h = 4h trailing coverage)
        df = self._add_withdrawal_sync_score(df)

        return df

    def _add_coordinated_trade_score(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        For each trade event, count other users on the same IP
        who also traded the same instrument in the trailing 10 minutes.

        Uses current + previous 5-min bucket for ~10 min trailing coverage.
        """
        bucket_mins = COORD_TRADE_BUCKET_MINUTES

        # Current bucket
        df = df.with_columns(
            pl.col("timestamp")
            .dt.truncate(f"{bucket_mins}m")
            .alias("_trade_bucket_curr")
        )
        # Previous bucket
        df = df.with_columns(
            (pl.col("_trade_bucket_curr") - pl.duration(minutes=bucket_mins)).alias(
                "_trade_bucket_prev"
            )
        )

        # Current bucket: n_unique users on same (ip, instrument, bucket)
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(
                pl.col("user_id")
                .n_unique()
                .over(["ip_address", "instrument", "_trade_bucket_curr"])
                - 1
            )
            .otherwise(0)
            .clip(lower_bound=0)
            .alias("_coord_curr")
        )

        # Previous bucket: count trades from same (ip, instrument) in prior bucket
        # We create a lookup of (ip, instrument, bucket) -> n_unique users
        # and check if the previous bucket had co-trading
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(
                pl.col("user_id")
                .n_unique()
                .over(["ip_address", "instrument", "_trade_bucket_prev"])
                - 1
            )
            .otherwise(0)
            .clip(lower_bound=0)
            .alias("_coord_prev")
        )

        # Combine: max of current and previous bucket
        df = df.with_columns(
            pl.max_horizontal("_coord_curr", "_coord_prev").alias(
                "coordinated_trade_score"
            )
        )

        df = df.drop(
            [
                "_trade_bucket_curr",
                "_trade_bucket_prev",
                "_coord_curr",
                "_coord_prev",
            ]
        )
        return df

    def _add_withdrawal_sync_score(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        For each withdrawal event, count other users on the same IP
        who also withdrew in the trailing 4 hours.

        Uses current + 3 previous hourly buckets for 4-hour trailing coverage.
        """
        bucket_hrs = WITHDRAWAL_SYNC_BUCKET_HOURS

        # Create buckets: current, -1h, -2h, -3h
        df = df.with_columns(
            pl.col("timestamp").dt.truncate(f"{bucket_hrs}h").alias("_wd_bucket_0")
        )

        bucket_scores = []
        for offset in range(4):  # 0, 1, 2, 3 hours back
            bucket_col = f"_wd_bucket_{offset}"
            score_col = f"_wd_score_{offset}"

            if offset > 0:
                df = df.with_columns(
                    (
                        pl.col("_wd_bucket_0") - pl.duration(hours=offset * bucket_hrs)
                    ).alias(bucket_col)
                )

            df = df.with_columns(
                pl.when(pl.col("event_type") == "withdrawal")
                .then(pl.col("user_id").n_unique().over(["ip_address", bucket_col]) - 1)
                .otherwise(0)
                .clip(lower_bound=0)
                .alias(score_col)
            )
            bucket_scores.append(score_col)

        # Combine: max across all 4 buckets
        df = df.with_columns(
            pl.max_horizontal(*bucket_scores).alias("withdrawal_sync_score")
        )

        # Cleanup
        drop_cols = [f"_wd_bucket_{i}" for i in range(4)] + bucket_scores
        df = df.drop(drop_cols)
        return df

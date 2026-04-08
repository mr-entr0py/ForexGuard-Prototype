"""
ForexGuard: Financial Feature Transformer.

Features FN1-FN9: deposit/withdrawal patterns, threshold analysis,
balance velocity, dormancy interactions.
"""

import polars as pl

from .base import BaseTransformer
from ..config import EPSILON, REPORTING_THRESHOLD, BONUS_DEPOSIT_THRESHOLD


class FinancialTransformer(BaseTransformer):
    """Compute financial behavior features."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "deposit_withdrawal_ratio_24h",
            "deposits_near_threshold_24h",
            "deposit_to_trade_ratio_24h",
            "net_balance_change_24h",
            "max_single_deposit_vs_avg",
            "max_single_withdrawal_vs_avg",
            "withdrawal_after_dormancy",
            "deposit_at_bonus_threshold",
            "kyc_changes_before_withdrawal_24h",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add financial features."""

        # Requires deposit_sum_24h and withdrawal_sum_24h from RollingStatsTransformer

        # FN1: Deposit / withdrawal ratio (24h)
        df = df.with_columns(
            (
                pl.col("deposit_sum_24h") / (pl.col("withdrawal_sum_24h") + EPSILON)
            ).alias("deposit_withdrawal_ratio_24h")
        )

        # FN2: Deposits near reporting threshold in trailing 24h
        # Flag current deposit as near-threshold, then rolling sum
        df = df.with_columns(
            pl.when(
                (pl.col("event_type") == "deposit")
                & (pl.col("amount") >= REPORTING_THRESHOLD * 0.9)
                & (pl.col("amount") < REPORTING_THRESHOLD)
            )
            .then(1)
            .otherwise(0)
            .cast(pl.Int32)
            .alias("_near_threshold_flag")
        )
        df = df.with_columns(
            pl.col("_near_threshold_flag")
            .rolling_sum_by("timestamp", window_size="24h", closed="left")
            .over("user_id")
            .fill_null(0)
            .alias("deposits_near_threshold_24h")
        )

        # FN3: Deposit-to-trade ratio (24h)
        # Count deposits and trades in trailing 24h
        df = df.with_columns(
            [
                pl.when(pl.col("event_type") == "deposit")
                .then(1)
                .otherwise(0)
                .cast(pl.Int32)
                .alias("_is_deposit"),
                pl.when(pl.col("event_type") == "trade")
                .then(1)
                .otherwise(0)
                .cast(pl.Int32)
                .alias("_is_trade"),
            ]
        )
        df = df.with_columns(
            [
                pl.col("_is_deposit")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("_deposit_count_24h"),
                pl.col("_is_trade")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("_trade_count_24h"),
            ]
        )
        df = df.with_columns(
            (
                pl.col("_deposit_count_24h").cast(pl.Float64)
                / (pl.col("_trade_count_24h").cast(pl.Float64) + EPSILON)
            ).alias("deposit_to_trade_ratio_24h")
        )

        # FN4: Net balance change (24h)
        df = df.with_columns(
            (pl.col("deposit_sum_24h") - pl.col("withdrawal_sum_24h")).alias(
                "net_balance_change_24h"
            )
        )

        # FN5: Max single deposit vs user average
        df = df.with_columns(
            pl.when(pl.col("event_type") == "deposit")
            .then(pl.col("amount").fill_null(0.0))
            .otherwise(0.0)
            .alias("_deposit_amt_event")
        )
        df = df.with_columns(
            [
                pl.col("_deposit_amt_event")
                .rolling_max_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_max_deposit_24h"),
                pl.col("_deposit_amt_event")
                .rolling_mean_by("timestamp", window_size="7d", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_avg_deposit_7d"),
            ]
        )
        df = df.with_columns(
            (pl.col("_max_deposit_24h") / (pl.col("_avg_deposit_7d") + EPSILON))
            .clip(upper_bound=100.0)
            .fill_null(1.0)
            .alias("max_single_deposit_vs_avg")
        )

        # FN6: Max single withdrawal vs user average
        df = df.with_columns(
            pl.when(pl.col("event_type") == "withdrawal")
            .then(pl.col("amount").fill_null(0.0))
            .otherwise(0.0)
            .alias("_withdrawal_amt_event")
        )
        df = df.with_columns(
            [
                pl.col("_withdrawal_amt_event")
                .rolling_max_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_max_withdrawal_24h"),
                pl.col("_withdrawal_amt_event")
                .rolling_mean_by("timestamp", window_size="7d", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_avg_withdrawal_7d"),
            ]
        )
        df = df.with_columns(
            (pl.col("_max_withdrawal_24h") / (pl.col("_avg_withdrawal_7d") + EPSILON))
            .clip(upper_bound=100.0)
            .fill_null(1.0)
            .alias("max_single_withdrawal_vs_avg")
        )

        # FN7: Withdrawal after dormancy (interaction: amount  days since last login)
        df = df.with_columns(
            pl.when(pl.col("event_type") == "withdrawal")
            .then(
                pl.col("amount").fill_null(0.0)
                * (pl.col("age_since_last_login_h") / 24.0)
            )
            .otherwise(0.0)
            .alias("withdrawal_after_dormancy")
        )

        # FN8: Deposit at bonus threshold (event-level binary)
        df = df.with_columns(
            pl.when(
                (pl.col("event_type") == "deposit")
                & (pl.col("amount") >= BONUS_DEPOSIT_THRESHOLD * 0.95)
                & (pl.col("amount") <= BONUS_DEPOSIT_THRESHOLD * 1.05)
            )
            .then(1)
            .otherwise(0)
            .cast(pl.Int8)
            .alias("deposit_at_bonus_threshold")
        )

        # FN9: KYC/profile changes before withdrawal (trailing 24h)
        df = df.with_columns(
            pl.when(pl.col("event_type").is_in(["kyc_change", "profile_update"]))
            .then(1)
            .otherwise(0)
            .cast(pl.Int32)
            .alias("_kyc_flag")
        )
        df = df.with_columns(
            pl.col("_kyc_flag")
            .rolling_sum_by("timestamp", window_size="24h", closed="left")
            .over("user_id")
            .fill_null(0)
            .alias("kyc_changes_before_withdrawal_24h")
        )

        # Drop temp columns
        temp_cols = [
            "_near_threshold_flag",
            "_is_deposit",
            "_is_trade",
            "_deposit_count_24h",
            "_trade_count_24h",
            "_deposit_amt_event",
            "_max_deposit_24h",
            "_avg_deposit_7d",
            "_withdrawal_amt_event",
            "_max_withdrawal_24h",
            "_avg_withdrawal_7d",
            "_kyc_flag",
        ]
        df = df.drop(temp_cols)

        return df

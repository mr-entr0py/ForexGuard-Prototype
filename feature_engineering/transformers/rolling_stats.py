"""
ForexGuard: Rolling Statistics Transformer.

Features R1-R18: multi-window rolling aggregates.
Classical (mean, std, z-score) + robust (median, IQR).
Windows: 1h, 24h, 7d: selective assignment.

Implementation note: Polars rolling_*_by requires the value column to
have the same length as the `by` column within each group. We work
around this by creating explicit 1-valued columns for counting.
"""

import polars as pl

from .base import BaseTransformer
from ..config import EPSILON


class RollingStatsTransformer(BaseTransformer):
    """Compute rolling statistical window features per user."""

    @property
    def feature_names(self) -> list[str]:
        return [
            "event_count_1h",
            "event_count_24h",
            "trade_volume_mean_24h",
            "trade_volume_std_24h",
            "trade_volume_zscore_24h",
            "trade_volume_median_24h",
            "trade_volume_iqr_24h",
            "trade_volume_mean_7d",
            "trade_volume_zscore_7d",
            "deposit_sum_24h",
            "deposit_mean_24h",
            "deposit_median_24h",
            "withdrawal_sum_24h",
            "withdrawal_mean_24h",
            "pnl_mean_24h",
            "pnl_std_24h",
            "pnl_mean_7d",
            "pnl_std_7d",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add rolling statistical features."""

        # Create a ones column for event counting
        df = df.with_columns(pl.lit(1).cast(pl.Int32).alias("_ones"))

        # --- Event counts ---
        df = df.with_columns(
            [
                pl.col("_ones")
                .rolling_sum_by("timestamp", window_size="1h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("event_count_1h"),
                pl.col("_ones")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("event_count_24h"),
            ]
        )

        # --- Trade volume (lot_size) ---
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(pl.col("lot_size").fill_null(0.0))
            .otherwise(0.0)
            .alias("_trade_lot")
        )

        # 24h mean/std/zscore + median/iqr
        df = df.with_columns(
            [
                pl.col("_trade_lot")
                .rolling_mean_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("trade_volume_mean_24h"),
                pl.col("_trade_lot")
                .rolling_std_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("trade_volume_std_24h"),
                pl.col("_trade_lot")
                .rolling_median_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("trade_volume_median_24h"),
                pl.col("_trade_lot")
                .rolling_quantile_by(
                    "timestamp", window_size="24h", quantile=0.75, closed="left"
                )
                .over("user_id")
                .fill_null(0.0)
                .alias("_tv_p75"),
                pl.col("_trade_lot")
                .rolling_quantile_by(
                    "timestamp", window_size="24h", quantile=0.25, closed="left"
                )
                .over("user_id")
                .fill_null(0.0)
                .alias("_tv_p25"),
            ]
        )

        # Derived: zscore, iqr
        df = df.with_columns(
            [
                (
                    (pl.col("_trade_lot") - pl.col("trade_volume_mean_24h"))
                    / (pl.col("trade_volume_std_24h") + EPSILON)
                )
                .fill_null(0.0)
                .alias("trade_volume_zscore_24h"),
                (pl.col("_tv_p75") - pl.col("_tv_p25")).alias("trade_volume_iqr_24h"),
            ]
        )

        # 7d mean + zscore
        df = df.with_columns(
            [
                pl.col("_trade_lot")
                .rolling_mean_by("timestamp", window_size="7d", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("trade_volume_mean_7d"),
                pl.col("_trade_lot")
                .rolling_std_by("timestamp", window_size="7d", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_tv_std_7d"),
            ]
        )
        df = df.with_columns(
            (
                (pl.col("_trade_lot") - pl.col("trade_volume_mean_7d"))
                / (pl.col("_tv_std_7d") + EPSILON)
            )
            .fill_null(0.0)
            .alias("trade_volume_zscore_7d")
        )

        # --- Deposits ---
        df = df.with_columns(
            pl.when(pl.col("event_type") == "deposit")
            .then(pl.col("amount").fill_null(0.0))
            .otherwise(0.0)
            .alias("_deposit_amt")
        )
        df = df.with_columns(
            [
                pl.col("_deposit_amt")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("deposit_sum_24h"),
                pl.col("_deposit_amt")
                .rolling_mean_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("deposit_mean_24h"),
                pl.col("_deposit_amt")
                .rolling_median_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("deposit_median_24h"),
            ]
        )

        # --- Withdrawals ---
        df = df.with_columns(
            pl.when(pl.col("event_type") == "withdrawal")
            .then(pl.col("amount").fill_null(0.0))
            .otherwise(0.0)
            .alias("_withdrawal_amt")
        )
        df = df.with_columns(
            [
                pl.col("_withdrawal_amt")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("withdrawal_sum_24h"),
                pl.col("_withdrawal_amt")
                .rolling_mean_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("withdrawal_mean_24h"),
            ]
        )

        # --- PnL ---
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(pl.col("pnl").fill_null(0.0))
            .otherwise(0.0)
            .alias("_trade_pnl")
        )
        df = df.with_columns(
            [
                pl.col("_trade_pnl")
                .rolling_mean_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("pnl_mean_24h"),
                pl.col("_trade_pnl")
                .rolling_std_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("pnl_std_24h"),
                pl.col("_trade_pnl")
                .rolling_mean_by("timestamp", window_size="7d", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("pnl_mean_7d"),
                pl.col("_trade_pnl")
                .rolling_std_by("timestamp", window_size="7d", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("pnl_std_7d"),
            ]
        )

        # Drop temp columns
        df = df.drop(
            [
                "_ones",
                "_trade_lot",
                "_deposit_amt",
                "_withdrawal_amt",
                "_trade_pnl",
                "_tv_p75",
                "_tv_p25",
                "_tv_std_7d",
            ]
        )

        return df

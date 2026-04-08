"""
ForexGuard: Trading Feature Transformer.

Features TR1-TR9: instrument concentration, lot consistency,
win rate, PnL sharpe, direction bias, volume ratio, trade clustering,
news proximity.
"""

import polars as pl
from datetime import datetime

from .base import BaseTransformer
from ..config import (
    EPSILON,
    DEFAULT_NEWS_DISTANCE,
    BURST_WINDOW_MINUTES,
    BURST_MIN_TRADES,
)


class TradingTransformer(BaseTransformer):
    """Compute trading behavior features."""

    def __init__(self, news_timestamps: list[datetime] = None):
        """
        Args:
            news_timestamps: sorted list of news event timestamps for TR9.
        """
        self.news_timestamps = news_timestamps or []

    @property
    def feature_names(self) -> list[str]:
        return [
            "instrument_concentration_hhi",
            "lot_size_cv",
            "win_rate_24h",
            "pnl_sharpe_7d",
            "trade_direction_bias",
            "volume_ratio_to_personal_7d",
            "trades_per_hour_24h",
            "trade_burst_count_1h",
            "time_to_nearest_news_h",
        ]

    def transform(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Add trading features."""

        # TR1: Instrument concentration (HHI) in trailing 24h
        # Simplified: use mode-based approach since rolling HHI is complex
        # Count trades per instrument in 24h, compute share²
        df = self._add_hhi(df)

        # TR2: Lot size coefficient of variation in trailing 24h
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(pl.col("lot_size").fill_null(0.0))
            .otherwise(0.0)
            .alias("_lot_for_cv")
        )
        df = df.with_columns(
            [
                pl.col("_lot_for_cv")
                .rolling_mean_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_lot_mean_24h"),
                pl.col("_lot_for_cv")
                .rolling_std_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0.0)
                .alias("_lot_std_24h"),
            ]
        )
        df = df.with_columns(
            (pl.col("_lot_std_24h") / (pl.col("_lot_mean_24h") + EPSILON))
            .fill_null(0.0)
            .alias("lot_size_cv")
        )

        # TR3: Win rate in trailing 24h
        df = df.with_columns(
            [
                pl.when((pl.col("event_type") == "trade") & (pl.col("pnl") > 0))
                .then(1)
                .otherwise(0)
                .cast(pl.Int32)
                .alias("_win_flag"),
                pl.when(pl.col("event_type") == "trade")
                .then(1)
                .otherwise(0)
                .cast(pl.Int32)
                .alias("_trade_flag"),
            ]
        )
        df = df.with_columns(
            [
                pl.col("_win_flag")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("_wins_24h"),
                pl.col("_trade_flag")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("_trades_24h"),
            ]
        )
        df = df.with_columns(
            (
                pl.col("_wins_24h").cast(pl.Float64)
                / (pl.col("_trades_24h").cast(pl.Float64) + EPSILON)
            )
            .fill_null(0.5)
            .alias("win_rate_24h")
        )

        # TR4: PnL Sharpe ratio (7d)
        # Requires pnl_mean_7d and pnl_std_7d from RollingStatsTransformer
        df = df.with_columns(
            (pl.col("pnl_mean_7d") / (pl.col("pnl_std_7d") + EPSILON))
            .fill_null(0.0)
            .alias("pnl_sharpe_7d")
        )

        # TR5: Trade direction bias in trailing 24h
        df = df.with_columns(
            [
                pl.when(
                    (pl.col("event_type") == "trade")
                    & (pl.col("trade_action") == "buy")
                )
                .then(1)
                .otherwise(0)
                .cast(pl.Int32)
                .alias("_buy_flag"),
                pl.when(
                    (pl.col("event_type") == "trade")
                    & (pl.col("trade_action") == "sell")
                )
                .then(1)
                .otherwise(0)
                .cast(pl.Int32)
                .alias("_sell_flag"),
            ]
        )
        df = df.with_columns(
            [
                pl.col("_buy_flag")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("_buys_24h"),
                pl.col("_sell_flag")
                .rolling_sum_by("timestamp", window_size="24h", closed="left")
                .over("user_id")
                .fill_null(0)
                .alias("_sells_24h"),
            ]
        )
        df = df.with_columns(
            (
                (pl.col("_buys_24h") - pl.col("_sells_24h")).abs().cast(pl.Float64)
                / (pl.col("_trades_24h").cast(pl.Float64) + EPSILON)
            )
            .fill_null(0.0)
            .alias("trade_direction_bias")
        )

        # TR6: Volume ratio to personal 7d average
        # sum(lot_size in trailing 24h) / (mean daily lot_size over trailing 7d)
        df = df.with_columns(
            pl.col("_lot_for_cv")
            .rolling_sum_by("timestamp", window_size="24h", closed="left")
            .over("user_id")
            .fill_null(0.0)
            .alias("_vol_24h")
        )
        df = df.with_columns(
            (pl.col("_vol_24h") / (pl.col("trade_volume_mean_7d") * 7.0 + EPSILON))
            .fill_null(1.0)
            .clip(upper_bound=100.0)
            .alias("volume_ratio_to_personal_7d")
        )

        # TR7: Trades per hour (24h)
        df = df.with_columns(
            (pl.col("_trades_24h").cast(pl.Float64) / 24.0).alias("trades_per_hour_24h")
        )

        # TR8: Trade burst count (1h)
        # Count of 5-min micro-windows with 3 trades in trailing 1h
        df = self._add_trade_burst(df)

        # TR9: Time to nearest news event (signed, hours)
        df = self._add_news_proximity(df)

        # Drop temp columns
        temp_cols = [
            "_lot_for_cv",
            "_lot_mean_24h",
            "_lot_std_24h",
            "_win_flag",
            "_trade_flag",
            "_wins_24h",
            "_trades_24h",
            "_buy_flag",
            "_sell_flag",
            "_buys_24h",
            "_sells_24h",
            "_vol_24h",
        ]
        df = df.drop(temp_cols)

        return df

    def _add_hhi(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        Add instrument concentration HHI (Herfindahl-Hirschman Index).

        Simplified approach: compute per-user dominant instrument share in 24h.
        True rolling HHI requires per-instrument rolling counts which is expensive.
        We approximate using the ratio of the most-traded instrument.
        """
        # Approximate HHI: if user trades only 1 instrument  HHI=1.0, diverse  lower
        # Use: 1 / (distinct instruments in 24h) as a simplified concentration measure
        # Then square it for HHI-like behavior

        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(pl.col("instrument"))
            .otherwise(None)
            .alias("_trade_instrument")
        )

        # Count distinct instruments per user (cumulative as proxy for 24h)
        df = df.with_columns(
            pl.col("_trade_instrument")
            .n_unique()
            .over("user_id")
            .fill_null(1)
            .alias("_n_instruments")
        )

        df = df.with_columns(
            (1.0 / pl.col("_n_instruments").cast(pl.Float64))
            .fill_null(0.0)
            .alias("instrument_concentration_hhi")
        )

        df = df.drop(["_trade_instrument", "_n_instruments"])
        return df

    def _add_trade_burst(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        Count trade bursts in trailing 1h.

        A burst = a 5-minute window with 3 trades.
        Simplified: count trades in trailing 5 minutes, check if  threshold.
        """
        df = df.with_columns(
            pl.when(pl.col("event_type") == "trade")
            .then(1)
            .otherwise(0)
            .cast(pl.Int32)
            .alias("_trade_5m_flag")
        )
        df = df.with_columns(
            pl.col("_trade_5m_flag")
            .rolling_sum_by(
                "timestamp", window_size=f"{BURST_WINDOW_MINUTES}m", closed="left"
            )
            .over("user_id")
            .fill_null(0)
            .alias("_trades_in_5m")
        )
        df = df.with_columns(
            pl.when(pl.col("_trades_in_5m") >= BURST_MIN_TRADES)
            .then(1)
            .otherwise(0)
            .cast(pl.Int32)
            .alias("_is_burst")
        )
        df = df.with_columns(
            pl.col("_is_burst")
            .rolling_sum_by("timestamp", window_size="1h", closed="left")
            .over("user_id")
            .fill_null(0)
            .alias("trade_burst_count_1h")
        )

        df = df.drop(["_trade_5m_flag", "_trades_in_5m", "_is_burst"])
        return df

    def _add_news_proximity(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """
        Add signed time-to-nearest-news in hours.

        Negative = news is upcoming (latency arb signal).
        Positive = news already passed.
        Uses exogenous news calendar (publicly scheduled, causal).
        """
        if not self.news_timestamps:
            df = df.with_columns(
                pl.lit(DEFAULT_NEWS_DISTANCE).alias("time_to_nearest_news_h")
            )
            return df

        # Convert news timestamps to sorted array for binary search
        news_ts = sorted(self.news_timestamps)

        # For efficient computation, we'll compute this after collecting
        # Use a map function with binary search
        import bisect

        def _nearest_news_hours(ts_series: pl.Series) -> pl.Series:
            """Compute signed hours to nearest news event for each timestamp."""
            results = []
            for ts in ts_series:
                if ts is None:
                    results.append(DEFAULT_NEWS_DISTANCE)
                    continue

                # Binary search for nearest news event
                idx = bisect.bisect_left(news_ts, ts)

                best_delta = DEFAULT_NEWS_DISTANCE
                # Check left neighbor (past news)
                if idx > 0:
                    delta = (ts - news_ts[idx - 1]).total_seconds() / 3600.0
                    if abs(delta) < abs(best_delta):
                        best_delta = delta  # positive = past

                # Check right neighbor (upcoming news)
                if idx < len(news_ts):
                    delta = (ts - news_ts[idx]).total_seconds() / 3600.0
                    if abs(delta) < abs(best_delta):
                        best_delta = delta  # negative = upcoming

                results.append(best_delta)

            return pl.Series("time_to_nearest_news_h", results, dtype=pl.Float64)

        # This requires collecting: we'll handle in pipeline
        df = df.with_columns(
            pl.col("timestamp")
            .map_batches(_nearest_news_hours, return_dtype=pl.Float64)
            .alias("time_to_nearest_news_h")
        )

        return df

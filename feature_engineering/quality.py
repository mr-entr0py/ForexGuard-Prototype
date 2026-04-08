"""
ForexGuard: Feature Quality Checks.

Quick validation: null rates, finite checks, coverage report.
Timeboxed to 20 minutes of implementation: keep it lean.
"""

import polars as pl


def run_quality_checks(
    event_df: pl.DataFrame,
    session_df: pl.DataFrame,
    user_window_df: pl.DataFrame,
) -> dict:
    """
    Run quality checks on all three feature artifacts.

    Returns dict with check results for logging.
    """
    results = {}

    print("\n Feature Quality Report")
    print("=" * 60)

    # --- Event features ---
    print("\n  [Event Features]")
    results["event"] = _check_df(event_df, "event_features")

    # --- Session features ---
    print("\n  [Session Features]")
    results["session"] = _check_df(session_df, "session_features")

    # --- User-window features ---
    print("\n  [User-Window Features]")
    results["user_window"] = _check_df(user_window_df, "user_window_features")

    # --- Leakage check ---
    print("\n  [Leakage Check]")
    leakage_cols = {
        "is_anomaly",
        "anomaly_type",
        "episode_id",
        "severity",
        "severity_score",
    }
    for name, df in [
        ("event", event_df),
        ("session", session_df),
        ("user_window", user_window_df),
    ]:
        found = leakage_cols.intersection(set(df.columns))
        if found:
            print(f"   FAIL: Label columns found in {name}: {found}")
            results["leakage"] = False
        else:
            pass  # Silent pass
    if "leakage" not in results:
        print("   PASS: No label columns in any feature artifact")
        results["leakage"] = True

    # --- Finite check ---
    print("\n  [Finite Check]")
    all_finite = True
    for name, df in [
        ("event", event_df),
        ("session", session_df),
        ("user_window", user_window_df),
    ]:
        numeric_cols = [
            c for c in df.columns if df[c].dtype in (pl.Float64, pl.Float32)
        ]
        for col in numeric_cols:
            inf_count = df.filter(pl.col(col).is_infinite()).height
            if inf_count > 0:
                print(f"   FAIL: {name}.{col} has {inf_count} infinite values")
                all_finite = False
    if all_finite:
        print("   PASS: All numeric columns are finite")
    results["finite"] = all_finite

    # --- Grid completeness check ---
    print("\n  [Grid Completeness]")
    from .config import TOTAL_USERS, SIMULATION_DAYS

    expected_uw_rows = TOTAL_USERS * SIMULATION_DAYS
    actual_uw_rows = user_window_df.height
    if actual_uw_rows == expected_uw_rows:
        print(
            f"   PASS: User-window has {actual_uw_rows:,} rows ({TOTAL_USERS} users  {SIMULATION_DAYS} days)"
        )
        results["grid_complete"] = True
    else:
        print(
            f"   FAIL: User-window has {actual_uw_rows:,} rows, expected {expected_uw_rows:,}"
        )
        results["grid_complete"] = False

    print("\n" + "=" * 60)

    return results


def _check_df(df: pl.DataFrame, name: str) -> dict:
    """Check a single DataFrame for null rates and coverage."""
    info = {
        "rows": df.height,
        "columns": len(df.columns),
    }

    print(f"    Shape: {df.height:,} rows  {len(df.columns)} columns")

    # Null rate per column (show only columns with >0% nulls)
    null_cols = []
    for col in df.columns:
        null_count = df[col].null_count()
        if null_count > 0:
            rate = null_count / df.height
            null_cols.append((col, rate))

    if null_cols:
        print(f"    Columns with nulls ({len(null_cols)}):")
        for col, rate in sorted(null_cols, key=lambda x: -x[1])[:10]:
            print(f"      {col}: {rate:.1%} null")
    else:
        print("     Zero null columns")

    info["null_columns"] = len(null_cols)
    return info

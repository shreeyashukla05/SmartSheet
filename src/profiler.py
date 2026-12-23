"""Data profiling module for SmartSheet.

Analyzes a Pandas DataFrame and produces a structured summary covering
dataset dimensions, missing values, duplicates, column metadata, and
descriptive statistics for numerical columns.
"""

from typing import Any
import pandas as pd


def _build_column_summary(
    column_names: list[str],
    data_types: dict[str, str],
    missing_counts: dict[str, int],
    missing_percentages: dict[str, float],
    unique_values: dict[str, int],
) -> pd.DataFrame:
    """Combine per-column profiling metrics into a single summary DataFrame."""
    rows = []
    for col_name in column_names:
        rows.append(
            {
                "Column Name": col_name,
                "Data Type": data_types[col_name],
                "Missing Count": missing_counts[col_name],
                "Missing (%)": missing_percentages[col_name],
                "Unique Values": unique_values[col_name],
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "Column Name",
                "Data Type",
                "Missing Count",
                "Missing (%)",
                "Unique Values",
            ]
        )

    return pd.DataFrame(rows)


def _compute_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for numerical columns in a DataFrame."""
    if df.empty:
        return pd.DataFrame()

    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()

    # Replace +/- inf with NaN locally so mean/std/quantiles are never poisoned
    finite_df = numeric_df.replace([float("inf"), float("-inf")], float("nan"))
    return finite_df.describe()


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze a Pandas DataFrame and return a structured profiling report.

    Args:
        df: The input Pandas DataFrame to profile.

    Returns:
        A dictionary containing dataset overview counts, per-column statistics,
        a combined column summary table, and numerical descriptive statistics.

    Raises:
        TypeError: If ``df`` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )

    total_rows, total_columns = df.shape
    column_names = [str(col) for col in df.columns]

    # Work on a copy with stringified column names so duplicate/non-string headers stay safe
    working_df = df.copy()
    working_df.columns = column_names

    # Handle completely empty or zero-row DataFrames without division-by-zero errors
    is_empty = total_rows == 0 or total_columns == 0
    duplicate_rows = int(working_df.duplicated().sum()) if not is_empty else 0

    missing_counts: dict[str, int] = {}
    missing_percentages: dict[str, float] = {}
    data_types: dict[str, str] = {}
    unique_values: dict[str, int] = {}

    for index, col_name in enumerate(column_names):
        # Index by position so duplicate column names are still handled safely
        col_series = working_df.iloc[:, index]
        missing_count = int(col_series.isna().sum())
        missing_pct = (
            round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        )

        missing_counts[col_name] = missing_count
        missing_percentages[col_name] = missing_pct
        data_types[col_name] = str(col_series.dtype)
        unique_values[col_name] = int(col_series.nunique(dropna=True))

    total_missing_values = sum(missing_counts.values())
    column_summary = _build_column_summary(
        column_names=column_names,
        data_types=data_types,
        missing_counts=missing_counts,
        missing_percentages=missing_percentages,
        unique_values=unique_values,
    )
    numeric_summary = _compute_numeric_summary(working_df)

    return {
        "total_rows": int(total_rows),
        "total_columns": int(total_columns),
        "total_missing_values": int(total_missing_values),
        "missing_values_count": missing_counts,
        "missing_values_percentage": missing_percentages,
        "duplicate_rows": duplicate_rows,
        "column_names": column_names,
        "data_types": data_types,
        "unique_values": unique_values,
        "column_summary": column_summary,
        "numeric_summary": numeric_summary,
        "is_empty": is_empty,
    }

"""Data cleaning module for SmartSheet.

Provides modular, non-destructive functions for missing value handling,
duplicate removal, text standardization, column management, and safe data
type conversion on Pandas DataFrames.
"""

from typing import Any
import numpy as np
import pandas as pd


SUPPORTED_NUMERIC_FILL_STRATEGIES = {"mean", "median", "custom"}
SUPPORTED_CATEGORICAL_FILL_STRATEGIES = {"mode", "custom"}
SUPPORTED_TEXT_CASES = {None, "lower", "upper"}
SUPPORTED_TARGET_TYPES = {"string", "str", "integer", "int", "float", "datetime"}


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the input is a Pandas DataFrame and return a defensive copy."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )
    return df.copy()


def _validate_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    """Validate requested column names and return them as a list."""
    if columns is None:
        return list(df.columns)

    if not isinstance(columns, (list, tuple, set)):
        raise TypeError("Columns must be provided as a list, tuple, or set.")

    column_list = list(columns)
    missing_columns = [col for col in column_list if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Column(s) not found in DataFrame: {', '.join(map(str, missing_columns))}."
        )
    return column_list


# ---------------------------------------------------------------------------
# A. Missing Value Handling
# ---------------------------------------------------------------------------


def detect_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Detect missing values across the DataFrame and per column."""
    working_df = _validate_dataframe(df)
    total_rows = len(working_df)

    missing_by_column: dict[str, int] = {}
    missing_percentage_by_column: dict[str, float] = {}
    columns_with_missing: list[str] = []

    for col in working_df.columns:
        col_name = str(col)
        missing_count = int(working_df[col].isna().sum())
        missing_pct = (
            round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0
        )

        missing_by_column[col_name] = missing_count
        missing_percentage_by_column[col_name] = missing_pct
        if missing_count > 0:
            columns_with_missing.append(col_name)

    return {
        "total_missing": sum(missing_by_column.values()),
        "missing_by_column": missing_by_column,
        "missing_percentage_by_column": missing_percentage_by_column,
        "columns_with_missing": columns_with_missing,
    }


def drop_missing_rows(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Drop rows containing missing values in all or selected columns."""
    working_df = _validate_dataframe(df)
    if working_df.empty or len(working_df.columns) == 0:
        return working_df

    target_columns = _validate_columns(working_df, columns)
    if not target_columns:
        return working_df

    return working_df.dropna(subset=target_columns).reset_index(drop=True)


def fill_numeric_missing(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    strategy: str = "mean",
    custom_value: float | int | None = None,
) -> pd.DataFrame:
    """Fill missing values in numerical columns using mean, median, or custom value."""
    working_df = _validate_dataframe(df)
    if strategy not in SUPPORTED_NUMERIC_FILL_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Choose from 'mean', 'median', or 'custom'."
        )

    if columns is None:
        target_columns = list(working_df.select_dtypes(include="number").columns)
    else:
        target_columns = _validate_columns(working_df, columns)
        for col in target_columns:
            if not pd.api.types.is_numeric_dtype(working_df[col]) or pd.api.types.is_bool_dtype(
                working_df[col]
            ):
                raise ValueError(
                    f"Column '{col}' is not numerical and cannot use numeric fill."
                )

    if working_df.empty or not target_columns:
        return working_df

    if strategy == "custom":
        if custom_value is None or isinstance(custom_value, bool) or not isinstance(
            custom_value, (int, float, np.number)
        ):
            raise ValueError(
                "A valid numeric custom_value must be provided when strategy='custom'."
            )

    for col in target_columns:
        if not working_df[col].isna().any():
            continue

        if strategy == "custom":
            fill_value = custom_value
        else:
            valid_values = working_df[col].dropna()
            # Skip columns with no valid values so we do not produce NaN or errors
            if valid_values.empty:
                continue
            fill_value = (
                float(valid_values.mean())
                if strategy == "mean"
                else float(valid_values.median())
            )

        # Promote integer columns to float when needed for a fractional fill value
        if (
            pd.api.types.is_integer_dtype(working_df[col])
            and isinstance(fill_value, float)
            and not fill_value.is_integer()
        ):
            working_df[col] = working_df[col].astype("float64")

        if isinstance(working_df[col].dtype, pd.CategoricalDtype):
            if fill_value not in working_df[col].cat.categories:
                working_df[col] = working_df[col].cat.add_categories([fill_value])

        working_df[col] = working_df[col].fillna(fill_value)

    return working_df


def fill_categorical_missing(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    strategy: str = "mode",
    custom_value: Any = None,
) -> pd.DataFrame:
    """Fill missing values in categorical/text columns using mode or custom value."""
    working_df = _validate_dataframe(df)
    if strategy not in SUPPORTED_CATEGORICAL_FILL_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Choose from 'mode' or 'custom'."
        )

    if columns is None:
        target_columns = list(working_df.select_dtypes(exclude="number").columns)
    else:
        target_columns = _validate_columns(working_df, columns)

    if working_df.empty or not target_columns:
        return working_df

    if strategy == "custom" and custom_value is None:
        raise ValueError(
            "A non-None custom_value must be provided when strategy='custom'."
        )

    for col in target_columns:
        if not working_df[col].isna().any():
            continue

        if strategy == "custom":
            fill_value = custom_value
        else:
            valid_values = working_df[col].dropna()
            # Safely skip columns that contain only missing values
            if valid_values.empty:
                continue
            modes = valid_values.mode()
            if modes.empty:
                continue
            fill_value = modes.iloc[0]

        if isinstance(working_df[col].dtype, pd.CategoricalDtype):
            if fill_value not in working_df[col].cat.categories:
                working_df[col] = working_df[col].cat.add_categories([fill_value])

        working_df[col] = working_df[col].fillna(fill_value)

    return working_df


# ---------------------------------------------------------------------------
# B. Duplicate Removal
# ---------------------------------------------------------------------------


def detect_duplicates(
    df: pd.DataFrame, subset: list[str] | None = None
) -> int:
    """Return the count of duplicate rows (excluding the first occurrence)."""
    working_df = _validate_dataframe(df)
    if working_df.empty or len(working_df.columns) == 0:
        return 0

    target_columns = _validate_columns(working_df, subset)
    if not target_columns:
        return 0

    return int(working_df.duplicated(subset=target_columns, keep="first").sum())


def remove_duplicates(
    df: pd.DataFrame, subset: list[str] | None = None
) -> tuple[pd.DataFrame, int]:
    """Remove duplicate rows while keeping the first occurrence.

    Returns:
        A tuple of (cleaned DataFrame, number of duplicate rows removed).
    """
    working_df = _validate_dataframe(df)
    if working_df.empty or len(working_df.columns) == 0:
        return working_df, 0

    target_columns = _validate_columns(working_df, subset)
    if not target_columns:
        return working_df, 0

    rows_before = len(working_df)
    cleaned_df = working_df.drop_duplicates(
        subset=target_columns, keep="first"
    ).reset_index(drop=True)
    rows_removed = rows_before - len(cleaned_df)
    return cleaned_df, int(rows_removed)


# ---------------------------------------------------------------------------
# C. Text Standardisation
# ---------------------------------------------------------------------------


def _is_text_column(series: pd.Series) -> bool:
    """Check whether a column holds text/object data (not numeric, bool, or datetime)."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    return pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)


def _transform_text_value(value: Any, strip_whitespace: bool, case: str | None) -> Any:
    """Apply whitespace stripping and casing to a single value while keeping NaNs."""
    if pd.isna(value):
        return value

    if not isinstance(value, str):
        return value

    updated = value.strip() if strip_whitespace else value
    if case == "lower":
        updated = updated.lower()
    elif case == "upper":
        updated = updated.upper()
    return updated


def standardize_text(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    strip_whitespace: bool = True,
    case: str | None = None,
) -> pd.DataFrame:
    """Trim whitespace and optionally normalize casing on text columns.

    Missing values (None, NaN, pd.NA) are always preserved.
    """
    working_df = _validate_dataframe(df)
    if case not in SUPPORTED_TEXT_CASES:
        raise ValueError(
            f"Unsupported case '{case}'. Choose from None, 'lower', or 'upper'."
        )

    if columns is None:
        target_columns = [
            col for col in working_df.columns if _is_text_column(working_df[col])
        ]
    else:
        target_columns = _validate_columns(working_df, columns)
        for col in target_columns:
            if not _is_text_column(working_df[col]):
                raise ValueError(
                    f"Column '{col}' is not a text column and cannot be standardized."
                )

    if working_df.empty or not target_columns:
        return working_df

    for col in target_columns:
        working_df[col] = working_df[col].map(
            lambda val: _transform_text_value(val, strip_whitespace, case)
        )

    return working_df


# ---------------------------------------------------------------------------
# D. Column Management
# ---------------------------------------------------------------------------


def rename_columns(
    df: pd.DataFrame, rename_map: dict[str, str]
) -> pd.DataFrame:
    """Rename columns safely while preventing empty or duplicate column names."""
    working_df = _validate_dataframe(df)
    if not isinstance(rename_map, dict):
        raise TypeError("rename_map must be a dictionary mapping old names to new names.")

    if not rename_map:
        return working_df

    _validate_columns(working_df, list(rename_map.keys()))

    cleaned_map: dict[str, str] = {}
    for old_name, new_name in rename_map.items():
        if not isinstance(new_name, str) or not new_name.strip():
            raise ValueError(
                f"New column name for '{old_name}' must be a non-empty string."
            )
        cleaned_map[old_name] = new_name.strip()

    resulting_columns = [cleaned_map.get(col, col) for col in working_df.columns]
    if len(resulting_columns) != len(set(resulting_columns)):
        raise ValueError(
            "Renaming aborted because it would create duplicate column names."
        )

    return working_df.rename(columns=cleaned_map)


def remove_columns(
    df: pd.DataFrame, columns_to_remove: list[str]
) -> pd.DataFrame:
    """Remove the selected columns from the DataFrame."""
    working_df = _validate_dataframe(df)
    target_columns = _validate_columns(working_df, columns_to_remove)
    if not target_columns:
        return working_df

    return working_df.drop(columns=target_columns)


# ---------------------------------------------------------------------------
# E. Data Type Conversion
# ---------------------------------------------------------------------------


def convert_column_type(
    df: pd.DataFrame, column: str, target_type: str
) -> pd.DataFrame:
    """Safely convert a column to string, integer, float, or datetime.

    Raises ValueError if any non-null value cannot be converted cleanly,
    preventing silent data loss.
    """
    working_df = _validate_dataframe(df)
    _validate_columns(working_df, [column])

    if not isinstance(target_type, str):
        raise TypeError("target_type must be a string.")

    normalized_type = target_type.strip().lower()
    if normalized_type not in SUPPORTED_TARGET_TYPES:
        raise ValueError(
            f"Unsupported target type '{target_type}'. "
            "Supported types are: 'string', 'integer', 'float', 'datetime'."
        )

    series = working_df[column]
    non_null_mask = series.notna()

    if normalized_type in {"string", "str"}:
        # Pandas nullable "string" dtype preserves missing values as <NA>
        working_df[column] = series.astype("string")
        return working_df

    if normalized_type == "float":
        numeric_series = pd.to_numeric(series, errors="coerce")
        failed_mask = non_null_mask & numeric_series.isna()
        if failed_mask.any():
            raise ValueError(
                f"Cannot convert column '{column}' to float: invalid numeric value(s) found."
            )
        working_df[column] = numeric_series.astype("float64")
        return working_df

    if normalized_type in {"integer", "int"}:
        numeric_series = pd.to_numeric(series, errors="coerce")
        failed_mask = non_null_mask & numeric_series.isna()
        if failed_mask.any():
            raise ValueError(
                f"Cannot convert column '{column}' to integer: invalid numeric value(s) found."
            )

        valid_numbers = numeric_series.dropna()
        if not valid_numbers.empty:
            if np.isinf(valid_numbers).any():
                raise ValueError(
                    f"Cannot convert column '{column}' to integer: infinite value(s) found."
                )
            if not (valid_numbers % 1 == 0).all():
                raise ValueError(
                    f"Cannot convert column '{column}' to integer: non-whole decimal value(s) found."
                )

        # Use nullable Int64 so missing values are preserved safely
        working_df[column] = numeric_series.astype("Int64")
        return working_df

    # Datetime conversion
    datetime_series = pd.to_datetime(series, errors="coerce")
    failed_mask = non_null_mask & datetime_series.isna()
    if failed_mask.any():
        raise ValueError(
            f"Cannot convert column '{column}' to datetime: invalid date/time value(s) found."
        )
    working_df[column] = datetime_series
    return working_df

"""Safe, production-ready CSV and Excel file loader for SmartSheet.

Handles file-size limits, empty files, unsupported extensions, corrupted
files, CSV encoding fallbacks, blank/missing headers, duplicate column names,
mixed data types, multi-sheet Excel files, and large-dataset warnings.
"""

import io
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
DEFAULT_MAX_FILE_SIZE_MB = 50
LARGE_DATASET_ROW_THRESHOLD = 100_000
CSV_ENCODING_CANDIDATES = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


class FileLoadError(ValueError):
    """Raised when an uploaded spreadsheet cannot be safely validated or loaded."""


def _normalize_column_names(raw_columns: list[Any]) -> tuple[list[str], list[str]]:
    """Normalize blank/missing headers and deduplicate repeated column names."""
    warnings: list[str] = []
    normalized: list[str] = []
    seen_counts: dict[str, int] = {}
    blank_count = 0
    duplicate_count = 0

    for idx, col in enumerate(raw_columns, start=1):
        col_text = "" if col is None or (isinstance(col, float) and np.isnan(col)) else str(col).strip()
        if not col_text or col_text.lower().startswith("unnamed:"):
            base_name = f"Column_{idx}"
            blank_count += 1
        else:
            base_name = col_text

        if base_name in seen_counts:
            seen_counts[base_name] += 1
            unique_name = f"{base_name}_{seen_counts[base_name]}"
            duplicate_count += 1
        else:
            seen_counts[base_name] = 1
            unique_name = base_name
        normalized.append(unique_name)

    if blank_count > 0:
        warnings.append(
            f"Normalized {blank_count} missing or blank column header(s) (e.g., Column_N)."
        )
    if duplicate_count > 0:
        warnings.append(
            f"Renamed {duplicate_count} duplicate column name(s) to ensure unique headers."
        )
    return normalized, warnings


def _detect_mixed_type_columns(df: pd.DataFrame) -> list[str]:
    """Return object/text columns containing more than one Python scalar type."""
    mixed_cols: list[str] = []
    for col in df.columns:
        series = df[col]
        if not pd.api.types.is_object_dtype(series):
            continue
        sample = series.dropna()
        if sample.empty:
            continue
        # Sample up to 1,000 rows for speed on large datasets
        if len(sample) > 1000:
            sample = sample.iloc[:1000]
        types = {type(val) for val in sample.tolist()}
        if len(types) > 1:
            mixed_cols.append(str(col))
    return mixed_cols


def _detect_infinite_values(df: pd.DataFrame) -> int:
    """Count +/- infinite values across numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return 0
    total_inf = 0
    for col in numeric_df.columns:
        series = numeric_df[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        try:
            total_inf += int(np.isinf(series.to_numpy(dtype="float64", na_value=np.nan)).sum())
        except (TypeError, ValueError):
            continue
    return total_inf


def inspect_excel_sheets(raw_bytes: bytes, filename: str) -> list[str]:
    """Return worksheet names from an Excel file's bytes, or raise FileLoadError."""
    ext = Path(filename).suffix.lower()
    if ext not in {".xlsx", ".xls"}:
        return []
    if not raw_bytes:
        raise FileLoadError(f"The uploaded file '{filename}' is empty (0 bytes).")
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        with pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine) as excel_file:
            sheets = list(excel_file.sheet_names)
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise FileLoadError(
            f"Could not read Excel file '{filename}'. The file may be corrupted or invalid."
        ) from exc
    except Exception as exc:
        raise FileLoadError(
            f"Could not open Excel file '{filename}': {exc}"
        ) from exc

    if not sheets:
        raise FileLoadError(f"The Excel file '{filename}' contains no worksheets.")
    return sheets


def load_spreadsheet_bytes(
    raw_bytes: bytes,
    filename: str,
    sheet_name: str | int = 0,
    max_file_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> dict[str, Any]:
    """Validate and safely load CSV, XLSX, or XLS bytes into a DataFrame.

    Returns a dictionary with:
    - ``df``: Loaded Pandas DataFrame (with normalized, unique headers)
    - ``warnings``: List of non-fatal data-quality warnings
    - ``encoding``: Encoding used for CSV files (None for Excel)
    - ``sheet_names``: Worksheet names for Excel files (empty for CSV)
    - ``selected_sheet``: Active sheet name (None for CSV)
    """
    if not filename or not isinstance(filename, str):
        raise FileLoadError("Invalid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise FileLoadError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload one of: {allowed}."
        )

    if raw_bytes is None or len(raw_bytes) == 0:
        raise FileLoadError(f"The uploaded file '{filename}' is empty (0 bytes).")

    max_bytes = int(max_file_size_mb * 1024 * 1024)
    if len(raw_bytes) > max_bytes:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise FileLoadError(
            f"File '{filename}' ({size_mb:.1f} MB) exceeds the {max_file_size_mb:.0f} MB upload limit."
        )

    warnings: list[str] = []
    encoding_used: str | None = None
    sheet_names: list[str] = []
    selected_sheet: str | None = None

    if ext == ".csv":
        df: pd.DataFrame | None = None
        last_decode_err: Exception | None = None

        for encoding in CSV_ENCODING_CANDIDATES:
            try:
                df = pd.read_csv(
                    io.BytesIO(raw_bytes),
                    encoding=encoding,
                    low_memory=False,
                )
                encoding_used = encoding
                if encoding not in {"utf-8", "utf-8-sig"}:
                    warnings.append(
                        f"CSV was decoded using '{encoding}' fallback encoding."
                    )
                break
            except UnicodeDecodeError as exc:
                last_decode_err = exc
                continue
            except pd.errors.EmptyDataError as exc:
                raise FileLoadError(
                    f"The CSV file '{filename}' contains no readable data or headers."
                ) from exc
            except pd.errors.ParserError as exc:
                raise FileLoadError(
                    f"The CSV file '{filename}' appears corrupted or malformed: {exc}"
                ) from exc
            except Exception as exc:
                raise FileLoadError(
                    f"Could not read CSV file '{filename}': {exc}"
                ) from exc

        if df is None:
            raise FileLoadError(
                f"Could not decode CSV file '{filename}' with supported encodings "
                f"({', '.join(CSV_ENCODING_CANDIDATES)})."
            ) from last_decode_err
    else:
        sheet_names = inspect_excel_sheets(raw_bytes, filename)
        if isinstance(sheet_name, int):
            if sheet_name < 0 or sheet_name >= len(sheet_names):
                raise FileLoadError(f"Sheet index {sheet_name} is out of range.")
            selected_sheet = sheet_names[sheet_name]
        else:
            if sheet_name not in sheet_names:
                raise FileLoadError(
                    f"Sheet '{sheet_name}' was not found in '{filename}'."
                )
            selected_sheet = sheet_name

        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        try:
            df = pd.read_excel(
                io.BytesIO(raw_bytes),
                sheet_name=selected_sheet,
                engine=engine,
            )
        except (zipfile.BadZipFile, ValueError, OSError) as exc:
            raise FileLoadError(
                f"Could not read Excel sheet '{selected_sheet}' from '{filename}'. "
                "The file may be corrupted."
            ) from exc
        except Exception as exc:
            raise FileLoadError(
                f"Could not parse Excel file '{filename}': {exc}"
            ) from exc

    # Normalize blank/duplicate headers safely
    normalized_cols, header_warnings = _normalize_column_names(list(df.columns))
    df.columns = normalized_cols
    warnings.extend(header_warnings)

    if df.empty and df.shape[1] == 0:
        raise FileLoadError(f"The uploaded file '{filename}' contains no columns or rows.")
    if df.empty:
        warnings.append("This file contains column headers but 0 data rows.")

    if len(df) >= LARGE_DATASET_ROW_THRESHOLD:
        warnings.append(
            f"Large dataset detected ({len(df):,} rows). Charting and Excel export may take longer."
        )

    mixed_cols = _detect_mixed_type_columns(df)
    if mixed_cols:
        preview = ", ".join(mixed_cols[:5])
        suffix = "..." if len(mixed_cols) > 5 else ""
        warnings.append(
            f"Mixed data types detected in column(s): {preview}{suffix}."
        )

    inf_count = _detect_infinite_values(df)
    if inf_count > 0:
        warnings.append(
            f"Detected {inf_count:,} infinite value(s) in numerical columns; "
            "statistical summaries exclude infinite values."
        )

    return {
        "df": df,
        "warnings": warnings,
        "encoding": encoding_used,
        "sheet_names": sheet_names,
        "selected_sheet": selected_sheet,
    }

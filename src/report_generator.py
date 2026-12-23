"""Automated Excel report generation engine for SmartSheet.

Builds a multi-sheet, professionally formatted .xlsx workbook in memory using
OpenPyXL while reusing profiling, cleaning, and visualization modules.
"""

from datetime import datetime
import io
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet
import pandas as pd

from src.cleaner import detect_duplicates
from src.profiler import profile_dataset
from src.visualizer import classify_columns, prepare_chart_data, recommend_charts


# Consistent corporate color palette
_NAVY_HEX = "1F4E78"
_SLATE_BLUE_HEX = "D9E1F2"
_LIGHT_GRAY_HEX = "F4F6F9"
_BORDER_GRAY_HEX = "D0D7DE"

_TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
_SECTION_FONT = Font(name="Calibri", size=11, bold=True, color=_NAVY_HEX)
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_LABEL_FONT = Font(name="Calibri", size=10, bold=True, color="1F2937")
_BODY_FONT = Font(name="Calibri", size=10, bold=False, color="1F2937")
_NOTE_FONT = Font(name="Calibri", size=10, italic=True, color="4B5563")

_TITLE_FILL = PatternFill(start_color=_NAVY_HEX, end_color=_NAVY_HEX, fill_type="solid")
_HEADER_FILL = PatternFill(start_color=_NAVY_HEX, end_color=_NAVY_HEX, fill_type="solid")
_SECTION_FILL = PatternFill(
    start_color=_SLATE_BLUE_HEX, end_color=_SLATE_BLUE_HEX, fill_type="solid"
)
_LABEL_FILL = PatternFill(
    start_color=_LIGHT_GRAY_HEX, end_color=_LIGHT_GRAY_HEX, fill_type="solid"
)
_ZEBRA_FILL = PatternFill(
    start_color=_LIGHT_GRAY_HEX, end_color=_LIGHT_GRAY_HEX, fill_type="solid"
)

_THIN_SIDE = Side(border_style="thin", color=_BORDER_GRAY_HEX)
_CELL_BORDER = Border(
    left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE
)

_ALIGN_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
_ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")
_ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _to_excel_value(value: Any) -> Any:
    """Convert Pandas/NumPy values into OpenPyXL-compatible Python values."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_localize(None)
        return value.to_pydatetime()

    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        float_val = float(value)
        return None if (np.isnan(float_val) or np.isinf(float_val)) else float_val
    if isinstance(value, (list, dict, tuple, set)):
        return str(value)

    return value


def _apply_title_banner(
    ws: Worksheet, title: str, col_span: int, row: int = 1
) -> None:
    """Write and format a merged top banner row for a worksheet."""
    span = max(col_span, 2)
    ws.cell(row=row, column=1, value=title)
    if span > 1:
        ws.merge_cells(
            start_row=row, start_column=1, end_row=row, end_column=span
        )
    for col_idx in range(1, span + 1):
        cell = ws.cell(row=row, column=col_idx)
        cell.font = _TITLE_FONT
        cell.fill = _TITLE_FILL
        cell.alignment = _ALIGN_LEFT
    ws.row_dimensions[row].height = 28


def _style_table_header(ws: Worksheet, row: int, headers: list[str]) -> None:
    """Write and style a table header row."""
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=col_idx, value=str(header))
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.alignment = _ALIGN_CENTER
        cell.border = _CELL_BORDER
    ws.row_dimensions[row].height = 22


def _auto_fit_columns(
    ws: Worksheet, min_width: int = 12, max_width: int = 42
) -> None:
    """Adjust worksheet column widths based on cell content lengths."""
    for col_cells in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col_cells[0].column)
        for cell in col_cells:
            # Skip merged banner cells that span across many columns
            if isinstance(cell, openpyxl.cell.cell.MergedCell):
                continue
            if cell.row == 1:
                continue
            val_str = "" if cell.value is None else str(cell.value)
            longest_line = max((len(line) for line in val_str.splitlines()), default=0)
            if longest_line > max_len:
                max_len = longest_line
        ws.column_dimensions[col_letter].width = max(
            min_width, min(max_len + 4, max_width)
        )


def _build_dataset_narrative(
    profile: dict[str, Any],
    classified: dict[str, list[str]],
    is_cleaned: bool,
) -> str:
    """Create a concise human-readable summary paragraph for the Executive Summary."""
    rows = profile["total_rows"]
    cols = profile["total_columns"]
    missing = profile["total_missing_values"]
    dups = profile["duplicate_rows"]
    num_count = len(classified["numerical"])
    cat_count = len(classified["categorical"])
    dt_count = len(classified["datetime"])
    id_count = len(classified["identifier"])
    dataset_label = "cleaned" if is_cleaned else "original uploaded"

    if profile["is_empty"]:
        return (
            f"The {dataset_label} dataset contains {rows} row(s) and {cols} column(s), "
            "so no statistical distributions or chart recommendations could be computed."
        )

    total_cells = rows * cols
    missing_pct = round((missing / total_cells) * 100, 2) if total_cells > 0 else 0.0
    return (
        f"This {dataset_label} dataset contains {rows:,} rows and {cols} columns "
        f"({num_count} numerical, {cat_count} categorical, {dt_count} date/time, "
        f"and {id_count} identifier column(s)). There are {missing:,} missing value(s) "
        f"({missing_pct:.2f}% of all cells) and {dups:,} duplicate row(s)."
    )


def _build_executive_summary_sheet(
    wb: openpyxl.Workbook,
    df: pd.DataFrame,
    profile: dict[str, Any],
    classified: dict[str, list[str]],
    filename: str,
    is_cleaned: bool,
) -> None:
    """Populate the Executive Summary worksheet."""
    ws = wb.active
    ws.title = "Executive Summary"
    _apply_title_banner(ws, "SmartSheet – Data Analysis Report", col_span=2, row=1)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    duplicate_count = detect_duplicates(df)
    dataset_status = (
        "Cleaned Dataset (Cleaning Applied)"
        if is_cleaned
        else "Original Dataset (No Cleaning Applied)"
    )

    metrics: list[tuple[str, Any, str | None]] = [
        ("Report Title", "SmartSheet – Data Analysis Report", None),
        ("Generated At", generated_at, None),
        ("Dataset Filename", filename, None),
        ("Dataset Version", dataset_status, None),
        ("Total Rows", profile["total_rows"], "#,##0"),
        ("Total Columns", profile["total_columns"], "#,##0"),
        ("Total Missing Values", profile["total_missing_values"], "#,##0"),
        ("Duplicate Rows", duplicate_count, "#,##0"),
        ("Numerical Columns", len(classified["numerical"]), "#,##0"),
        ("Categorical Columns", len(classified["categorical"]), "#,##0"),
        ("Date/Time Columns", len(classified["datetime"]), "#,##0"),
        ("Identifier Columns", len(classified["identifier"]), "#,##0"),
    ]

    _style_table_header(ws, row=3, headers=["Metric", "Value"])

    current_row = 4
    for label, value, num_fmt in metrics:
        label_cell = ws.cell(row=current_row, column=1, value=label)
        label_cell.font = _LABEL_FONT
        label_cell.fill = _LABEL_FILL
        label_cell.alignment = _ALIGN_LEFT
        label_cell.border = _CELL_BORDER

        val_cell = ws.cell(row=current_row, column=2, value=_to_excel_value(value))
        val_cell.font = _BODY_FONT
        val_cell.border = _CELL_BORDER
        if isinstance(value, (int, float)):
            val_cell.alignment = _ALIGN_RIGHT
            if num_fmt:
                val_cell.number_format = num_fmt
        else:
            val_cell.alignment = _ALIGN_LEFT
        current_row += 1

    # Concise narrative summary block
    summary_header_row = current_row + 1
    ws.cell(row=summary_header_row, column=1, value="Dataset Summary").font = (
        _SECTION_FONT
    )
    ws.cell(row=summary_header_row, column=1).fill = _SECTION_FILL
    ws.cell(row=summary_header_row, column=2).fill = _SECTION_FILL
    ws.merge_cells(
        start_row=summary_header_row,
        start_column=1,
        end_row=summary_header_row,
        end_column=2,
    )

    narrative = _build_dataset_narrative(profile, classified, is_cleaned)
    narrative_row = summary_header_row + 1
    narrative_cell = ws.cell(row=narrative_row, column=1, value=narrative)
    narrative_cell.font = _BODY_FONT
    narrative_cell.alignment = _ALIGN_LEFT
    narrative_cell.border = _CELL_BORDER
    ws.cell(row=narrative_row, column=2).border = _CELL_BORDER
    ws.merge_cells(
        start_row=narrative_row,
        start_column=1,
        end_row=narrative_row,
        end_column=2,
    )
    ws.row_dimensions[narrative_row].height = 52

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 58


def _build_column_analysis_sheet(
    wb: openpyxl.Workbook,
    df: pd.DataFrame,
    profile: dict[str, Any],
) -> None:
    """Populate the Column Analysis worksheet with per-column diagnostics."""
    ws = wb.create_sheet(title="Column Analysis")
    headers = [
        "Column Name",
        "Data Type",
        "Missing Count",
        "Missing (%)",
        "Unique Values",
        "Duplicate Values",
        "Notes",
    ]
    _apply_title_banner(ws, "Column Analysis", col_span=len(headers), row=1)

    total_rows = profile["total_rows"]
    column_names = profile["column_names"]

    if not column_names:
        note_cell = ws.cell(
            row=3, column=1, value="No columns available in this dataset."
        )
        note_cell.font = _NOTE_FONT
        ws.column_dimensions["A"].width = 40
        return

    header_row = 3
    _style_table_header(ws, row=header_row, headers=headers)

    for idx, col_name in enumerate(column_names):
        row_num = header_row + 1 + idx
        col_series = df.iloc[:, idx]
        missing_count = int(col_series.isna().sum())
        missing_fraction = (missing_count / total_rows) if total_rows > 0 else 0.0
        unique_count = int(col_series.nunique(dropna=True))
        non_null_count = max(total_rows - missing_count, 0)
        duplicate_values = max(non_null_count - unique_count, 0)

        if total_rows == 0:
            note = "No rows"
        elif non_null_count == 0:
            note = "All values missing"
        elif unique_count == 1:
            note = "Constant (1 unique value)"
        elif duplicate_values == 0:
            note = "All non-null values unique"
        else:
            note = f"{duplicate_values:,} repeated value(s)"

        row_values = [
            col_name,
            profile["data_types"][col_name],
            missing_count,
            missing_fraction,
            unique_count,
            duplicate_values,
            note,
        ]
        use_zebra = idx % 2 == 1
        for col_idx, val in enumerate(row_values, start=1):
            cell = ws.cell(row=row_num, column=col_idx, value=_to_excel_value(val))
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            if use_zebra:
                cell.fill = _ZEBRA_FILL

            if col_idx in {3, 5, 6}:
                cell.alignment = _ALIGN_RIGHT
                cell.number_format = "#,##0"
            elif col_idx == 4:
                cell.alignment = _ALIGN_RIGHT
                cell.number_format = "0.00%"
            else:
                cell.alignment = _ALIGN_LEFT

    last_row = header_row + len(column_names)
    ws.freeze_panes = f"A{header_row + 1}"
    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(headers))}{last_row}"
    _auto_fit_columns(ws)


def _build_statistical_summary_sheet(
    wb: openpyxl.Workbook,
    profile: dict[str, Any],
) -> None:
    """Populate the Statistical Summary worksheet for numerical columns."""
    ws = wb.create_sheet(title="Statistical Summary")
    headers = [
        "Column Name",
        "Count",
        "Mean",
        "Std Dev",
        "Minimum",
        "25%",
        "Median (50%)",
        "75%",
        "Maximum",
    ]
    _apply_title_banner(ws, "Statistical Summary (Numerical Columns)", col_span=len(headers), row=1)

    numeric_summary: pd.DataFrame = profile["numeric_summary"]
    if numeric_summary.empty:
        note_cell = ws.cell(
            row=3,
            column=1,
            value="No numerical columns with data are available in this dataset.",
        )
        note_cell.font = _NOTE_FONT
        ws.column_dimensions["A"].width = 55
        return

    header_row = 3
    _style_table_header(ws, row=header_row, headers=headers)

    stat_keys = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    transposed = numeric_summary.T

    for idx, (col_name, stats_row) in enumerate(transposed.iterrows()):
        row_num = header_row + 1 + idx
        row_values = [str(col_name)] + [
            _to_excel_value(stats_row[key]) if key in stats_row else None
            for key in stat_keys
        ]
        use_zebra = idx % 2 == 1
        for col_idx, val in enumerate(row_values, start=1):
            cell = ws.cell(row=row_num, column=col_idx, value=val)
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            if use_zebra:
                cell.fill = _ZEBRA_FILL

            if col_idx == 1:
                cell.alignment = _ALIGN_LEFT
            elif col_idx == 2:
                cell.alignment = _ALIGN_RIGHT
                cell.number_format = "#,##0"
            else:
                cell.alignment = _ALIGN_RIGHT
                cell.number_format = "#,##0.00"

    last_row = header_row + len(transposed)
    ws.freeze_panes = f"A{header_row + 1}"
    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(headers))}{last_row}"
    _auto_fit_columns(ws)


def _build_dataset_sheet(
    wb: openpyxl.Workbook,
    df: pd.DataFrame,
    is_cleaned: bool,
) -> None:
    """Populate the Cleaned Dataset sheet with the active dataset and status label."""
    ws = wb.create_sheet(title="Cleaned Dataset")
    col_count = max(df.shape[1], 1)
    _apply_title_banner(ws, "Dataset Export", col_span=col_count, row=1)

    status_text = (
        "Dataset Status: Cleaned Dataset (cleaning operations applied)."
        if is_cleaned
        else "Dataset Status: Original Uploaded Dataset (no cleaning applied)."
    )
    status_cell = ws.cell(row=2, column=1, value=status_text)
    status_cell.font = _NOTE_FONT
    status_cell.alignment = _ALIGN_LEFT

    if df.shape[1] == 0:
        empty_cell = ws.cell(
            row=4, column=1, value="The dataset has no columns or rows to export."
        )
        empty_cell.font = _NOTE_FONT
        ws.column_dimensions["A"].width = 45
        return

    header_row = 4
    headers = [str(col) for col in df.columns]
    _style_table_header(ws, row=header_row, headers=headers)

    if df.empty:
        empty_cell = ws.cell(
            row=header_row + 1,
            column=1,
            value="No data rows present in this dataset.",
        )
        empty_cell.font = _NOTE_FONT
        ws.freeze_panes = f"A{header_row + 1}"
        _auto_fit_columns(ws)
        return

    # Pre-compute column formatting hints to keep formatting consistent
    col_formats: list[str | None] = []
    for col_idx in range(df.shape[1]):
        series = df.iloc[:, col_idx]
        if pd.api.types.is_bool_dtype(series):
            col_formats.append(None)
        elif pd.api.types.is_integer_dtype(series):
            col_formats.append("#,##0")
        elif pd.api.types.is_float_dtype(series):
            col_formats.append("#,##0.00")
        elif pd.api.types.is_datetime64_any_dtype(series):
            col_formats.append("yyyy-mm-dd")
        else:
            col_formats.append(None)

    for row_offset, row_tuple in enumerate(df.itertuples(index=False, name=None)):
        row_num = header_row + 1 + row_offset
        use_zebra = row_offset % 2 == 1
        for col_idx, raw_val in enumerate(row_tuple, start=1):
            val = _to_excel_value(raw_val)
            cell = ws.cell(row=row_num, column=col_idx, value=val)
            cell.font = _BODY_FONT
            cell.border = _CELL_BORDER
            if use_zebra:
                cell.fill = _ZEBRA_FILL

            fmt = col_formats[col_idx - 1]
            if fmt and val is not None:
                cell.number_format = fmt
                cell.alignment = _ALIGN_RIGHT if fmt != "yyyy-mm-dd" else _ALIGN_CENTER
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                cell.alignment = _ALIGN_RIGHT
            else:
                cell.alignment = _ALIGN_LEFT

    last_row = header_row + len(df)
    ws.freeze_panes = f"A{header_row + 1}"
    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(headers))}{last_row}"
    _auto_fit_columns(ws)


def _build_chart_data_sheet(
    wb: openpyxl.Workbook,
    df: pd.DataFrame,
) -> None:
    """Populate the Chart Data worksheet using visualizer recommendations."""
    ws = wb.create_sheet(title="Chart Data")
    _apply_title_banner(ws, "Chart Data (Automated Recommendations)", col_span=4, row=1)

    recommendations = recommend_charts(df)
    if not recommendations:
        note_cell = ws.cell(
            row=3,
            column=1,
            value="No suitable chart data could be generated for this dataset.",
        )
        note_cell.font = _NOTE_FONT
        ws.column_dimensions["A"].width = 55
        return

    current_row = 3
    for chart_idx, chart_config in enumerate(recommendations, start=1):
        try:
            chart_df = prepare_chart_data(df, chart_config)
        except ValueError:
            continue

        section_title = (
            f"Chart {chart_idx}: {chart_config.get('title', 'Chart')} "
            f"({chart_config['chart_type']})"
        )
        col_span = max(chart_df.shape[1], 2)
        title_cell = ws.cell(row=current_row, column=1, value=section_title)
        title_cell.font = _SECTION_FONT
        for c_idx in range(1, col_span + 1):
            ws.cell(row=current_row, column=c_idx).fill = _SECTION_FILL
        current_row += 1

        desc_cell = ws.cell(
            row=current_row,
            column=1,
            value=chart_config.get("description", ""),
        )
        desc_cell.font = _NOTE_FONT
        current_row += 1

        headers = [str(col) for col in chart_df.columns]
        _style_table_header(ws, row=current_row, headers=headers)
        current_row += 1

        for row_offset, row_tuple in enumerate(
            chart_df.itertuples(index=False, name=None)
        ):
            use_zebra = row_offset % 2 == 1
            for col_idx, raw_val in enumerate(row_tuple, start=1):
                val = _to_excel_value(raw_val)
                cell = ws.cell(row=current_row, column=col_idx, value=val)
                cell.font = _BODY_FONT
                cell.border = _CELL_BORDER
                if use_zebra:
                    cell.fill = _ZEBRA_FILL

                if isinstance(val, int) and not isinstance(val, bool):
                    cell.alignment = _ALIGN_RIGHT
                    cell.number_format = "#,##0"
                elif isinstance(val, float):
                    cell.alignment = _ALIGN_RIGHT
                    cell.number_format = "#,##0.00"
                elif isinstance(val, datetime):
                    cell.alignment = _ALIGN_CENTER
                    cell.number_format = "yyyy-mm-dd"
                else:
                    cell.alignment = _ALIGN_LEFT
            current_row += 1

        current_row += 1

    if current_row == 3:
        note_cell = ws.cell(
            row=3,
            column=1,
            value="No suitable chart data could be generated for this dataset.",
        )
        note_cell.font = _NOTE_FONT
        ws.column_dimensions["A"].width = 55
        return

    _auto_fit_columns(ws)


def generate_excel_report(
    df: pd.DataFrame,
    filename: str = "dataset.csv",
    is_cleaned: bool = False,
) -> bytes:
    """Generate a formatted multi-sheet Excel report and return it as bytes.

    Args:
        df: Source DataFrame (cleaned or original) to analyze and export.
        filename: Original uploaded filename displayed in the Executive Summary.
        is_cleaned: Whether ``df`` reflects applied cleaning operations.

    Returns:
        In-memory ``.xlsx`` workbook content as ``bytes``.

    Raises:
        TypeError: If ``df`` is not a Pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )

    # Work on a defensive copy so the caller's DataFrame is never mutated
    working_df = df.copy()
    profile = profile_dataset(working_df)
    classified = classify_columns(working_df)

    workbook = openpyxl.Workbook()
    _build_executive_summary_sheet(
        workbook,
        working_df,
        profile=profile,
        classified=classified,
        filename=str(filename) if filename else "dataset",
        is_cleaned=is_cleaned,
    )
    _build_column_analysis_sheet(workbook, working_df, profile=profile)
    _build_statistical_summary_sheet(workbook, profile=profile)
    _build_dataset_sheet(workbook, working_df, is_cleaned=is_cleaned)
    _build_chart_data_sheet(workbook, working_df)

    output_buffer = io.BytesIO()
    workbook.save(output_buffer)
    return output_buffer.getvalue()

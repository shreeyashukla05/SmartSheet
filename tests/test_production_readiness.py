"""Production readiness edge-case tests for SmartSheet (Milestone 12)."""

import io
import unittest

import numpy as np
import pandas as pd

from src.advanced_analysis import detect_anomalies
from src.file_loader import FileLoadError, inspect_excel_sheets, load_spreadsheet_bytes
from src.profiler import profile_dataset
from src.visualizer import recommend_charts


def _df_to_xlsx_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Serialize one or more DataFrames into in-memory .xlsx bytes."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


class TestProductionReadiness(unittest.TestCase):
    """Tests covering file upload resilience, inf values, and edge cases."""

    def test_empty_and_zero_byte_files(self) -> None:
        with self.assertRaises(FileLoadError):
            load_spreadsheet_bytes(b"", "empty.csv")

        with self.assertRaises(FileLoadError):
            load_spreadsheet_bytes(b"   \n\n  ", "blank.csv")

        with self.assertRaises(FileLoadError):
            load_spreadsheet_bytes(b"", "empty.xlsx")

    def test_corrupted_and_unsupported_files(self) -> None:
        with self.assertRaises(FileLoadError):
            load_spreadsheet_bytes(b"some text", "notes.txt")

        with self.assertRaises(FileLoadError):
            load_spreadsheet_bytes(b"not a valid zip archive", "corrupt.xlsx")

    def test_file_size_limit_enforced(self) -> None:
        payload = b"A,B\n1,2\n" * 100
        with self.assertRaises(FileLoadError) as ctx:
            load_spreadsheet_bytes(payload, "large.csv", max_file_size_mb=0.0001)
        self.assertIn("upload limit", str(ctx.exception).lower())

    def test_csv_encoding_fallback_cp1252(self) -> None:
        # Byte 0xE9 ('é') in cp1252/latin-1 is invalid standalone UTF-8
        raw_csv = "City,Sales\nCaf\xe9,120\n".encode("cp1252")
        res = load_spreadsheet_bytes(raw_csv, "intl.csv")
        self.assertEqual(res["encoding"], "cp1252")
        self.assertEqual(res["df"].loc[0, "City"], "Café")
        self.assertTrue(any("encoding" in w.lower() for w in res["warnings"]))

    def test_missing_headers_and_duplicate_column_names(self) -> None:
        from src.file_loader import _normalize_column_names

        raw_csv = b"Name,,Name,Value\nAlice,x,Bob,10\n"
        res = load_spreadsheet_bytes(raw_csv, "headers.csv")
        cols = list(res["df"].columns)
        self.assertEqual(len(cols), len(set(cols)))
        self.assertIn("Name", cols)
        self.assertIn("Column_2", cols)
        self.assertTrue(any("missing or blank" in w.lower() for w in res["warnings"]))

        # Verify direct deduplication handles raw duplicate headers (e.g., from Excel)
        norm_cols, norm_warnings = _normalize_column_names(["Name", "", "Name", "Value"])
        self.assertEqual(norm_cols, ["Name", "Column_2", "Name_2", "Value"])
        self.assertTrue(any("duplicate" in w.lower() for w in norm_warnings))
        self.assertTrue(any("missing or blank" in w.lower() for w in norm_warnings))

    def test_header_only_csv_warns_without_crashing(self) -> None:
        raw_csv = b"Product,Price\n"
        res = load_spreadsheet_bytes(raw_csv, "header_only.csv")
        self.assertTrue(res["df"].empty)
        self.assertEqual(list(res["df"].columns), ["Product", "Price"])
        self.assertTrue(any("0 data rows" in w.lower() for w in res["warnings"]))

    def test_mixed_types_warning(self) -> None:
        df = pd.DataFrame({"Mixed": [1, "two", 3.0, "four"]})
        # Use Excel to preserve mixed Python scalar types inside object column
        raw_xlsx = _df_to_xlsx_bytes({"Data": df})
        res = load_spreadsheet_bytes(raw_xlsx, "mixed.xlsx")
        self.assertTrue(any("mixed data types" in w.lower() for w in res["warnings"]))

    def test_multisheet_excel_inspection_and_selection(self) -> None:
        raw_xlsx = _df_to_xlsx_bytes(
            {
                "Summary": pd.DataFrame({"Metric": ["Rev"], "Val": [100]}),
                "Details": pd.DataFrame({"Item": ["Pen", "Book"], "Qty": [5, 2]}),
            }
        )
        sheets = inspect_excel_sheets(raw_xlsx, "multi.xlsx")
        self.assertEqual(sheets, ["Summary", "Details"])

        res = load_spreadsheet_bytes(raw_xlsx, "multi.xlsx", sheet_name="Details")
        self.assertEqual(res["selected_sheet"], "Details")
        self.assertEqual(list(res["df"].columns), ["Item", "Qty"])
        self.assertEqual(len(res["df"]), 2)

        with self.assertRaises(FileLoadError):
            load_spreadsheet_bytes(raw_xlsx, "multi.xlsx", sheet_name="MissingSheet")

    def test_infinite_values_excluded_from_stats_and_anomalies(self) -> None:
        df = pd.DataFrame(
            {
                "Value": [10.0, 12.0, 11.0, np.inf, -np.inf, 10.0],
            }
        )
        snapshot = df.copy(deep=True)

        profile = profile_dataset(df)
        stats = profile["numeric_summary"]
        self.assertTrue(np.isfinite(stats.loc["mean", "Value"]))
        self.assertTrue(np.isfinite(stats.loc["std", "Value"]))
        self.assertEqual(int(stats.loc["count", "Value"]), 4)

        anom = detect_anomalies(df)
        row = anom["summary_table"].iloc[0]
        self.assertEqual(int(row["Valid Count"]), 4)
        self.assertTrue(np.isfinite(row["IQR Lower Bound"]))
        self.assertTrue(np.isfinite(row["IQR Upper Bound"]))

        # Original DataFrame must remain untouched
        pd.testing.assert_frame_equal(df, snapshot)

    def test_mostly_categorical_and_single_column_charts(self) -> None:
        cat_df = pd.DataFrame(
            {
                "Region": ["East", "West", "East", "North"],
                "Segment": ["Retail", "Online", "Retail", "Wholesale"],
                "Status": ["Paid", "Paid", "Pending", "Paid"],
            }
        )
        recs = recommend_charts(cat_df)
        self.assertGreaterEqual(len(recs), 1)

        single_col_df = pd.DataFrame({"Score": [10, 20, 30, 40, 50]})
        recs_single = recommend_charts(single_col_df)
        self.assertEqual(len(recs_single), 1)


if __name__ == "__main__":
    unittest.main()

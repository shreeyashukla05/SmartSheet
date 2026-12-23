"""Unit tests for the SmartSheet automated Excel report generator."""

import io
import unittest

import openpyxl
import pandas as pd

from src.report_generator import generate_excel_report


EXPECTED_SHEETS = [
    "Executive Summary",
    "Column Analysis",
    "Statistical Summary",
    "Cleaned Dataset",
    "Chart Data",
]


class TestExcelReportGenerator(unittest.TestCase):
    """Test cases for multi-sheet Excel report generation and OpenPyXL readability."""

    def _load_workbook_from_bytes(self, report_bytes: bytes) -> openpyxl.Workbook:
        return openpyxl.load_workbook(io.BytesIO(report_bytes))

    def test_normal_dataset_report_generation_and_sheet_names(self) -> None:
        df = pd.DataFrame(
            {
                "OrderID": [101, 102, 103, 104],
                "OrderDate": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                "Region": ["North", "South", "North", "East"],
                "Units": [2, 5, 3, 4],
                "Revenue": [200.0, 500.0, 300.0, 400.0],
            }
        )
        snapshot = df.copy(deep=True)

        report_bytes = generate_excel_report(
            df, filename="sales_data.csv", is_cleaned=True
        )
        self.assertIsInstance(report_bytes, bytes)
        self.assertGreater(len(report_bytes), 0)

        # Original DataFrame must remain untouched
        pd.testing.assert_frame_equal(df, snapshot)

        wb = self._load_workbook_from_bytes(report_bytes)
        self.assertEqual(wb.sheetnames, EXPECTED_SHEETS)

        # Verify Executive Summary key metrics
        exec_ws = wb["Executive Summary"]
        self.assertEqual(exec_ws["A1"].value, "SmartSheet – Data Analysis Report")
        summary_values = {
            exec_ws.cell(row=r, column=1).value: exec_ws.cell(row=r, column=2).value
            for r in range(4, 16)
        }
        self.assertEqual(summary_values["Dataset Filename"], "sales_data.csv")
        self.assertEqual(summary_values["Total Rows"], 4)
        self.assertEqual(summary_values["Total Columns"], 5)
        self.assertEqual(summary_values["Total Missing Values"], 0)
        self.assertEqual(summary_values["Duplicate Rows"], 0)
        self.assertEqual(summary_values["Numerical Columns"], 2)
        self.assertEqual(summary_values["Categorical Columns"], 1)

        # Verify Column Analysis sheet rows
        col_ws = wb["Column Analysis"]
        self.assertEqual(col_ws.cell(row=3, column=1).value, "Column Name")
        exported_cols = [col_ws.cell(row=r, column=1).value for r in range(4, 9)]
        self.assertEqual(
            exported_cols, ["OrderID", "OrderDate", "Region", "Units", "Revenue"]
        )

        # Verify Statistical Summary contains numerical columns only
        stat_ws = wb["Statistical Summary"]
        stat_cols = [stat_ws.cell(row=r, column=1).value for r in range(4, 7)]
        self.assertEqual(stat_cols, ["OrderID", "Units", "Revenue"])
        self.assertAlmostEqual(stat_ws.cell(row=6, column=3).value, 350.0)

        # Verify Cleaned Dataset sheet label & first data row
        data_ws = wb["Cleaned Dataset"]
        self.assertIn("Cleaned Dataset", data_ws["A2"].value)
        self.assertEqual(data_ws.cell(row=4, column=1).value, "OrderID")
        self.assertEqual(data_ws.cell(row=5, column=3).value, "North")

        # Verify Chart Data sheet has generated content
        chart_ws = wb["Chart Data"]
        self.assertIsNotNone(chart_ws.cell(row=3, column=1).value)
        self.assertIn("Chart 1:", str(chart_ws.cell(row=3, column=1).value))

    def test_dataset_with_missing_values(self) -> None:
        df = pd.DataFrame(
            {
                "Customer": ["Alice", None, "Charlie", "Alice"],
                "Spend": [100.0, 200.0, None, 100.0],
            }
        )

        report_bytes = generate_excel_report(
            df, filename="missing.xlsx", is_cleaned=False
        )
        wb = self._load_workbook_from_bytes(report_bytes)

        exec_ws = wb["Executive Summary"]
        summary_values = {
            exec_ws.cell(row=r, column=1).value: exec_ws.cell(row=r, column=2).value
            for r in range(4, 16)
        }
        self.assertEqual(summary_values["Total Missing Values"], 2)

        col_ws = wb["Column Analysis"]
        # Row 4 = Customer (1 missing, 25%), Row 5 = Spend (1 missing, 25%)
        self.assertEqual(col_ws.cell(row=4, column=3).value, 1)
        self.assertAlmostEqual(col_ws.cell(row=4, column=4).value, 0.25)
        self.assertEqual(col_ws.cell(row=5, column=3).value, 1)

        data_ws = wb["Cleaned Dataset"]
        self.assertIn("Original Uploaded Dataset", data_ws["A2"].value)
        self.assertIsNone(data_ws.cell(row=6, column=1).value)

    def test_dataset_with_duplicate_rows(self) -> None:
        df = pd.DataFrame(
            {
                "Item": ["Pen", "Pen", "Book", "Pen"],
                "Price": [5.0, 5.0, 12.0, 5.0],
            }
        )

        report_bytes = generate_excel_report(df, filename="dups.csv")
        wb = self._load_workbook_from_bytes(report_bytes)

        exec_ws = wb["Executive Summary"]
        summary_values = {
            exec_ws.cell(row=r, column=1).value: exec_ws.cell(row=r, column=2).value
            for r in range(4, 16)
        }
        self.assertEqual(summary_values["Duplicate Rows"], 2)

        col_ws = wb["Column Analysis"]
        # Item: 4 non-null, 2 unique -> 2 repeated values
        self.assertEqual(col_ws.cell(row=4, column=6).value, 2)

    def test_dataset_with_no_numerical_columns(self) -> None:
        df = pd.DataFrame(
            {
                "City": ["NY", "LA", "NY"],
                "Status": ["Open", "Closed", "Open"],
            }
        )

        report_bytes = generate_excel_report(df, filename="categorical_only.csv")
        wb = self._load_workbook_from_bytes(report_bytes)
        self.assertEqual(wb.sheetnames, EXPECTED_SHEETS)

        stat_ws = wb["Statistical Summary"]
        self.assertIn("No numerical columns", str(stat_ws["A3"].value))

    def test_dataset_with_all_null_columns(self) -> None:
        df = pd.DataFrame(
            {
                "EmptyText": pd.Series([None, None, None], dtype="object"),
                "EmptyNum": pd.Series([None, None, None], dtype="float64"),
            }
        )

        report_bytes = generate_excel_report(df, filename="all_nulls.csv")
        wb = self._load_workbook_from_bytes(report_bytes)
        self.assertEqual(wb.sheetnames, EXPECTED_SHEETS)

        col_ws = wb["Column Analysis"]
        self.assertEqual(col_ws.cell(row=4, column=7).value, "All values missing")
        self.assertEqual(col_ws.cell(row=5, column=7).value, "All values missing")

        stat_ws = wb["Statistical Summary"]
        self.assertEqual(stat_ws.cell(row=4, column=1).value, "EmptyNum")
        self.assertEqual(stat_ws.cell(row=4, column=2).value, 0)
        self.assertIsNone(stat_ws.cell(row=4, column=3).value)

    def test_empty_dataset(self) -> None:
        empty_df = pd.DataFrame()
        report_bytes = generate_excel_report(empty_df, filename="empty.csv")
        wb = self._load_workbook_from_bytes(report_bytes)
        self.assertEqual(wb.sheetnames, EXPECTED_SHEETS)

        exec_ws = wb["Executive Summary"]
        summary_values = {
            exec_ws.cell(row=r, column=1).value: exec_ws.cell(row=r, column=2).value
            for r in range(4, 16)
        }
        self.assertEqual(summary_values["Total Rows"], 0)
        self.assertEqual(summary_values["Total Columns"], 0)

        col_ws = wb["Column Analysis"]
        self.assertIn("No columns available", str(col_ws["A3"].value))

        stat_ws = wb["Statistical Summary"]
        self.assertIn("No numerical columns", str(stat_ws["A3"].value))

        data_ws = wb["Cleaned Dataset"]
        self.assertIn("no columns or rows", str(data_ws["A4"].value))

        chart_ws = wb["Chart Data"]
        self.assertIn("No suitable chart data", str(chart_ws["A3"].value))

    def test_invalid_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            generate_excel_report(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

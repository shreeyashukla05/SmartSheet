"""Unit tests for the SmartSheet data profiling engine."""

import unittest
import pandas as pd

from src.profiler import profile_dataset


class TestProfileDataset(unittest.TestCase):
    """Test cases for profile_dataset covering metrics and edge cases."""

    def test_missing_value_detection(self) -> None:
        df = pd.DataFrame(
            {
                "Name": ["Alice", "Bob", None, "Diana"],
                "Score": [90.0, None, None, 85.0],
            }
        )

        report = profile_dataset(df)

        self.assertEqual(report["total_rows"], 4)
        self.assertEqual(report["total_columns"], 2)
        self.assertEqual(report["total_missing_values"], 3)
        self.assertEqual(report["missing_values_count"], {"Name": 1, "Score": 2})
        self.assertEqual(
            report["missing_values_percentage"], {"Name": 25.0, "Score": 50.0}
        )

    def test_duplicate_row_detection(self) -> None:
        df = pd.DataFrame(
            {
                "ID": [1, 2, 2, 3, 2],
                "City": ["NY", "LA", "LA", "SF", "LA"],
            }
        )

        report = profile_dataset(df)

        self.assertEqual(report["duplicate_rows"], 2)

    def test_unique_value_counting(self) -> None:
        df = pd.DataFrame(
            {
                "Category": ["A", "B", "A", "C", None],
                "Status": ["Open", "Open", "Open", "Closed", "Closed"],
            }
        )

        report = profile_dataset(df)

        # Unique counts exclude missing values (NaN/None)
        self.assertEqual(report["unique_values"], {"Category": 3, "Status": 2})
        self.assertEqual(report["column_names"], ["Category", "Status"])
        self.assertIn("Category", report["data_types"])
        self.assertEqual(len(report["column_summary"]), 2)

    def test_numerical_statistics(self) -> None:
        df = pd.DataFrame(
            {
                "Age": [20, 30, 40],
                "Salary": [1000.0, 2000.0, 3000.0],
                "Department": ["Eng", "Sales", "HR"],
            }
        )

        report = profile_dataset(df)
        numeric_summary = report["numeric_summary"]

        self.assertFalse(numeric_summary.empty)
        self.assertEqual(list(numeric_summary.columns), ["Age", "Salary"])
        self.assertAlmostEqual(numeric_summary.loc["mean", "Age"], 30.0)
        self.assertAlmostEqual(numeric_summary.loc["min", "Salary"], 1000.0)
        self.assertAlmostEqual(numeric_summary.loc["max", "Salary"], 3000.0)

    def test_no_numerical_columns(self) -> None:
        df = pd.DataFrame({"Name": ["Alice", "Bob"], "Role": ["Dev", "PM"]})

        report = profile_dataset(df)

        self.assertTrue(report["numeric_summary"].empty)

    def test_empty_dataframe_handling(self) -> None:
        empty_df = pd.DataFrame()
        report_empty = profile_dataset(empty_df)

        self.assertTrue(report_empty["is_empty"])
        self.assertEqual(report_empty["total_rows"], 0)
        self.assertEqual(report_empty["total_columns"], 0)
        self.assertEqual(report_empty["total_missing_values"], 0)
        self.assertEqual(report_empty["duplicate_rows"], 0)
        self.assertEqual(report_empty["column_names"], [])
        self.assertTrue(report_empty["numeric_summary"].empty)

        zero_row_df = pd.DataFrame(columns=["ColA", "ColB"])
        report_zero_rows = profile_dataset(zero_row_df)

        self.assertTrue(report_zero_rows["is_empty"])
        self.assertEqual(report_zero_rows["total_rows"], 0)
        self.assertEqual(report_zero_rows["total_columns"], 2)
        self.assertEqual(
            report_zero_rows["missing_values_percentage"],
            {"ColA": 0.0, "ColB": 0.0},
        )
        self.assertEqual(report_zero_rows["unique_values"], {"ColA": 0, "ColB": 0})

    def test_invalid_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            profile_dataset(None)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            profile_dataset([1, 2, 3])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

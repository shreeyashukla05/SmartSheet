"""Unit tests for the SmartSheet data cleaning engine."""

import unittest
import pandas as pd

from src.cleaner import (
    convert_column_type,
    detect_duplicates,
    detect_missing_values,
    drop_missing_rows,
    fill_categorical_missing,
    fill_numeric_missing,
    remove_columns,
    remove_duplicates,
    rename_columns,
    standardize_text,
)


class TestDataCleaner(unittest.TestCase):
    """Unit tests covering all cleaning functions and edge cases."""

    def test_missing_value_detection(self) -> None:
        df = pd.DataFrame(
            {
                "Name": ["Alice", None, "Charlie", "Diana"],
                "Age": [25.0, 30.0, None, None],
            }
        )

        report = detect_missing_values(df)

        self.assertEqual(report["total_missing"], 3)
        self.assertEqual(report["missing_by_column"], {"Name": 1, "Age": 2})
        self.assertEqual(
            report["missing_percentage_by_column"], {"Name": 25.0, "Age": 50.0}
        )
        self.assertEqual(report["columns_with_missing"], ["Name", "Age"])

    def test_fill_numeric_missing_with_mean(self) -> None:
        df = pd.DataFrame({"Score": [10.0, 20.0, None, 30.0]})

        cleaned = fill_numeric_missing(df, columns=["Score"], strategy="mean")

        self.assertEqual(cleaned["Score"].isna().sum(), 0)
        self.assertAlmostEqual(cleaned.loc[2, "Score"], 20.0)
        self.assertTrue(pd.isna(df.loc[2, "Score"]))

    def test_fill_numeric_missing_with_median(self) -> None:
        df = pd.DataFrame({"Score": [10.0, 20.0, None, 100.0]})

        cleaned = fill_numeric_missing(df, columns=["Score"], strategy="median")

        self.assertEqual(cleaned["Score"].isna().sum(), 0)
        self.assertAlmostEqual(cleaned.loc[2, "Score"], 20.0)

    def test_fill_numeric_missing_custom_and_all_null_safe(self) -> None:
        df = pd.DataFrame(
            {
                "Price": [10.0, None],
                "AllMissing": pd.Series([None, None], dtype="float64"),
            }
        )

        filled_mean = fill_numeric_missing(df, strategy="mean")
        self.assertAlmostEqual(filled_mean.loc[1, "Price"], 10.0)
        self.assertTrue(pd.isna(filled_mean.loc[0, "AllMissing"]))

        filled_custom = fill_numeric_missing(
            df, columns=["Price"], strategy="custom", custom_value=-1
        )
        self.assertAlmostEqual(filled_custom.loc[1, "Price"], -1.0)

    def test_fill_categorical_missing_with_mode_and_custom(self) -> None:
        df = pd.DataFrame(
            {
                "Region": ["North", "North", "South", None],
                "AllMissing": pd.Series([None, None, None, None], dtype="object"),
            }
        )

        cleaned_mode = fill_categorical_missing(df, strategy="mode")
        self.assertEqual(cleaned_mode.loc[3, "Region"], "North")
        self.assertTrue(pd.isna(cleaned_mode.loc[0, "AllMissing"]))

        cleaned_custom = fill_categorical_missing(
            df, columns=["Region"], strategy="custom", custom_value="Unknown"
        )
        self.assertEqual(cleaned_custom.loc[3, "Region"], "Unknown")

    def test_drop_missing_rows(self) -> None:
        df = pd.DataFrame(
            {
                "ID": [1, 2, 3],
                "Email": ["a@x.com", None, "c@x.com"],
                "Note": [None, "ok", "ok"],
            }
        )

        dropped_email = drop_missing_rows(df, columns=["Email"])
        self.assertEqual(len(dropped_email), 2)
        self.assertEqual(list(dropped_email["ID"]), [1, 3])

        dropped_any = drop_missing_rows(df)
        self.assertEqual(len(dropped_any), 1)
        self.assertEqual(list(dropped_any["ID"]), [3])

    def test_duplicate_detection_and_removal(self) -> None:
        df = pd.DataFrame(
            {
                "OrderID": [101, 102, 102, 103, 102],
                "Product": ["Pen", "Book", "Book", "Desk", "Book"],
            }
        )

        self.assertEqual(detect_duplicates(df), 2)

        cleaned, removed = remove_duplicates(df)
        self.assertEqual(removed, 2)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(list(cleaned["OrderID"]), [101, 102, 103])
        self.assertEqual(len(df), 5)

    def test_text_trimming_and_case_conversion(self) -> None:
        df = pd.DataFrame(
            {
                "City": ["  New York ", "london", None, "  TOKYO  "],
                "Amount": [10, 20, 30, 40],
            }
        )

        trimmed_lower = standardize_text(
            df, columns=["City"], strip_whitespace=True, case="lower"
        )
        self.assertEqual(trimmed_lower.loc[0, "City"], "new york")
        self.assertEqual(trimmed_lower.loc[1, "City"], "london")
        self.assertTrue(pd.isna(trimmed_lower.loc[2, "City"]))
        self.assertEqual(trimmed_lower.loc[3, "City"], "tokyo")

        trimmed_upper = standardize_text(
            df, columns=["City"], strip_whitespace=True, case="upper"
        )
        self.assertEqual(trimmed_upper.loc[0, "City"], "NEW YORK")
        self.assertTrue(pd.isna(trimmed_upper.loc[2, "City"]))

    def test_column_renaming_and_duplicate_protection(self) -> None:
        df = pd.DataFrame({"old_a": [1, 2], "old_b": [3, 4]})

        renamed = rename_columns(df, {"old_a": "new_a"})
        self.assertEqual(list(renamed.columns), ["new_a", "old_b"])
        self.assertEqual(list(df.columns), ["old_a", "old_b"])

        with self.assertRaises(ValueError):
            rename_columns(df, {"old_a": "old_b"})

        with self.assertRaises(ValueError):
            rename_columns(df, {"old_a": "   "})

    def test_column_removal(self) -> None:
        df = pd.DataFrame({"A": [1], "B": [2], "C": [3]})

        cleaned = remove_columns(df, ["B"])
        self.assertEqual(list(cleaned.columns), ["A", "C"])
        self.assertEqual(list(df.columns), ["A", "B", "C"])

        with self.assertRaises(ValueError):
            remove_columns(df, ["MissingCol"])

    def test_data_type_conversion(self) -> None:
        df = pd.DataFrame(
            {
                "Qty": ["1", "2", None],
                "Price": ["10.5", "20.25", "30.0"],
                "OrderDate": ["2026-01-01", "2026-01-02", None],
                "Code": [100, 200, None],
                "BadNum": ["10", "abc", "30"],
                "DecimalStr": ["1.5", "2.0", "3.0"],
                "BadDate": ["2026-01-01", "not-a-date", "2026-01-03"],
            }
        )

        int_df = convert_column_type(df, "Qty", "integer")
        self.assertTrue(pd.api.types.is_integer_dtype(int_df["Qty"]))
        self.assertEqual(int_df.loc[0, "Qty"], 1)
        self.assertTrue(pd.isna(int_df.loc[2, "Qty"]))

        float_df = convert_column_type(df, "Price", "float")
        self.assertTrue(pd.api.types.is_float_dtype(float_df["Price"]))
        self.assertAlmostEqual(float_df.loc[0, "Price"], 10.5)

        dt_df = convert_column_type(df, "OrderDate", "datetime")
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(dt_df["OrderDate"]))
        self.assertTrue(pd.isna(dt_df.loc[2, "OrderDate"]))

        str_df = convert_column_type(df, "Code", "string")
        self.assertTrue(pd.api.types.is_string_dtype(str_df["Code"]))
        self.assertEqual(str_df.loc[0, "Code"], "100.0")
        self.assertTrue(pd.isna(str_df.loc[2, "Code"]))

        # Invalid conversions must fail safely without destroying data
        with self.assertRaises(ValueError):
            convert_column_type(df, "BadNum", "float")
        with self.assertRaises(ValueError):
            convert_column_type(df, "DecimalStr", "integer")
        with self.assertRaises(ValueError):
            convert_column_type(df, "BadDate", "datetime")

    def test_empty_dataframe_and_invalid_inputs(self) -> None:
        empty_df = pd.DataFrame()

        self.assertEqual(detect_missing_values(empty_df)["total_missing"], 0)
        self.assertTrue(drop_missing_rows(empty_df).empty)
        self.assertTrue(fill_numeric_missing(empty_df).empty)
        self.assertTrue(fill_categorical_missing(empty_df).empty)
        self.assertEqual(detect_duplicates(empty_df), 0)
        cleaned_empty, removed_empty = remove_duplicates(empty_df)
        self.assertTrue(cleaned_empty.empty)
        self.assertEqual(removed_empty, 0)
        self.assertTrue(standardize_text(empty_df).empty)

        with self.assertRaises(TypeError):
            detect_missing_values(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            remove_duplicates("not a df")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            fill_numeric_missing(pd.DataFrame({"A": [1, 2]}), strategy="invalid")
        with self.assertRaises(ValueError):
            convert_column_type(pd.DataFrame({"A": [1]}), "A", "boolean")

    def test_original_dataframe_remains_unchanged(self) -> None:
        original = pd.DataFrame(
            {
                "Name": ["  alice ", "  alice ", None],
                "Amount": [10.0, 10.0, None],
                "Extra": [1, 1, 2],
            }
        )
        snapshot = original.copy(deep=True)

        step1 = standardize_text(original, columns=["Name"], case="upper")
        step2 = fill_numeric_missing(step1, columns=["Amount"], strategy="mean")
        step3, _ = remove_duplicates(step2)
        step4 = rename_columns(step3, {"Name": "CustomerName"})
        step5 = remove_columns(step4, ["Extra"])

        pd.testing.assert_frame_equal(original, snapshot)
        self.assertEqual(list(step5.columns), ["CustomerName", "Amount"])


if __name__ == "__main__":
    unittest.main()

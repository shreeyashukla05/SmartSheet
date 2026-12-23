"""Unit tests for SmartSheet advanced data analysis (Milestone 9)."""

import unittest
import pandas as pd

from src.advanced_analysis import (
    detect_anomalies,
    filter_by_natural_language,
    filter_dataset,
    generate_business_insights,
)


class TestAdvancedAnalysis(unittest.TestCase):
    """Tests for conditional filtering, anomaly detection, and business insights."""

    def setUp(self) -> None:
        self.orders_df = pd.DataFrame(
            {
                "OrderID": [1, 2, 3, 4, 5],
                "Region": ["West", "East", "West", "North", "West"],
                "Category": ["Electronics", "Furniture", "Electronics", "Office", "Office"],
                "Product": [
                    "Laptop Pro",
                    "Office Desk",
                    "Wireless Mouse",
                    "Printer Paper",
                    "USB Cable",
                ],
                "Quantity": [12, 4, 20, 8, 15],
                "Price": [1200.0, 450.0, 150.0, 40.0, 25.0],
                "OrderDate": [
                    "2026-01-05",
                    "2026-01-10",
                    "2026-01-15",
                    "2026-01-20",
                    "2026-01-25",
                ],
            }
        )

    def test_conditional_equals_and_greater_than(self) -> None:
        res_region = filter_by_natural_language(
            self.orders_df, "Show sales where Region is West"
        )
        self.assertEqual(res_region["matched_count"], 3)
        self.assertTrue((res_region["filtered_df"]["Region"] == "West").all())

        res_qty = filter_by_natural_language(
            self.orders_df, "Show products where Quantity is greater than 10"
        )
        self.assertEqual(res_qty["matched_count"], 3)
        self.assertTrue((res_qty["filtered_df"]["Quantity"] > 10).all())

        res_cat = filter_by_natural_language(
            self.orders_df, "Show records where Category equals Electronics"
        )
        self.assertEqual(res_cat["matched_count"], 2)

    def test_conditional_between_and_contains(self) -> None:
        res_between = filter_by_natural_language(
            self.orders_df, "Find orders where Price is between 100 and 500"
        )
        self.assertEqual(res_between["matched_count"], 2)
        self.assertEqual(list(res_between["filtered_df"]["Price"]), [450.0, 150.0])

        res_contains = filter_by_natural_language(
            self.orders_df, "Find records where Product contains Mouse"
        )
        self.assertEqual(res_contains["matched_count"], 1)
        self.assertEqual(
            res_contains["filtered_df"].loc[0, "Product"], "Wireless Mouse"
        )

    def test_conditional_and_combination_and_datetime(self) -> None:
        res_and = filter_by_natural_language(
            self.orders_df,
            "Show sales where Region is West and Quantity is greater than 10",
        )
        self.assertEqual(res_and["matched_count"], 3)

        res_date = filter_by_natural_language(
            self.orders_df,
            "Show orders where OrderDate is between 2026-01-10 and 2026-01-20",
        )
        self.assertEqual(res_date["matched_count"], 3)

    def test_structured_filter_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            filter_dataset(
                self.orders_df,
                [{"column": "NonExistent", "operator": "equals", "value": "West"}],
            )
        with self.assertRaises(ValueError):
            filter_dataset(
                self.orders_df,
                [{"column": "Region", "operator": "invalid_op", "value": "West"}],
            )
        with self.assertRaises(ValueError):
            filter_dataset(
                self.orders_df,
                [{"column": "Quantity", "operator": "greater_than", "value": "abc"}],
            )
        with self.assertRaises(ValueError):
            filter_dataset(
                self.orders_df,
                [{"column": "Region", "operator": "greater_than", "value": "10"}],
            )

    def test_iqr_and_zscore_anomaly_detection(self) -> None:
        # 12 normal values around 10-12 and 1 clear outlier (500) -> detected by both IQR and Z-score
        df = pd.DataFrame(
            {
                "OrderID": list(range(1, 14)),
                "Amount": [10, 11, 10, 12, 11, 10, 12, 11, 10, 11, 12, 10, 500],
                "Constant": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            }
        )

        report = detect_anomalies(df, iqr_multiplier=1.5, z_threshold=3.0)
        table = report["summary_table"]

        # OrderID is an identifier and should be excluded automatically
        self.assertEqual(list(table["Column"]), ["Amount", "Constant"])

        amount_row = table[table["Column"] == "Amount"].iloc[0]
        self.assertEqual(int(amount_row["IQR Outliers"]), 1)
        self.assertEqual(int(amount_row["Z-Score Outliers"]), 1)
        self.assertAlmostEqual(float(amount_row["IQR Outlier (%)"]), round(1 / 13 * 100, 2))
        self.assertAlmostEqual(
            float(amount_row["Z-Score Outlier (%)"]), round(1 / 13 * 100, 2)
        )

        const_row = table[table["Column"] == "Constant"].iloc[0]
        self.assertEqual(int(const_row["IQR Outliers"]), 0)
        self.assertEqual(int(const_row["Z-Score Outliers"]), 0)

    def test_anomaly_detection_edge_cases(self) -> None:
        empty_report = detect_anomalies(pd.DataFrame())
        self.assertTrue(empty_report["summary_table"].empty)

        no_num_report = detect_anomalies(pd.DataFrame({"City": ["NY", "LA"]}))
        self.assertTrue(no_num_report["summary_table"].empty)

        all_null_report = detect_anomalies(
            pd.DataFrame({"Score": pd.Series([None, None], dtype="float64")})
        )
        self.assertEqual(int(all_null_report["summary_table"].loc[0, "Valid Count"]), 0)
        self.assertEqual(int(all_null_report["summary_table"].loc[0, "IQR Outliers"]), 0)

    def test_business_insights_generation(self) -> None:
        df = pd.DataFrame(
            {
                "OrderDate": [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                ],
                "Region": ["North", "North", "South", "East", "North"],
                "Units": [2, 3, 4, 5, 6],
                "Sales": [200.0, 300.0, 400.0, 500.0, 600.0],
            }
        )

        report = generate_business_insights(df)
        self.assertGreaterEqual(len(report["insights"]), 3)
        categories = {item["category"] for item in report["insights"]}
        self.assertIn("Data Quality", categories)
        self.assertIn("Performance Driver", categories)
        self.assertIn("Relationship", categories)

        empty_insights = generate_business_insights(pd.DataFrame())
        self.assertEqual(empty_insights["insights"], [])

    def test_original_dataframe_unmodified(self) -> None:
        snapshot = self.orders_df.copy(deep=True)
        _ = filter_by_natural_language(
            self.orders_df, "Show sales where Region is West and Quantity > 10"
        )
        _ = detect_anomalies(self.orders_df)
        _ = generate_business_insights(self.orders_df)

        pd.testing.assert_frame_equal(self.orders_df, snapshot)


if __name__ == "__main__":
    unittest.main()

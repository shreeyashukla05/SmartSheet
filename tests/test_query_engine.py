"""Unit tests for the SmartSheet natural-language query engine."""

import unittest
import pandas as pd

from src.query_engine import answer_question


class TestQueryEngine(unittest.TestCase):
    """Test cases covering supported queries, safety, and edge cases."""

    def setUp(self) -> None:
        self.sales_df = pd.DataFrame(
            {
                "Product": ["Laptop", "Mouse", "Laptop", "Keyboard", "Monitor"],
                "Region": ["North", "North", "South", "East", "South"],
                "Units": [2, 10, 3, 5, 1],
                "Sales": [2000.0, 250.0, 3000.0, 500.0, 800.0],
            }
        )

    def test_sum_and_average_calculations(self) -> None:
        sum_res = answer_question(self.sales_df, "What is the total of Sales?")
        self.assertEqual(sum_res["detected_intent"], "column_sum")
        self.assertEqual(sum_res["selected_columns"], ["Sales"])
        self.assertIsNone(sum_res["error"])
        self.assertIn("6,550", sum_res["answer"])
        self.assertAlmostEqual(sum_res["result_data"].loc[0, "Total"], 6550.0)

        avg_res = answer_question(
            self.sales_df, "What is the average value of Units?"
        )
        self.assertEqual(avg_res["detected_intent"], "column_average")
        self.assertEqual(avg_res["selected_columns"], ["Units"])
        self.assertAlmostEqual(avg_res["result_data"].loc[0, "Average"], 4.2)

    def test_maximum_and_minimum(self) -> None:
        max_res = answer_question(self.sales_df, "What is the maximum Sales?")
        self.assertEqual(max_res["detected_intent"], "column_max")
        self.assertAlmostEqual(max_res["result_data"].loc[0, "Maximum"], 3000.0)

        min_res = answer_question(self.sales_df, "What is the minimum Units?")
        self.assertEqual(min_res["detected_intent"], "column_min")
        self.assertAlmostEqual(min_res["result_data"].loc[0, "Minimum"], 1.0)

        minmax_res = answer_question(
            self.sales_df, "What is the minimum or maximum value of Sales?"
        )
        self.assertEqual(minmax_res["detected_intent"], "column_min_max")
        self.assertAlmostEqual(minmax_res["result_data"].loc[0, "Minimum"], 250.0)
        self.assertAlmostEqual(minmax_res["result_data"].loc[0, "Maximum"], 3000.0)

    def test_group_by_analysis_and_most_frequent(self) -> None:
        top_prod = answer_question(
            self.sales_df, "Which product has the highest sales?"
        )
        self.assertEqual(top_prod["detected_intent"], "group_extremum")
        self.assertEqual(top_prod["selected_columns"], ["Product", "Sales"])
        self.assertIn("Laptop", top_prod["answer"])
        self.assertIn("5,000", top_prod["answer"])

        compare_res = answer_question(
            self.sales_df, "Compare sales across region"
        )
        self.assertEqual(compare_res["detected_intent"], "group_comparison")
        self.assertEqual(compare_res["selected_columns"], ["Region", "Sales"])
        self.assertEqual(len(compare_res["result_data"]), 3)

        freq_res = answer_question(
            self.sales_df, "Which product occurs most frequently?"
        )
        self.assertEqual(freq_res["detected_intent"], "most_frequent_category")
        self.assertIn("Laptop", freq_res["answer"])

    def test_top_n_results(self) -> None:
        top_res = answer_question(self.sales_df, "Show the top 3 values of Sales")
        self.assertEqual(top_res["detected_intent"], "top_n")
        self.assertEqual(len(top_res["result_data"]), 3)
        self.assertEqual(list(top_res["result_data"]["Sales"]), [3000.0, 2000.0, 800.0])

    def test_missing_value_questions(self) -> None:
        df_missing = pd.DataFrame(
            {
                "Name": ["Alice", None, "Charlie", "Diana"],
                "Score": [90.0, None, None, 85.0],
            }
        )

        any_missing = answer_question(df_missing, "Are there any missing values?")
        self.assertEqual(any_missing["detected_intent"], "missing_values")
        self.assertIn("3", any_missing["answer"])

        most_missing = answer_question(
            df_missing, "Which column has the most missing values?"
        )
        self.assertEqual(most_missing["detected_intent"], "most_missing_column")
        self.assertEqual(most_missing["selected_columns"], ["Score"])
        self.assertIn("Score", most_missing["answer"])

    def test_correlation(self) -> None:
        df_corr = pd.DataFrame(
            {
                "Units": [1, 2, 3, 4, 5],
                "Revenue": [10.0, 20.0, 30.0, 40.0, 50.0],
            }
        )

        corr_res = answer_question(
            df_corr, "Show the correlation between numerical columns"
        )
        self.assertEqual(corr_res["detected_intent"], "correlation")
        self.assertIsNone(corr_res["error"])
        self.assertAlmostEqual(corr_res["result_data"].loc[0, "Correlation"], 1.0)

    def test_dataset_summary_and_row_count(self) -> None:
        rows_res = answer_question(
            self.sales_df, "How many rows are in this dataset?"
        )
        self.assertEqual(rows_res["detected_intent"], "row_count")
        self.assertIn("5", rows_res["answer"])

        summary_res = answer_question(self.sales_df, "Summarize the dataset")
        self.assertEqual(summary_res["detected_intent"], "dataset_summary")
        self.assertIn("5 rows", summary_res["answer"])
        self.assertFalse(summary_res["result_data"].empty)

    def test_column_name_matching_variations(self) -> None:
        df = pd.DataFrame(
            {
                "UnitPrice": [10.0, 20.0, 30.0],
                "Customer_Category": ["VIP", "Regular", "VIP"],
            }
        )

        # Matches camelCase 'UnitPrice' via spaced or lowercase compact input
        res1 = answer_question(df, "What is the average unit price?")
        self.assertEqual(res1["selected_columns"], ["UnitPrice"])
        self.assertAlmostEqual(res1["result_data"].loc[0, "Average"], 20.0)

        res2 = answer_question(df, "What is the total unitprice?")
        self.assertEqual(res2["selected_columns"], ["UnitPrice"])
        self.assertAlmostEqual(res2["result_data"].loc[0, "Total"], 60.0)

    def test_ambiguous_questions(self) -> None:
        df_ambig = pd.DataFrame(
            {
                "Sales_2025": [100.0, 200.0],
                "Sales_2026": [150.0, 250.0],
            }
        )

        res = answer_question(df_ambig, "What is the total sales?")
        self.assertEqual(res["detected_intent"], "ambiguous")
        self.assertIsNotNone(res["error"])
        self.assertIsNone(res["result_data"])

        res_unspecified = answer_question(self.sales_df, "What is the average value?")
        self.assertEqual(res_unspecified["detected_intent"], "ambiguous")
        self.assertIsNotNone(res_unspecified["error"])

    def test_unsupported_questions(self) -> None:
        res = answer_question(
            self.sales_df, "Predict next quarter stock prices using ML"
        )
        self.assertEqual(res["detected_intent"], "unsupported")
        self.assertIsNotNone(res["error"])
        self.assertIsNone(res["result_data"])

        empty_q = answer_question(self.sales_df, "   ")
        self.assertEqual(empty_q["detected_intent"], "unsupported")
        self.assertIsNotNone(empty_q["error"])

    def test_empty_dataset_and_all_null_columns(self) -> None:
        empty_df = pd.DataFrame()
        row_res = answer_question(empty_df, "How many rows are in this dataset?")
        self.assertEqual(row_res["detected_intent"], "row_count")
        self.assertIn("0 row(s)", row_res["answer"])

        sum_empty = answer_question(empty_df, "What is the total sales?")
        self.assertIsNotNone(sum_empty["error"])
        self.assertIsNone(sum_empty["result_data"])

        null_df = pd.DataFrame(
            {
                "Score": pd.Series([None, None, None], dtype="float64"),
                "Category": pd.Series([None, None, None], dtype="object"),
            }
        )
        null_avg = answer_question(null_df, "What is the average Score?")
        self.assertIsNotNone(null_avg["error"])
        self.assertIsNone(null_avg["result_data"])

    def test_original_dataframe_remains_unchanged(self) -> None:
        snapshot = self.sales_df.copy(deep=True)
        for q in [
            "Summarize the dataset",
            "What is the total of Sales?",
            "Which product has the highest sales?",
            "Show the correlation between numerical columns",
            "Show the top 3 values of Units",
        ]:
            _ = answer_question(self.sales_df, q)

        pd.testing.assert_frame_equal(self.sales_df, snapshot)

    def test_synonym_matching_and_synonym_ambiguity(self) -> None:
        # 'revenue' -> 'Sales' and 'item' -> 'Product' via synonym matching
        syn_res = answer_question(
            self.sales_df, "Which item has the highest revenue?"
        )
        self.assertEqual(syn_res["detected_intent"], "group_extremum")
        self.assertEqual(syn_res["selected_columns"], ["Product", "Sales"])
        self.assertIn("Laptop", syn_res["answer"])
        self.assertEqual(syn_res["confidence"], "high")

        # Ambiguity when multiple columns match the same synonym group
        df_multi_rev = pd.DataFrame(
            {
                "Sales": [100.0, 200.0],
                "Income": [80.0, 160.0],
            }
        )
        ambig_res = answer_question(df_multi_rev, "What is the total revenue?")
        self.assertEqual(ambig_res["detected_intent"], "ambiguous")
        self.assertIsNotNone(ambig_res["error"])
        self.assertIsNone(ambig_res["result_data"])

    def test_conditional_and_anomaly_queries_in_query_engine(self) -> None:
        cond_res = answer_question(
            self.sales_df, "Show sales where Region is North"
        )
        self.assertEqual(cond_res["detected_intent"], "conditional_filter")
        self.assertEqual(len(cond_res["result_data"]), 2)

        cond_agg = answer_question(
            self.sales_df, "What is the total sales where Region is North?"
        )
        self.assertEqual(cond_agg["detected_intent"], "conditional_aggregation")
        self.assertIn("2,250", cond_agg["answer"])

        anom_res = answer_question(self.sales_df, "Detect outliers in this dataset")
        self.assertEqual(anom_res["detected_intent"], "anomaly_detection")
        self.assertFalse(anom_res["result_data"].empty)

        ins_res = answer_question(self.sales_df, "Generate business insights")
        self.assertEqual(ins_res["detected_intent"], "business_insights")
        self.assertFalse(ins_res["result_data"].empty)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for safe derived metrics and grouped derived-metric queries."""

import unittest
from unittest.mock import MagicMock

import pandas as pd

from src.derived_metrics import compute_derived_metric, infer_derived_metric
from src.llm_client import GroqLLMClient
from src.llm_query_handler import ask_smartsheet_with_llm, validate_and_execute_plan
from src.query_engine import answer_question


class TestDerivedMetrics(unittest.TestCase):
    """Tests for compute_derived_metric, infer_derived_metric, and integration."""

    def setUp(self) -> None:
        self.orders_df = pd.DataFrame(
            {
                "Product": ["Laptop", "Mouse", "Laptop", "Keyboard"],
                "Category": ["Tech", "Accessories", "Tech", "Accessories"],
                "Quantity": [2, 10, 1, 5],
                "Price": [1000.0, 25.0, 1000.0, 50.0],
            }
        )
        self.unit_price_df = pd.DataFrame(
            {
                "Category": ["Electronics", "Office", "Electronics"],
                "Quantity": [3, 10, 2],
                "Unit Price": [500.0, 20.0, 500.0],
            }
        )
        self.profit_df = pd.DataFrame(
            {
                "Product": ["Phone", "Tablet", "Phone"],
                "Revenue": [800.0, 600.0, 700.0],
                "Cost": [500.0, 450.0, 400.0],
            }
        )

    def test_multiply_sales_quantity_times_price(self) -> None:
        snapshot = self.orders_df.copy(deep=True)
        out_df, meta = compute_derived_metric(
            self.orders_df,
            {
                "name": "Sales",
                "operation": "multiply",
                "left_column": "Quantity",
                "right_column": "Price",
            },
        )
        self.assertEqual(meta["column_name"], "Sales")
        self.assertEqual(meta["formula"], "Quantity × Price")
        self.assertEqual(list(out_df["Sales"]), [2000.0, 250.0, 1000.0, 250.0])
        pd.testing.assert_frame_equal(self.orders_df, snapshot)

    def test_multiply_revenue_quantity_times_unit_price(self) -> None:
        out_df, meta = compute_derived_metric(
            self.unit_price_df,
            {
                "name": "Revenue",
                "operation": "*",
                "left_column": "Quantity",
                "right_column": "Unit Price",
            },
        )
        self.assertEqual(meta["column_name"], "Revenue")
        self.assertEqual(list(out_df["Revenue"]), [1500.0, 200.0, 1000.0])

    def test_subtract_profit_revenue_minus_cost(self) -> None:
        out_df, meta = compute_derived_metric(
            self.profit_df,
            {
                "name": "Profit",
                "operation": "subtract",
                "left_column": "Revenue",
                "right_column": "Cost",
            },
        )
        self.assertEqual(meta["column_name"], "Profit")
        self.assertEqual(list(out_df["Profit"]), [300.0, 150.0, 300.0])

    def test_add_and_divide_with_zero_handling(self) -> None:
        df = pd.DataFrame(
            {
                "A": [10.0, 20.0, None],
                "B": [2.0, 0.0, 5.0],
            }
        )
        add_df, _ = compute_derived_metric(
            df, {"name": "Total", "operation": "add", "left_column": "A", "right_column": "B"}
        )
        self.assertAlmostEqual(add_df.loc[0, "Total"], 12.0)
        self.assertTrue(pd.isna(add_df.loc[2, "Total"]))

        div_df, div_meta = compute_derived_metric(
            df, {"name": "Ratio", "operation": "divide", "left_column": "A", "right_column": "B"}
        )
        self.assertAlmostEqual(div_df.loc[0, "Ratio"], 5.0)
        self.assertTrue(pd.isna(div_df.loc[1, "Ratio"]))
        self.assertTrue(pd.isna(div_df.loc[2, "Ratio"]))
        self.assertEqual(div_meta["division_by_zero_count"], 1)
        self.assertEqual(div_meta["null_count"], 2)

    def test_invalid_operations_and_operands(self) -> None:
        with self.assertRaises(ValueError):
            compute_derived_metric(
                self.orders_df,
                {
                    "name": "Bad",
                    "operation": "eval",
                    "left_column": "Quantity",
                    "right_column": "Price",
                },
            )
        with self.assertRaises(ValueError):
            compute_derived_metric(
                self.orders_df,
                {
                    "name": "Bad",
                    "operation": "multiply",
                    "left_column": "Product",
                    "right_column": "Price",
                },
            )
        with self.assertRaises(ValueError):
            compute_derived_metric(
                self.orders_df,
                {
                    "name": "Bad",
                    "operation": "multiply",
                    "left_column": "MissingCol",
                    "right_column": "Price",
                },
            )
        with self.assertRaises(ValueError):
            compute_derived_metric(
                self.orders_df,
                {
                    "name": "Bad;drop",
                    "operation": "multiply",
                    "left_column": "Quantity",
                    "right_column": "Price",
                },
            )

    def test_ambiguous_derived_metric_inference_does_not_guess(self) -> None:
        ambig_df = pd.DataFrame(
            {
                "Product": ["A", "B"],
                "Quantity": [2, 3],
                "Wholesale Price": [10.0, 20.0],
                "Retail Price": [15.0, 30.0],
            }
        )
        spec, err = infer_derived_metric(
            ambig_df,
            "Which product generated the highest sales?",
            ["Quantity", "Wholesale Price", "Retail Price"],
        )
        self.assertIsNone(spec)
        self.assertIsNotNone(err)
        self.assertIn("Multiple columns", err)

        res = answer_question(ambig_df, "Which product generated the highest sales?")
        self.assertEqual(res["detected_intent"], "ambiguous")
        self.assertIsNone(res["result_data"])

    def test_grouped_derived_metrics_via_llm_plan(self) -> None:
        # 1. Which product generated the highest sales? (Quantity * Price)
        sales_plan = {
            "intent": "group_extremum",
            "group_column": "Product",
            "metric_column": None,
            "derived_metric": {
                "name": "Sales",
                "operation": "multiply",
                "left_column": "Quantity",
                "right_column": "Price",
            },
            "aggregation": "sum",
            "sort_order": "desc",
            "top_n": None,
            "conditions": [],
            "columns": [],
            "clarification_reason": None,
        }
        snapshot = self.orders_df.copy(deep=True)
        res_sales = validate_and_execute_plan(
            self.orders_df, "Which product generated the highest sales?", sales_plan
        )
        self.assertEqual(res_sales["detected_intent"], "group_extremum")
        self.assertEqual(res_sales["query_mode"], "groq_llm")
        self.assertIn("Laptop", res_sales["answer"])
        self.assertIn("3,000", res_sales["answer"])
        self.assertIn("Quantity × Price", res_sales["explanation"])
        self.assertEqual(
            res_sales["selected_columns"], ["Product", "Sales", "Quantity", "Price"]
        )
        pd.testing.assert_frame_equal(self.orders_df, snapshot)

        # 2. Which category generated the highest revenue? (Quantity * Unit Price)
        rev_plan = {
            "intent": "group_extremum",
            "group_column": "Category",
            "metric_column": None,
            "derived_metric": {
                "name": "Revenue",
                "operation": "multiply",
                "left_column": "Quantity",
                "right_column": "Unit Price",
            },
            "aggregation": "sum",
            "sort_order": "desc",
            "top_n": None,
            "conditions": [],
            "columns": [],
            "clarification_reason": None,
        }
        res_rev = validate_and_execute_plan(
            self.unit_price_df, "Which category generated the highest revenue?", rev_plan
        )
        self.assertIn("Electronics", res_rev["answer"])
        self.assertIn("2,500", res_rev["answer"])

        # 3. Which product has the highest total profit? (Revenue - Cost)
        profit_plan = {
            "intent": "group_extremum",
            "group_column": "Product",
            "metric_column": None,
            "derived_metric": {
                "name": "Profit",
                "operation": "subtract",
                "left_column": "Revenue",
                "right_column": "Cost",
            },
            "aggregation": "sum",
            "sort_order": "desc",
            "top_n": None,
            "conditions": [],
            "columns": [],
            "clarification_reason": None,
        }
        res_profit = validate_and_execute_plan(
            self.profit_df, "Which product has the highest total profit?", profit_plan
        )
        self.assertIn("Phone", res_profit["answer"])
        self.assertIn("600", res_profit["answer"])

    def test_grouped_derived_metrics_via_rule_based_engine(self) -> None:
        res_sales = answer_question(
            self.orders_df, "Which product generated the highest sales?"
        )
        self.assertEqual(res_sales["detected_intent"], "group_extremum")
        self.assertIn("Laptop", res_sales["answer"])
        self.assertIn("3,000", res_sales["answer"])
        self.assertIn("Quantity × Price", res_sales["explanation"])

        res_rev = answer_question(
            self.unit_price_df, "Which category generated the highest revenue?"
        )
        self.assertEqual(res_rev["detected_intent"], "group_extremum")
        self.assertIn("Electronics", res_rev["answer"])
        self.assertIn("2,500", res_rev["answer"])

        res_profit = answer_question(
            self.profit_df, "Which product has the highest total profit?"
        )
        self.assertEqual(res_profit["detected_intent"], "group_extremum")
        self.assertIn("Phone", res_profit["answer"])
        self.assertIn("600", res_profit["answer"])

    def test_invalid_llm_derived_metric_falls_back_safely(self) -> None:
        mock_client = MagicMock(spec=GroqLLMClient)
        mock_client.is_configured.return_value = True
        mock_client.complete_json.return_value = {
            "ok": True,
            "parsed_json": {
                "intent": "group_extremum",
                "group_column": "Product",
                "metric_column": None,
                "derived_metric": {
                    "name": "Sales",
                    "operation": "exec",
                    "left_column": "Quantity",
                    "right_column": "Price",
                },
                "aggregation": "sum",
                "sort_order": "desc",
                "conditions": [],
                "columns": [],
            },
            "error_message": None,
        }
        res = ask_smartsheet_with_llm(
            self.orders_df,
            "Which product generated the highest sales?",
            use_llm=True,
            llm_client=mock_client,
        )
        self.assertEqual(res["query_mode"], "rule_based_fallback")
        self.assertIn("Laptop", res["answer"])
        self.assertIn("3,000", res["answer"])

    def test_grouped_total_for_each_vs_overall_total_and_comparison(self) -> None:
        df = pd.DataFrame(
            {
                "Product": ["Alpha", "Beta", "Alpha", "Gamma"],
                "Region": ["North", "South", "North", "East"],
                "Revenue": [60.0, 100.0, 70.0, 20.0],
            }
        )

        # 1. "for each product" -> grouped table sorted descending
        grouped_res = answer_question(df, "Calculate total revenue for each product.")
        self.assertEqual(grouped_res["detected_intent"], "group_comparison")
        self.assertEqual(len(grouped_res["result_data"]), 3)
        self.assertEqual(
            list(grouped_res["result_data"]["Product"]), ["Alpha", "Beta", "Gamma"]
        )
        self.assertEqual(
            list(grouped_res["result_data"]["Total"]), [130.0, 100.0, 20.0]
        )
        self.assertIn("$130", grouped_res["answer"])

        # 2. "break down ... by region" -> grouped table
        breakdown_res = answer_question(df, "Break down revenue by region.")
        self.assertEqual(breakdown_res["detected_intent"], "group_comparison")
        self.assertEqual(len(breakdown_res["result_data"]), 3)

        # 3. "total ... across all products" -> single scalar total
        overall_res = answer_question(df, "What is the total revenue across all products?")
        self.assertEqual(overall_res["detected_intent"], "column_sum")
        self.assertEqual(len(overall_res["result_data"]), 1)
        self.assertAlmostEqual(overall_res["result_data"].loc[0, "Total"], 250.0)

        # 4. Existing comparison phrasing stays correct
        cmp_res = answer_question(df, "Compare revenue across products.")
        self.assertEqual(cmp_res["detected_intent"], "group_comparison")
        self.assertEqual(len(cmp_res["result_data"]), 3)
        self.assertIn("Alpha", cmp_res["answer"])
        self.assertIn("Gamma", cmp_res["answer"])

    def test_highest_group_uses_sum_not_max_and_individual_tx_uses_max(self) -> None:
        df = pd.DataFrame(
            {
                "Product": ["Bundle", "Bundle", "SingleBig"],
                "Sales": [60.0, 60.0, 100.0],
            }
        )
        # Grouped SUM: Bundle = 120 > SingleBig = 100
        group_res = answer_question(df, "Which product generated the highest sales?")
        self.assertEqual(group_res["detected_intent"], "group_extremum")
        self.assertIn("Bundle", group_res["answer"])
        self.assertIn("$120", group_res["answer"])

        # Individual transaction MAX: 100
        tx_res = answer_question(df, "What is the highest individual transaction of Sales?")
        self.assertEqual(tx_res["detected_intent"], "column_max")
        self.assertAlmostEqual(tx_res["result_data"].loc[0, "Maximum"], 100.0)

    def test_profit_missing_and_ambiguous_cost_columns(self) -> None:
        # Missing cost column -> clear clarification, no fabricated formula
        no_cost_df = pd.DataFrame(
            {
                "Product": ["A", "B"],
                "Revenue": [100.0, 200.0],
            }
        )
        res_no_cost = answer_question(no_cost_df, "Which product generated the highest profit?")
        self.assertIsNotNone(res_no_cost["error"])
        self.assertIn("cost column", res_no_cost["answer"].lower())

        # Ambiguous cost columns (Unit Cost & Purchase Cost) -> asks for clarification
        ambig_cost_df = pd.DataFrame(
            {
                "Product": ["A", "B"],
                "Revenue": [100.0, 200.0],
                "Unit Cost": [40.0, 90.0],
                "Purchase Cost": [35.0, 80.0],
            }
        )
        res_ambig = answer_question(ambig_cost_df, "Which product generated the highest profit?")
        self.assertEqual(res_ambig["detected_intent"], "ambiguous")
        self.assertIsNotNone(res_ambig["error"])
        self.assertIn("Unit Cost", res_ambig["answer"])
        self.assertIn("Purchase Cost", res_ambig["answer"])


if __name__ == "__main__":
    unittest.main()

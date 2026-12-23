"""Unit tests for the SmartSheet automatic data visualization engine."""

import unittest
import pandas as pd
import plotly.graph_objects as go

from src.visualizer import (
    MAX_RECOMMENDED_CHARTS,
    classify_columns,
    generate_chart,
    recommend_charts,
)


class TestAutomaticVisualizer(unittest.TestCase):
    """Test cases for column classification, chart recommendations, and chart generation."""

    def test_numerical_column_identification(self) -> None:
        df = pd.DataFrame(
            {
                "OrderID": [101, 102, 103, 104],
                "Revenue": [250.5, 400.0, 150.0, 300.0],
                "Quantity": [2, 5, 1, 3],
            }
        )

        classified = classify_columns(df)

        self.assertEqual(classified["identifier"], ["OrderID"])
        self.assertEqual(classified["numerical"], ["Revenue", "Quantity"])

    def test_categorical_column_identification(self) -> None:
        df = pd.DataFrame(
            {
                "Region": ["North", "South", "East", "North"],
                "Segment": ["Retail", "Wholesale", "Retail", "Online"],
                "Active": [True, False, True, True],
            }
        )

        classified = classify_columns(df)

        self.assertEqual(classified["categorical"], ["Region", "Segment", "Active"])
        self.assertEqual(classified["numerical"], [])

    def test_date_column_identification(self) -> None:
        df = pd.DataFrame(
            {
                "OrderDate": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                "ShipDate": pd.to_datetime(
                    ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"]
                ),
                "Sales": [100, 150, 200, 180],
            }
        )

        classified = classify_columns(df)

        self.assertEqual(classified["datetime"], ["OrderDate", "ShipDate"])
        self.assertEqual(classified["numerical"], ["Sales"])

    def test_histogram_recommendations(self) -> None:
        df = pd.DataFrame({"Amount": [10.0, 20.0, 30.0, 40.0, 50.0]})

        recommendations = recommend_charts(df)

        self.assertTrue(
            any(
                c["chart_type"] == "histogram" and c["x"] == "Amount"
                for c in recommendations
            )
        )
        fig = generate_chart(df, recommendations[0])
        self.assertIsInstance(fig, go.Figure)

    def test_categorical_bar_chart_recommendations(self) -> None:
        df = pd.DataFrame(
            {"Category": ["Office", "Tech", "Office", "Furniture", "Tech"]}
        )

        recommendations = recommend_charts(df)

        self.assertTrue(
            any(
                c["chart_type"] == "bar" and c["x"] == "Category"
                for c in recommendations
            )
        )
        fig = generate_chart(df, recommendations[0])
        self.assertIsInstance(fig, go.Figure)

    def test_date_based_line_chart_recommendations(self) -> None:
        df = pd.DataFrame(
            {
                "OrderDate": ["2026-01-01", "2026-01-02", "invalid-date", "2026-01-04"],
                "Sales": [120.0, 240.0, 100.0, 310.0],
            }
        )

        recommendations = recommend_charts(df)
        line_charts = [c for c in recommendations if c["chart_type"] == "line"]

        self.assertEqual(len(line_charts), 1)
        self.assertEqual(line_charts[0]["x"], "OrderDate")
        self.assertEqual(line_charts[0]["y"], "Sales")

        fig = generate_chart(df, line_charts[0])
        self.assertIsInstance(fig, go.Figure)

    def test_scatter_plot_recommendations(self) -> None:
        df = pd.DataFrame(
            {
                "Units": [1, 2, 3, 4, 5],
                "Revenue": [50.0, 100.0, 150.0, 200.0, 250.0],
            }
        )

        recommendations = recommend_charts(df)
        scatter_charts = [c for c in recommendations if c["chart_type"] == "scatter"]

        self.assertEqual(len(scatter_charts), 1)
        self.assertEqual(scatter_charts[0]["x"], "Units")
        self.assertEqual(scatter_charts[0]["y"], "Revenue")

        fig = generate_chart(df, scatter_charts[0])
        self.assertIsInstance(fig, go.Figure)

    def test_aggregated_bar_and_pie_recommendations_respect_limit(self) -> None:
        df = pd.DataFrame(
            {
                "OrderID": [1, 2, 3, 4, 5, 6],
                "OrderDate": [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "2026-01-06",
                ],
                "Region": ["North", "South", "North", "East", "South", "North"],
                "Channel": ["Web", "Store", "Web", "Web", "Store", "Store"],
                "Units": [2, 3, 1, 5, 4, 2],
                "Revenue": [200.0, 300.0, 100.0, 500.0, 400.0, 250.0],
            }
        )

        recommendations = recommend_charts(df)

        self.assertLessEqual(len(recommendations), MAX_RECOMMENDED_CHARTS)
        chart_types = {c["chart_type"] for c in recommendations}
        self.assertIn("aggregated_bar", chart_types)
        self.assertIn("line", chart_types)
        # OrderID should not be charted as a numeric metric
        for chart in recommendations:
            self.assertNotEqual(chart.get("x"), "OrderID")
            self.assertNotEqual(chart.get("y"), "OrderID")
            fig = generate_chart(df, chart)
            self.assertIsInstance(fig, go.Figure)

    def test_empty_dataframe_handling(self) -> None:
        self.assertEqual(recommend_charts(pd.DataFrame()), [])
        self.assertEqual(
            recommend_charts(pd.DataFrame(columns=["A", "B"])),
            [],
        )

    def test_single_column_dataset_handling(self) -> None:
        single_num = pd.DataFrame({"Price": [10, 20, 30, 40]})
        num_recs = recommend_charts(single_num)
        self.assertEqual(len(num_recs), 1)
        self.assertEqual(num_recs[0]["chart_type"], "histogram")

        single_constant = pd.DataFrame({"Status": ["OK", "OK", "OK"]})
        self.assertEqual(recommend_charts(single_constant), [])

    def test_high_cardinality_column_handling(self) -> None:
        df = pd.DataFrame(
            {
                "CustomerName": [f"Customer_{i}" for i in range(30)],
                "Region": ["East", "West", "North"] * 10,
            }
        )

        recommendations = recommend_charts(df)

        # High-cardinality CustomerName must be skipped; Region should be charted
        charted_cols = {c.get("x") for c in recommendations}
        self.assertNotIn("CustomerName", charted_cols)
        self.assertIn("Region", charted_cols)

    def test_original_dataframe_remains_unchanged(self) -> None:
        original = pd.DataFrame(
            {
                "OrderDate": ["2026-01-01", "2026-01-02", None, "2026-01-04"],
                "Region": ["North", "South", "North", None],
                "Units": [2, 4, 6, 8],
                "Revenue": [100.0, 200.0, None, 400.0],
            }
        )
        snapshot = original.copy(deep=True)

        _ = classify_columns(original)
        recommendations = recommend_charts(original)
        for chart_config in recommendations:
            _ = generate_chart(original, chart_config)

        pd.testing.assert_frame_equal(original, snapshot)


if __name__ == "__main__":
    unittest.main()

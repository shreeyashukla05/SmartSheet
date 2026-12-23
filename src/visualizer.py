"""Automatic data visualization engine for SmartSheet.

Classifies dataset columns into numerical, categorical, datetime, and
identifier roles, recommends up to 6 meaningful non-redundant charts, and
builds interactive Plotly Express figures without mutating the source data.
"""

import re
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


MAX_RECOMMENDED_CHARTS = 6
MAX_BAR_CATEGORIES = 20
MAX_PIE_CATEGORIES = 5
MIN_DATE_PARSE_RATIO = 0.6

_EXPLICIT_ID_NAMES = {
    "id",
    "uuid",
    "guid",
    "sku",
    "index",
    "idx",
    "row_id",
    "rowid",
    "row_no",
    "sr_no",
    "serial",
    "serial_no",
    "serial_number",
    "order_id",
    "orderid",
    "customer_id",
    "customerid",
    "user_id",
    "userid",
    "product_id",
    "productid",
    "transaction_id",
    "transactionid",
    "record_id",
    "recordid",
    "employee_id",
    "employeeid",
}
_ID_TOKEN_PATTERN = re.compile(r"(?:^|[\s_-])id(?:$|[\s_-])", re.IGNORECASE)
_CAMEL_ID_PATTERN = re.compile(r"[a-z0-9](?:Id|ID)$")


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that input is a Pandas DataFrame and return a defensive copy."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )
    return df.copy()


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    """Safely attempt datetime parsing on a text/object series."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.Series(dtype="datetime64[ns]")

    # Skip purely numeric strings so plain numbers are not mistaken for timestamps
    numeric_check = pd.to_numeric(non_null, errors="coerce")
    if numeric_check.notna().all():
        return pd.Series([pd.NaT] * len(series), index=series.index)

    return pd.to_datetime(series, errors="coerce", format="mixed")


def _is_datetime_column(series: pd.Series) -> bool:
    """Return True if a column is datetime64 or predominantly valid date strings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False

    if not (
        pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)
    ):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    parsed = _parse_datetime_series(non_null)
    valid_ratio = float(parsed.notna().mean())
    return valid_ratio >= MIN_DATE_PARSE_RATIO and int(parsed.notna().sum()) >= 1


def _is_identifier_column(col_name: str, series: pd.Series) -> bool:
    """Heuristically identify ID/key columns so they are not charted as measures."""
    cleaned_name = str(col_name).strip()
    lower_name = cleaned_name.lower()

    has_id_name = (
        lower_name in _EXPLICIT_ID_NAMES
        or bool(_ID_TOKEN_PATTERN.search(cleaned_name))
        or bool(_CAMEL_ID_PATTERN.search(cleaned_name))
        or lower_name.endswith("_key")
        or lower_name.endswith("_code")
    )
    if not has_id_name:
        return False

    if pd.api.types.is_bool_dtype(series):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return True

    unique_count = int(non_null.nunique())
    unique_ratio = unique_count / len(non_null)
    return unique_count >= 2 and unique_ratio >= 0.7


def _is_high_cardinality(series: pd.Series) -> bool:
    """Return True when a categorical column has too many distinct values to chart cleanly."""
    non_null = series.dropna()
    if non_null.empty:
        return True

    nunique = int(non_null.nunique())
    if nunique > MAX_BAR_CATEGORIES:
        return True

    if len(non_null) >= 10 and (nunique / len(non_null)) > 0.85:
        return True

    return False


def classify_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify DataFrame columns into numerical, categorical, datetime, and identifier."""
    working_df = _validate_dataframe(df)
    classified: dict[str, list[str]] = {
        "numerical": [],
        "categorical": [],
        "datetime": [],
        "identifier": [],
    }

    for col in working_df.columns:
        col_name = str(col)
        series = working_df[col]

        if _is_datetime_column(series):
            classified["datetime"].append(col_name)
        elif _is_identifier_column(col_name, series):
            classified["identifier"].append(col_name)
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            classified["numerical"].append(col_name)
        else:
            classified["categorical"].append(col_name)

    return classified


def _valid_unique_count(series: pd.Series) -> int:
    """Return count of non-null unique values in a Series."""
    return int(series.dropna().nunique())


def recommend_charts(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Automatically recommend up to 6 meaningful, non-redundant charts for a DataFrame."""
    working_df = _validate_dataframe(df)
    if working_df.empty or working_df.shape[1] == 0:
        return []

    classified = classify_columns(working_df)

    # Keep only columns with at least 2 distinct non-null values
    numeric_cols = [
        col
        for col in classified["numerical"]
        if _valid_unique_count(working_df[col]) >= 2
    ]
    datetime_cols = [
        col
        for col in classified["datetime"]
        if _valid_unique_count(_parse_datetime_series(working_df[col])) >= 2
        or (
            pd.api.types.is_datetime64_any_dtype(working_df[col])
            and _valid_unique_count(working_df[col]) >= 2
        )
    ]
    categorical_cols = [
        col
        for col in classified["categorical"]
        if _valid_unique_count(working_df[col]) >= 2
        and not _is_high_cardinality(working_df[col])
    ]

    recommendations: list[dict[str, Any]] = []
    used_signatures: set[tuple[Any, ...]] = set()

    def _add_chart(config: dict[str, Any]) -> None:
        if len(recommendations) >= MAX_RECOMMENDED_CHARTS:
            return
        sig = (
            config["chart_type"],
            config.get("x"),
            config.get("y"),
            config.get("aggregation"),
        )
        if sig in used_signatures:
            return
        used_signatures.add(sig)
        recommendations.append(config)

    # 1. Date + numerical -> line chart showing trends over time
    if datetime_cols and numeric_cols:
        date_col = datetime_cols[0]
        num_col = numeric_cols[0]
        valid_pairs = working_df[[date_col, num_col]].copy()
        if not pd.api.types.is_datetime64_any_dtype(valid_pairs[date_col]):
            valid_pairs[date_col] = _parse_datetime_series(valid_pairs[date_col])
        valid_pairs = valid_pairs.dropna(subset=[date_col, num_col])
        if valid_pairs[date_col].nunique() >= 2:
            _add_chart(
                {
                    "chart_type": "line",
                    "title": f"{num_col} Trend Over {date_col}",
                    "x": date_col,
                    "y": num_col,
                    "aggregation": "sum",
                    "description": (
                        f"Shows how total {num_col} changes over {date_col}."
                    ),
                }
            )

    # 2. Categorical + numerical -> aggregated bar chart
    if categorical_cols and numeric_cols:
        cat_col = categorical_cols[0]
        num_col = numeric_cols[0]
        _add_chart(
            {
                "chart_type": "aggregated_bar",
                "title": f"Total {num_col} by {cat_col}",
                "x": cat_col,
                "y": num_col,
                "aggregation": "sum",
                "description": (
                    f"Compares total {num_col} across each {cat_col} category."
                ),
            }
        )

    # 3. Two numerical columns -> scatter plot showing relationship
    if len(numeric_cols) >= 2:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        paired = working_df[[x_col, y_col]].dropna()
        if len(paired) >= 2:
            _add_chart(
                {
                    "chart_type": "scatter",
                    "title": f"{y_col} vs. {x_col}",
                    "x": x_col,
                    "y": y_col,
                    "aggregation": None,
                    "description": (
                        f"Explores the relationship between {x_col} and {y_col}."
                    ),
                }
            )

    # 4. Numerical columns -> histogram(s) showing distribution
    for num_col in numeric_cols[:2]:
        _add_chart(
            {
                "chart_type": "histogram",
                "title": f"Distribution of {num_col}",
                "x": num_col,
                "y": None,
                "aggregation": None,
                "description": (
                    f"Displays the frequency distribution of values in {num_col}."
                ),
            }
        )

    # 5 & 6. Categorical columns -> frequency bar chart and pie chart (without duplicates)
    freq_charted_cols: set[str] = set()
    for cat_col in categorical_cols:
        _add_chart(
            {
                "chart_type": "bar",
                "title": f"Count by {cat_col}",
                "x": cat_col,
                "y": "Count",
                "aggregation": "count",
                "description": (
                    f"Shows the number of records in each {cat_col} category."
                ),
            }
        )
        freq_charted_cols.add(cat_col)
        break

    small_cat_cols = [
        col
        for col in categorical_cols
        if 2 <= _valid_unique_count(working_df[col]) <= MAX_PIE_CATEGORIES
    ]
    for cat_col in small_cat_cols:
        # Prefer a categorical column not already shown as a frequency bar chart
        if cat_col in freq_charted_cols and len(small_cat_cols) > 1:
            continue
        if cat_col in freq_charted_cols and not numeric_cols and not datetime_cols:
            continue
        _add_chart(
            {
                "chart_type": "pie",
                "title": f"Share of {cat_col}",
                "x": cat_col,
                "y": "Count",
                "aggregation": "count",
                "description": (
                    f"Shows the proportional breakdown across {cat_col} categories."
                ),
            }
        )
        break

    # If budget remains and a second categorical column exists, add one more bar chart
    if len(recommendations) < MAX_RECOMMENDED_CHARTS and len(categorical_cols) >= 2:
        for cat_col in categorical_cols[1:]:
            if cat_col in freq_charted_cols:
                continue
            _add_chart(
                {
                    "chart_type": "bar",
                    "title": f"Count by {cat_col}",
                    "x": cat_col,
                    "y": "Count",
                    "aggregation": "count",
                    "description": (
                        f"Shows the number of records in each {cat_col} category."
                    ),
                }
            )
            break

    return recommendations[:MAX_RECOMMENDED_CHARTS]


def prepare_chart_data(
    df: pd.DataFrame, chart_config: dict[str, Any]
) -> pd.DataFrame:
    """Prepare a clean, aggregated DataFrame for plotting without modifying df."""
    working_df = _validate_dataframe(df)
    if not isinstance(chart_config, dict) or "chart_type" not in chart_config:
        raise ValueError("chart_config must be a dictionary with a 'chart_type' key.")

    chart_type = chart_config["chart_type"]
    x_col = chart_config.get("x")
    y_col = chart_config.get("y")
    aggregation = chart_config.get("aggregation", "sum")

    if chart_type == "histogram":
        if not x_col or x_col not in working_df.columns:
            raise ValueError(f"Column '{x_col}' not found for histogram.")
        plot_df = working_df[[x_col]].dropna()
        if plot_df.empty:
            raise ValueError(f"No valid values to plot histogram for '{x_col}'.")
        return plot_df

    if chart_type in {"bar", "pie"}:
        if not x_col or x_col not in working_df.columns:
            raise ValueError(f"Column '{x_col}' not found for {chart_type} chart.")
        counts = (
            working_df[x_col]
            .dropna()
            .astype(str)
            .value_counts()
            .reset_index()
        )
        counts.columns = [x_col, "Count"]
        if counts.empty:
            raise ValueError(f"No valid categories to plot for '{x_col}'.")
        return counts

    if chart_type == "aggregated_bar":
        if (
            not x_col
            or not y_col
            or x_col not in working_df.columns
            or y_col not in working_df.columns
        ):
            raise ValueError("Valid 'x' and 'y' columns are required for aggregated bar.")
        subset = working_df[[x_col, y_col]].dropna()
        if subset.empty:
            raise ValueError(
                f"No valid rows to aggregate '{y_col}' by '{x_col}'."
            )
        subset[x_col] = subset[x_col].astype(str)
        agg_func = "mean" if aggregation == "mean" else "sum"
        grouped = (
            subset.groupby(x_col, as_index=False)[y_col]
            .agg(agg_func)
            .sort_values(by=y_col, ascending=False)
        )
        return grouped

    if chart_type == "line":
        if (
            not x_col
            or not y_col
            or x_col not in working_df.columns
            or y_col not in working_df.columns
        ):
            raise ValueError("Valid 'x' and 'y' columns are required for line chart.")
        subset = working_df[[x_col, y_col]].copy()
        if not pd.api.types.is_datetime64_any_dtype(subset[x_col]):
            subset[x_col] = _parse_datetime_series(subset[x_col])
        subset = subset.dropna(subset=[x_col, y_col])
        if subset.empty:
            raise ValueError(
                f"No valid date/value pairs to plot '{y_col}' over '{x_col}'."
            )
        agg_func = "mean" if aggregation == "mean" else "sum"
        grouped = (
            subset.groupby(x_col, as_index=False)[y_col]
            .agg(agg_func)
            .sort_values(by=x_col, ascending=True)
        )
        return grouped

    if chart_type == "scatter":
        if (
            not x_col
            or not y_col
            or x_col not in working_df.columns
            or y_col not in working_df.columns
        ):
            raise ValueError("Valid 'x' and 'y' columns are required for scatter plot.")
        plot_df = working_df[[x_col, y_col]].dropna()
        if plot_df.empty:
            raise ValueError(
                f"No valid paired values to plot '{y_col}' vs. '{x_col}'."
            )
        return plot_df

    raise ValueError(f"Unsupported chart_type '{chart_type}'.")


def generate_chart(
    df: pd.DataFrame, chart_config: dict[str, Any]
) -> go.Figure:
    """Generate an interactive Plotly Express figure from df and chart_config."""
    plot_df = prepare_chart_data(df, chart_config)
    chart_type = chart_config["chart_type"]
    title = chart_config.get("title", "Chart")
    x_col = chart_config.get("x")
    y_col = chart_config.get("y")
    aggregation = chart_config.get("aggregation")

    if chart_type == "histogram":
        fig = px.histogram(
            plot_df,
            x=x_col,
            title=title,
            labels={x_col: x_col, "count": "Frequency"},
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title="Frequency")
        return fig

    if chart_type == "bar":
        fig = px.bar(
            plot_df,
            x=x_col,
            y="Count",
            title=title,
            labels={x_col: x_col, "Count": "Record Count"},
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title="Record Count")
        return fig

    if chart_type == "aggregated_bar":
        agg_label = "Average" if aggregation == "mean" else "Total"
        y_label = f"{agg_label} {y_col}"
        fig = px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            title=title,
            labels={x_col: x_col, y_col: y_label},
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_label)
        return fig

    if chart_type == "line":
        agg_label = "Average" if aggregation == "mean" else "Total"
        y_label = f"{agg_label} {y_col}"
        fig = px.line(
            plot_df,
            x=x_col,
            y=y_col,
            markers=True,
            title=title,
            labels={x_col: x_col, y_col: y_label},
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_label)
        return fig

    if chart_type == "scatter":
        fig = px.scatter(
            plot_df,
            x=x_col,
            y=y_col,
            title=title,
            labels={x_col: x_col, y_col: y_col},
        )
        fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
        return fig

    if chart_type == "pie":
        fig = px.pie(
            plot_df,
            names=x_col,
            values="Count",
            title=title,
            labels={x_col: x_col, "Count": "Record Count"},
        )
        fig.update_layout(legend_title_text=x_col)
        return fig

    raise ValueError(f"Unsupported chart_type '{chart_type}'.")

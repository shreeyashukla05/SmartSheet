"""Safe, deterministic derived metric computation for SmartSheet.

Computes arithmetic metrics (e.g., Sales = Quantity * Price,
Profit = Revenue - Cost) using validated Pandas operations only.
Never uses eval(), exec(), or arbitrary generated code.
"""

import re
from typing import Any

import numpy as np
import pandas as pd

from src.advanced_analysis import _normalize_column_text, _resolve_column_name


SUPPORTED_ARITHMETIC_OPERATIONS = {"add", "subtract", "multiply", "divide"}

_OPERATION_ALIASES = {
    "+": "add",
    "add": "add",
    "plus": "add",
    "sum": "add",
    "-": "subtract",
    "−": "subtract",
    "subtract": "subtract",
    "minus": "subtract",
    "difference": "subtract",
    "*": "multiply",
    "×": "multiply",
    "x": "multiply",
    "multiply": "multiply",
    "times": "multiply",
    "product": "multiply",
    "/": "divide",
    "÷": "divide",
    "divide": "divide",
    "ratio": "divide",
}

_OPERATION_SYMBOLS = {
    "add": "+",
    "subtract": "-",
    "multiply": "×",
    "divide": "/",
}

_QTY_TOKENS = {"quantity", "qty", "units", "unit", "volume"}
_PRICE_TOKENS = {"price", "rate", "cost"}
_REVENUE_TOKENS = {"revenue", "sales", "turnover", "income"}
_COST_TOKENS = {"cost", "expense", "spend", "purchase"}


def _normalize_operation(raw_op: Any) -> str:
    """Normalize an arithmetic operator alias into a canonical operation name."""
    if not isinstance(raw_op, str):
        raise ValueError("Derived metric 'operation' must be a string.")
    key = raw_op.strip().lower()
    canonical = _OPERATION_ALIASES.get(key)
    if canonical not in SUPPORTED_ARITHMETIC_OPERATIONS:
        raise ValueError(
            f"Unsupported derived metric operation '{raw_op}'. "
            f"Supported operations: {', '.join(sorted(SUPPORTED_ARITHMETIC_OPERATIONS))}."
        )
    return canonical


def _validate_numeric_operand(df: pd.DataFrame, col: str) -> None:
    """Ensure a derived metric operand column is numeric and non-boolean."""
    if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(
        df[col]
    ):
        raise ValueError(
            f"Derived metric operand column '{col}' must be numerical (found {df[col].dtype})."
        )


def _unique_derived_column_name(desired_name: str, existing_columns: list[str]) -> str:
    """Return a clean, non-colliding column name for a derived metric."""
    cleaned = str(desired_name).strip()
    if not cleaned:
        raise ValueError("Derived metric 'name' must be a non-empty string.")
    # Reject names containing suspicious code characters
    if re.search(r"[;\n\r`]", cleaned):
        raise ValueError(f"Invalid derived metric name '{desired_name}'.")
    if cleaned not in existing_columns:
        return cleaned
    candidate = f"{cleaned}_derived"
    suffix = 2
    while candidate in existing_columns:
        candidate = f"{cleaned}_derived_{suffix}"
        suffix += 1
    return candidate


def compute_derived_metric(
    df: pd.DataFrame,
    derived_spec: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Safely compute a validated derived numeric metric on a copy of df.

    Args:
        df: Source DataFrame (never mutated).
        derived_spec: Dict containing:
            - ``name``: Output metric name (e.g., ``"Sales"``)
            - ``operation``: One of ``add``, ``subtract``, ``multiply``, ``divide``
            - ``left_column``: Existing numeric column name
            - ``right_column``: Existing numeric column name

    Returns:
        Tuple of (copied DataFrame with the new derived column, metadata dict).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )
    if not isinstance(derived_spec, dict):
        raise ValueError("derived_metric must be a dictionary.")

    raw_name = derived_spec.get("name")
    raw_op = derived_spec.get("operation")
    raw_left = derived_spec.get("left_column")
    raw_right = derived_spec.get("right_column")

    if not raw_name or not str(raw_name).strip():
        raise ValueError("derived_metric must specify a non-empty 'name'.")
    if not raw_left or not raw_right:
        raise ValueError(
            "derived_metric must specify both 'left_column' and 'right_column'."
        )

    operation = _normalize_operation(raw_op)
    working_df = df.copy()
    columns = [str(c) for c in working_df.columns]
    working_df.columns = columns

    left_col = _resolve_column_name(str(raw_left), columns)
    right_col = _resolve_column_name(str(raw_right), columns)

    _validate_numeric_operand(working_df, left_col)
    _validate_numeric_operand(working_df, right_col)

    left_series = working_df[left_col].astype("float64")
    right_series = working_df[right_col].astype("float64")

    division_by_zero_count = 0
    if operation == "add":
        result_series = left_series + right_series
    elif operation == "subtract":
        result_series = left_series - right_series
    elif operation == "multiply":
        result_series = left_series * right_series
    else:
        # Handle division by zero safely: replace 0 denominators with NaN
        zero_mask = right_series == 0
        division_by_zero_count = int(zero_mask.sum())
        safe_denom = right_series.mask(zero_mask, np.nan)
        result_series = left_series / safe_denom

    # Ensure any inf values are converted to NaN safely
    result_series = result_series.replace([np.inf, -np.inf], np.nan)

    output_col = _unique_derived_column_name(str(raw_name), columns)
    working_df[output_col] = result_series

    symbol = _OPERATION_SYMBOLS[operation]
    formula = f"{left_col} {symbol} {right_col}"
    null_count = int(result_series.isna().sum())

    meta = {
        "name": str(raw_name).strip(),
        "column_name": output_col,
        "operation": operation,
        "left_column": left_col,
        "right_column": right_col,
        "formula": formula,
        "source_columns": [left_col, right_col],
        "null_count": null_count,
        "division_by_zero_count": division_by_zero_count,
    }
    return working_df, meta


def _find_numeric_candidates_by_tokens(
    df: pd.DataFrame, numeric_cols: list[str], token_set: set[str]
) -> list[str]:
    """Return numeric columns whose normalized name shares any token in token_set."""
    matches: list[str] = []
    for col in numeric_cols:
        tokens = set(_normalize_column_text(col).split())
        if tokens & token_set:
            matches.append(col)
    return matches


def _select_single_candidate(
    candidates: list[str],
    preferred_exact_tokens: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """Pick one candidate or return an ambiguity message if multiple tie."""
    if not candidates:
        return None, None
    if len(candidates) == 1:
        return candidates[0], None

    if preferred_exact_tokens:
        for pref in preferred_exact_tokens:
            exact = [
                c for c in candidates if _normalize_column_text(c) == pref
            ]
            if len(exact) == 1:
                return exact[0], None

    return (
        None,
        f"Multiple columns match this derived metric component: {', '.join(candidates)}. Please specify which column to use.",
    )


def infer_derived_metric(
    df: pd.DataFrame,
    question: str,
    numeric_cols: list[str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Deterministically infer a safe derived metric spec from a question.

    Supports:
    - Sales / Revenue = Quantity * Price (or Unit Price)
    - Profit = Revenue (or Sales) - Cost

    Returns:
        Tuple of (derived_spec_or_None, ambiguity_error_or_None).
    """
    q_tokens = set(_normalize_column_text(question).split())

    asks_profit = bool(q_tokens & {"profit", "margin"})
    asks_sales_or_rev = bool(q_tokens & {"sales", "revenue", "turnover"})

    if asks_profit:
        rev_candidates = _find_numeric_candidates_by_tokens(
            df, numeric_cols, _REVENUE_TOKENS
        )
        cost_candidates = _find_numeric_candidates_by_tokens(
            df, numeric_cols, _COST_TOKENS
        )
        if not cost_candidates:
            return (
                None,
                "Profit cannot be computed because no cost column (e.g., Cost, Unit Cost, Purchase Cost) was found in this dataset.",
            )
        if rev_candidates and cost_candidates:
            rev_col, rev_err = _select_single_candidate(
                rev_candidates, preferred_exact_tokens=["revenue", "sales"]
            )
            cost_col, cost_err = _select_single_candidate(
                cost_candidates,
                preferred_exact_tokens=["total cost", "cost"],
            )
            if rev_err or cost_err:
                return None, rev_err or cost_err
            if rev_col and cost_col and rev_col != cost_col:
                return (
                    {
                        "name": "Profit",
                        "operation": "subtract",
                        "left_column": rev_col,
                        "right_column": cost_col,
                    },
                    None,
                )
        # If no revenue/sales column exists, return a clear message instead of inventing a formula
        if not rev_candidates:
            return (
                None,
                "Profit cannot be computed because no Revenue or Sales column exists to subtract cost from.",
            )

    if asks_sales_or_rev:
        qty_candidates = _find_numeric_candidates_by_tokens(
            df, numeric_cols, _QTY_TOKENS
        )
        price_candidates = _find_numeric_candidates_by_tokens(
            df, numeric_cols, {"price", "rate"}
        )
        # Exclude cost columns unless no price/rate exists
        if not price_candidates:
            price_candidates = _find_numeric_candidates_by_tokens(
                df, numeric_cols, _PRICE_TOKENS
            )
        if qty_candidates and price_candidates:
            qty_col, qty_err = _select_single_candidate(
                qty_candidates, preferred_exact_tokens=["quantity", "qty", "units"]
            )
            price_col, price_err = _select_single_candidate(
                price_candidates,
                preferred_exact_tokens=["unit price", "price", "unit rate"],
            )
            if qty_err or price_err:
                return None, qty_err or price_err
            if qty_col and price_col and qty_col != price_col:
                metric_name = "Revenue" if "revenue" in q_tokens else "Sales"
                return (
                    {
                        "name": metric_name,
                        "operation": "multiply",
                        "left_column": qty_col,
                        "right_column": price_col,
                    },
                    None,
                )

    return None, None

"""Advanced data intelligence module for SmartSheet.

Provides safe conditional filtering (without eval/exec), IQR and Z-score
anomaly detection, and automated data-backed business insights.
"""

import re
from typing import Any

import numpy as np
import pandas as pd

from src.cleaner import detect_missing_values
from src.profiler import profile_dataset
from src.visualizer import classify_columns


SUPPORTED_FILTER_OPERATORS = {
    "equals",
    "not_equals",
    "greater_than",
    "greater_than_or_equal",
    "less_than",
    "less_than_or_equal",
    "between",
    "contains",
    "not_contains",
}

_OPERATOR_ALIASES = {
    "=": "equals",
    "==": "equals",
    "is": "equals",
    "equal": "equals",
    "equals": "equals",
    "!=": "not_equals",
    "<>": "not_equals",
    "is not": "not_equals",
    "not equal": "not_equals",
    "not equals": "not_equals",
    ">": "greater_than",
    "greater than": "greater_than",
    "is greater than": "greater_than",
    "more than": "greater_than",
    "is more than": "greater_than",
    "above": "greater_than",
    "over": "greater_than",
    "after": "greater_than",
    "is after": "greater_than",
    ">=": "greater_than_or_equal",
    "greater than or equal": "greater_than_or_equal",
    "greater than or equal to": "greater_than_or_equal",
    "at least": "greater_than_or_equal",
    "<": "less_than",
    "less than": "less_than",
    "is less than": "less_than",
    "fewer than": "less_than",
    "below": "less_than",
    "under": "less_than",
    "before": "less_than",
    "is before": "less_than",
    "<=": "less_than_or_equal",
    "less than or equal": "less_than_or_equal",
    "less than or equal to": "less_than_or_equal",
    "at most": "less_than_or_equal",
    "between": "between",
    "is between": "between",
    "contains": "contains",
    "contain": "contains",
    "includes": "contains",
    "include": "contains",
    "not contains": "not_contains",
    "does not contain": "not_contains",
}

_SYNONYM_GROUPS: list[set[str]] = [
    {"sales", "revenue", "income", "turnover", "earnings", "amount"},
    {"cost", "expense", "spend", "price", "rate", "fee"},
    {"profit", "margin", "net", "gain"},
    {"quantity", "qty", "units", "unit", "volume", "count"},
    {"customer", "client", "buyer", "user", "member"},
    {"product", "item", "sku", "goods", "merchandise"},
    {"category", "type", "segment", "class", "department"},
    {"region", "area", "location", "territory", "zone", "country", "state", "city"},
    {"date", "time", "day", "month", "year", "timestamp"},
    {"discount", "rebate", "promo"},
]


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate that input is a Pandas DataFrame and return a defensive copy."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )
    return df.copy()


def _normalize_column_text(text: str) -> str:
    """Normalize camelCase and separators into lowercase space-separated words."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", spaced).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _singularize_word(word: str) -> str:
    """Basic English singularization preserving words like 'sales' and 'status'."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "les")):
        return word[:-1]
    return word


def _resolve_column_name(
    raw_name: str, columns: list[str]
) -> str:
    """Resolve a user-supplied column reference to an exact DataFrame column."""
    if raw_name in columns:
        return raw_name

    norm_target = _normalize_column_text(raw_name)
    singular_target = " ".join(_singularize_word(w) for w in norm_target.split())
    compact_target = norm_target.replace(" ", "")

    exact_matches: list[str] = []
    partial_matches: list[str] = []
    synonym_matches: list[str] = []

    target_tokens = {_singularize_word(w) for w in norm_target.split()}
    target_synonyms: set[str] = set()
    for group in _SYNONYM_GROUPS:
        if target_tokens & group:
            target_synonyms.update(group)

    for col in columns:
        norm_col = _normalize_column_text(col)
        singular_col = " ".join(_singularize_word(w) for w in norm_col.split())
        compact_col = norm_col.replace(" ", "")

        if norm_col == norm_target or singular_col == singular_target or compact_col == compact_target:
            exact_matches.append(col)
            continue

        col_tokens = {_singularize_word(w) for w in norm_col.split()}
        if target_tokens & col_tokens:
            partial_matches.append(col)
            continue

        if target_synonyms and (col_tokens & target_synonyms):
            synonym_matches.append(col)

    for bucket in (exact_matches, partial_matches, synonym_matches):
        if len(bucket) == 1:
            return bucket[0]
        if len(bucket) > 1:
            raise ValueError(
                f"Column reference '{raw_name}' is ambiguous and matches multiple "
                f"columns: {', '.join(bucket)}."
            )

    raise ValueError(
        f"Column '{raw_name}' was not found. Available columns: {', '.join(map(str, columns))}."
    )


def _normalize_operator(raw_operator: str) -> str:
    """Normalize an operator alias into a canonical supported operator."""
    if not isinstance(raw_operator, str):
        raise TypeError("Operator must be a string.")
    key = re.sub(r"\s+", " ", raw_operator.strip().lower())
    canonical = _OPERATOR_ALIASES.get(key, key)
    if canonical not in SUPPORTED_FILTER_OPERATORS:
        raise ValueError(
            f"Unsupported operator '{raw_operator}'. Supported operators: "
            f"{', '.join(sorted(SUPPORTED_FILTER_OPERATORS))}."
        )
    return canonical


def _coerce_numeric_value(value: Any, column: str) -> float:
    """Parse a scalar value into float for numerical filtering."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean value cannot be used for numerical column '{column}'.")
    if isinstance(value, (int, float, np.number)):
        result = float(value)
        if np.isnan(result) or np.isinf(result):
            raise ValueError(f"Invalid numeric boundary for column '{column}'.")
        return result
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        try:
            return float(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric value '{value}' for numerical column '{column}'."
            ) from exc
    raise ValueError(f"Invalid numeric value '{value}' for column '{column}'.")


def _coerce_datetime_value(value: Any, column: str) -> pd.Timestamp:
    """Parse a scalar value into a Pandas Timestamp for datetime filtering."""
    try:
        parsed = pd.to_datetime(value, errors="raise")
    except Exception as exc:
        raise ValueError(
            f"Invalid date/time value '{value}' for column '{column}'."
        ) from exc
    if pd.isna(parsed):
        raise ValueError(f"Invalid date/time value '{value}' for column '{column}'.")
    return parsed


def _build_condition_mask(
    series: pd.Series,
    column: str,
    operator: str,
    value: Any,
    value_end: Any = None,
    is_datetime_col: bool = False,
) -> pd.Series:
    """Build a boolean mask for one validated condition without mutating series."""
    is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
        series
    )
    is_bool = pd.api.types.is_bool_dtype(series)

    if operator in {"contains", "not_contains"}:
        if is_numeric or is_bool or is_datetime_col:
            raise ValueError(
                f"Operator '{operator}' is only supported for text/categorical columns, not '{column}'."
            )
        needle = "" if value is None else str(value).strip()
        if not needle:
            raise ValueError(f"Search keyword for '{column} {operator}' cannot be empty.")
        mask = series.astype("string").str.contains(needle, case=False, na=False, regex=False)
        return mask if operator == "contains" else (~mask & series.notna())

    if is_numeric:
        val1 = _coerce_numeric_value(value, column)
        if operator == "equals":
            return (series == val1).fillna(False)
        if operator == "not_equals":
            return (series != val1).fillna(False)
        if operator == "greater_than":
            return (series > val1).fillna(False)
        if operator == "greater_than_or_equal":
            return (series >= val1).fillna(False)
        if operator == "less_than":
            return (series < val1).fillna(False)
        if operator == "less_than_or_equal":
            return (series <= val1).fillna(False)
        if operator == "between":
            if value_end is None:
                raise ValueError(f"Operator 'between' requires a second bound for '{column}'.")
            val2 = _coerce_numeric_value(value_end, column)
            low, high = min(val1, val2), max(val1, val2)
            return ((series >= low) & (series <= high)).fillna(False)

    if is_datetime_col:
        dt_series = (
            series
            if pd.api.types.is_datetime64_any_dtype(series)
            else pd.to_datetime(series, errors="coerce", format="mixed")
        )
        dt1 = _coerce_datetime_value(value, column)
        if operator == "equals":
            return (dt_series == dt1).fillna(False)
        if operator == "not_equals":
            return (dt_series != dt1).fillna(False)
        if operator == "greater_than":
            return (dt_series > dt1).fillna(False)
        if operator == "greater_than_or_equal":
            return (dt_series >= dt1).fillna(False)
        if operator == "less_than":
            return (dt_series < dt1).fillna(False)
        if operator == "less_than_or_equal":
            return (dt_series <= dt1).fillna(False)
        if operator == "between":
            if value_end is None:
                raise ValueError(f"Operator 'between' requires an end date for '{column}'.")
            dt2 = _coerce_datetime_value(value_end, column)
            low, high = min(dt1, dt2), max(dt1, dt2)
            return ((dt_series >= low) & (dt_series <= high)).fillna(False)

    # Categorical / boolean / text column comparisons
    if operator in {
        "greater_than",
        "greater_than_or_equal",
        "less_than",
        "less_than_or_equal",
        "between",
    }:
        raise ValueError(
            f"Range/comparison operator '{operator}' is not supported on categorical column '{column}'."
        )

    if is_bool:
        val_str = str(value).strip().lower()
        if val_str in {"true", "1", "yes"}:
            bool_val = True
        elif val_str in {"false", "0", "no"}:
            bool_val = False
        else:
            raise ValueError(f"Invalid boolean value '{value}' for column '{column}'.")
        return (series == bool_val).fillna(False) if operator == "equals" else (series != bool_val).fillna(False)

    target_text = str(value).strip().lower()
    normalized_series = series.astype("string").str.strip().str.lower()
    if operator == "equals":
        return (normalized_series == target_text).fillna(False)
    return ((normalized_series != target_text) & series.notna()).fillna(False)


def filter_dataset(
    df: pd.DataFrame,
    conditions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Filter a DataFrame safely using validated AND conditions.

    Each condition dict must include 'column', 'operator', and 'value'
    (plus 'value_end' when operator is 'between').
    """
    working_df = _validate_dataframe(df)
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("At least one filter condition must be provided.")

    if working_df.shape[1] == 0:
        raise ValueError("Cannot filter a DataFrame with no columns.")

    classified = classify_columns(working_df)
    datetime_cols = set(classified["datetime"])
    columns = [str(c) for c in working_df.columns]
    working_df.columns = columns

    combined_mask = pd.Series(True, index=working_df.index)
    normalized_conditions: list[dict[str, Any]] = []
    condition_descriptions: list[str] = []

    for cond in conditions:
        if not isinstance(cond, dict):
            raise TypeError("Each condition must be a dictionary.")
        raw_col = cond.get("column")
        raw_op = cond.get("operator")
        value = cond.get("value")
        value_end = cond.get("value_end")

        if not raw_col or not raw_op:
            raise ValueError("Each condition must specify 'column' and 'operator'.")
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Filter value for column '{raw_col}' cannot be empty.")

        col = _resolve_column_name(str(raw_col), columns)
        op = _normalize_operator(str(raw_op))

        mask = _build_condition_mask(
            working_df[col],
            column=col,
            operator=op,
            value=value,
            value_end=value_end,
            is_datetime_col=(col in datetime_cols),
        )
        combined_mask &= mask

        clean_cond = {
            "column": col,
            "operator": op,
            "value": value,
        }
        if op == "between":
            clean_cond["value_end"] = value_end
            condition_descriptions.append(f"{col} between {value} and {value_end}")
        else:
            condition_descriptions.append(f"{col} {op.replace('_', ' ')} '{value}'")
        normalized_conditions.append(clean_cond)

    filtered_df = working_df.loc[combined_mask].reset_index(drop=True)
    explanation = (
        f"Matched {len(filtered_df):,} of {len(working_df):,} row(s) where "
        + " AND ".join(condition_descriptions)
        + "."
    )

    return {
        "filtered_df": filtered_df,
        "matched_count": int(len(filtered_df)),
        "original_count": int(len(working_df)),
        "conditions_applied": normalized_conditions,
        "explanation": explanation,
    }


def _strip_quotes(text: str) -> str:
    """Remove matching surrounding single or double quotes from a literal."""
    cleaned = text.strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == "'" and cleaned[-1] == "'")
        or (cleaned[0] == '"' and cleaned[-1] == '"')
    ):
        return cleaned[1:-1].strip()
    return cleaned


def _split_and_clauses(where_body: str) -> list[str]:
    """Split a WHERE clause on 'AND' while preserving 'between X and Y'."""
    protected = re.sub(
        r"(between\s+(?:'[^']*'|\"[^\"]*\"|\S+))\s+\band\b\s+",
        r"\1 __BETWEEN_AND__ ",
        where_body,
        flags=re.IGNORECASE,
    )
    parts = [p.strip() for p in re.split(r"\s+\band\b\s+", protected, flags=re.IGNORECASE) if p.strip()]
    return [p.replace("__BETWEEN_AND__", "and") for p in parts]


def _parse_single_clause(clause: str) -> dict[str, Any]:
    """Parse one conditional clause like 'Quantity is greater than 10'."""
    cleaned = clause.strip().rstrip("?.!")

    # Pattern 1: <col> [is] between <v1> and <v2>
    between_match = re.match(
        r"^(?P<col>.+?)\s+(?:is\s+)?between\s+(?P<v1>.+?)\s+and\s+(?P<v2>.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if between_match:
        return {
            "column": between_match.group("col").strip(),
            "operator": "between",
            "value": _strip_quotes(between_match.group("v1")),
            "value_end": _strip_quotes(between_match.group("v2")),
        }

    # Pattern 2: symbolic operators (>=, <=, !=, <>, >, <, ==, =)
    sym_match = re.match(
        r"^(?P<col>.+?)\s*(?P<op>>=|<=|!=|<>|==|=|>|<)\s*(?P<val>.+)$",
        cleaned,
    )
    if sym_match:
        return {
            "column": sym_match.group("col").strip(),
            "operator": sym_match.group("op"),
            "value": _strip_quotes(sym_match.group("val")),
        }

    # Pattern 3: phrase operators (ordered longest first)
    phrase_ops = sorted(_OPERATOR_ALIASES.keys(), key=len, reverse=True)
    word_ops = [op for op in phrase_ops if op.replace(" ", "").isalpha()]
    ops_regex = "|".join(re.escape(op) for op in word_ops)
    text_match = re.match(
        rf"^(?P<col>.+?)\s+(?P<op>{ops_regex})\s+(?P<val>.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if text_match:
        return {
            "column": text_match.group("col").strip(),
            "operator": text_match.group("op"),
            "value": _strip_quotes(text_match.group("val")),
        }

    raise ValueError(
        f"Could not parse condition '{clause}'. Use forms like "
        "'Region is West', 'Quantity > 10', or 'Price between 100 and 500'."
    )


def parse_conditional_query(df: pd.DataFrame, query: str) -> list[dict[str, Any]]:
    """Parse a natural-language query containing a WHERE clause into conditions."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Conditional query cannot be empty.")

    parts = re.split(r"\bwhere\b", query.strip(), maxsplit=1, flags=re.IGNORECASE)
    if len(parts) < 2 or not parts[1].strip():
        raise ValueError(
            "Expected a 'where' condition (e.g., 'Show sales where Region is West')."
        )

    clauses = _split_and_clauses(parts[1])
    if not clauses:
        raise ValueError("No filter conditions found after 'where'.")

    parsed_conditions = [_parse_single_clause(clause) for clause in clauses]
    # Validate columns & operators eagerly against df
    columns = [str(c) for c in df.columns]
    for cond in parsed_conditions:
        cond["column"] = _resolve_column_name(cond["column"], columns)
        cond["operator"] = _normalize_operator(cond["operator"])
    return parsed_conditions


def filter_by_natural_language(df: pd.DataFrame, query: str) -> dict[str, Any]:
    """Filter a DataFrame using a natural-language query with WHERE/AND conditions."""
    working_df = _validate_dataframe(df)
    conditions = parse_conditional_query(working_df, query)
    return filter_dataset(working_df, conditions)


# ---------------------------------------------------------------------------
# Part 2: Anomaly Detection (IQR and Z-score)
# ---------------------------------------------------------------------------


def detect_anomalies(
    df: pd.DataFrame,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """Detect numerical outliers using both IQR and Z-score methods.

    Returns a per-column summary table with counts, percentages, and bounds,
    along with row indices flagged by each method.
    """
    working_df = _validate_dataframe(df)
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be greater than 0.")
    if z_threshold <= 0:
        raise ValueError("z_threshold must be greater than 0.")

    summary_columns = [
        "Column",
        "Valid Count",
        "IQR Outliers",
        "IQR Outlier (%)",
        "IQR Lower Bound",
        "IQR Upper Bound",
        "Z-Score Outliers",
        "Z-Score Outlier (%)",
    ]

    if working_df.empty or working_df.shape[1] == 0:
        return {
            "summary_table": pd.DataFrame(columns=summary_columns),
            "iqr_outlier_indices": {},
            "zscore_outlier_indices": {},
            "total_iqr_outliers": 0,
            "total_zscore_outliers": 0,
            "message": "Dataset is empty; no anomalies can be detected.",
        }

    classified = classify_columns(working_df)
    if columns is None:
        target_columns = classified["numerical"]
    else:
        target_columns = []
        for col in columns:
            if col not in working_df.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
            if not pd.api.types.is_numeric_dtype(working_df[col]) or pd.api.types.is_bool_dtype(
                working_df[col]
            ):
                raise ValueError(f"Column '{col}' is not numerical.")
            target_columns.append(col)

    if not target_columns:
        return {
            "summary_table": pd.DataFrame(columns=summary_columns),
            "iqr_outlier_indices": {},
            "zscore_outlier_indices": {},
            "total_iqr_outliers": 0,
            "total_zscore_outliers": 0,
            "message": "No non-identifier numerical columns were found for anomaly detection.",
        }

    rows: list[dict[str, Any]] = []
    iqr_indices: dict[str, list[Any]] = {}
    z_indices: dict[str, list[Any]] = {}

    for col in target_columns:
        # Exclude NaN and +/- inf locally so mean/std/Z-score stay finite and accurate
        numeric_col = working_df[col].replace([np.inf, -np.inf], np.nan)
        valid = numeric_col.dropna()
        valid_count = int(len(valid))

        if valid_count == 0:
            rows.append(
                {
                    "Column": col,
                    "Valid Count": 0,
                    "IQR Outliers": 0,
                    "IQR Outlier (%)": 0.0,
                    "IQR Lower Bound": None,
                    "IQR Upper Bound": None,
                    "Z-Score Outliers": 0,
                    "Z-Score Outlier (%)": 0.0,
                }
            )
            iqr_indices[col] = []
            z_indices[col] = []
            continue

        # IQR method
        q1 = float(valid.quantile(0.25))
        q3 = float(valid.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - (iqr_multiplier * iqr)
        upper_bound = q3 + (iqr_multiplier * iqr)

        iqr_mask = (valid < lower_bound) | (valid > upper_bound)
        iqr_count = int(iqr_mask.sum())
        iqr_pct = round((iqr_count / valid_count) * 100, 2)
        iqr_indices[col] = valid.index[iqr_mask].tolist()

        # Z-score method (population std; 0 outliers if constant or < 2 values)
        std_val = float(valid.std(ddof=0)) if valid_count >= 2 else 0.0
        if std_val > 0:
            mean_val = float(valid.mean())
            z_scores = (valid - mean_val) / std_val
            z_mask = z_scores.abs() > z_threshold
            z_count = int(z_mask.sum())
            z_pct = round((z_count / valid_count) * 100, 2)
            z_indices[col] = valid.index[z_mask].tolist()
        else:
            z_count = 0
            z_pct = 0.0
            z_indices[col] = []

        rows.append(
            {
                "Column": col,
                "Valid Count": valid_count,
                "IQR Outliers": iqr_count,
                "IQR Outlier (%)": iqr_pct,
                "IQR Lower Bound": round(lower_bound, 4),
                "IQR Upper Bound": round(upper_bound, 4),
                "Z-Score Outliers": z_count,
                "Z-Score Outlier (%)": z_pct,
            }
        )

    summary_df = pd.DataFrame(rows, columns=summary_columns)
    total_iqr = int(summary_df["IQR Outliers"].sum())
    total_z = int(summary_df["Z-Score Outliers"].sum())

    return {
        "summary_table": summary_df,
        "iqr_outlier_indices": iqr_indices,
        "zscore_outlier_indices": z_indices,
        "total_iqr_outliers": total_iqr,
        "total_zscore_outliers": total_z,
        "message": (
            f"Analyzed {len(target_columns)} numerical column(s): detected "
            f"{total_iqr} IQR outlier(s) and {total_z} Z-score outlier(s)."
        ),
    }


# ---------------------------------------------------------------------------
# Part 3: Automatic Business Insights
# ---------------------------------------------------------------------------


def generate_business_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Generate automated, evidence-backed business insights from a DataFrame."""
    working_df = _validate_dataframe(df)
    if working_df.empty or working_df.shape[1] == 0:
        return {
            "insights": [],
            "summary": "Dataset is empty; no business insights could be generated.",
        }

    profile = profile_dataset(working_df)
    classified = classify_columns(working_df)
    missing_info = detect_missing_values(working_df)
    insights: list[dict[str, str]] = []

    # 1. Data quality insight (missing values & duplicates)
    total_cells = profile["total_rows"] * profile["total_columns"]
    total_missing = missing_info["total_missing"]
    if total_missing > 0 and total_cells > 0:
        missing_pct = round((total_missing / total_cells) * 100, 2)
        worst_col = max(
            missing_info["missing_by_column"],
            key=lambda c: missing_info["missing_by_column"][c],
        )
        worst_pct = missing_info["missing_percentage_by_column"][worst_col]
        insights.append(
            {
                "category": "Data Quality",
                "title": "Missing Value Concentration",
                "detail": (
                    f"{total_missing:,} cell(s) ({missing_pct:.2f}%) are missing. "
                    f"'{worst_col}' has the highest missing rate at {worst_pct:.2f}%."
                ),
            }
        )
    else:
        insights.append(
            {
                "category": "Data Quality",
                "title": "Complete Dataset",
                "detail": "No missing values were found across any columns.",
            }
        )

    if profile["duplicate_rows"] > 0:
        dup_pct = round((profile["duplicate_rows"] / profile["total_rows"]) * 100, 2)
        insights.append(
            {
                "category": "Data Quality",
                "title": "Duplicate Records Detected",
                "detail": (
                    f"{profile['duplicate_rows']:,} duplicate row(s) ({dup_pct:.2f}% of rows) "
                    "were identified and may affect totals if not cleaned."
                ),
            }
        )

    numeric_cols = classified["numerical"]
    categorical_cols = classified["categorical"]
    datetime_cols = classified["datetime"]

    # 2. Category concentration / top performer insight
    if categorical_cols and numeric_cols:
        cat_col = next(
            (c for c in categorical_cols if 2 <= working_df[c].dropna().nunique() <= 25),
            None,
        )
        num_col = numeric_cols[0]
        if cat_col is not None:
            paired = working_df[[cat_col, num_col]].dropna()
            if not paired.empty:
                grouped = (
                    paired.groupby(cat_col, as_index=False)[num_col]
                    .sum()
                    .sort_values(by=num_col, ascending=False)
                )
                total_metric = float(grouped[num_col].sum())
                top_name = grouped[cat_col].iloc[0]
                top_val = float(grouped[num_col].iloc[0])
                if total_metric > 0:
                    share = round((top_val / total_metric) * 100, 2)
                    insights.append(
                        {
                            "category": "Performance Driver",
                            "title": f"Top {cat_col} by {num_col}",
                            "detail": (
                                f"'{top_name}' leads '{cat_col}', contributing {top_val:,.2f} "
                                f"({share:.2f}% of total {num_col})."
                            ),
                        }
                    )
                else:
                    insights.append(
                        {
                            "category": "Performance Driver",
                            "title": f"Top {cat_col} by {num_col}",
                            "detail": (
                                f"'{top_name}' has the highest total {num_col} at {top_val:,.2f}."
                            ),
                        }
                    )

    # 3. Correlation insight
    if len(numeric_cols) >= 2:
        corr_matrix = working_df[numeric_cols].corr(numeric_only=True)
        best_pair: tuple[str, str, float] | None = None
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                val = corr_matrix.loc[c1, c2]
                if pd.notna(val):
                    if best_pair is None or abs(float(val)) > abs(best_pair[2]):
                        best_pair = (c1, c2, float(val))
        if best_pair is not None and abs(best_pair[2]) >= 0.5:
            direction = "positive" if best_pair[2] > 0 else "negative"
            insights.append(
                {
                    "category": "Relationship",
                    "title": f"Strong {direction.title()} Correlation",
                    "detail": (
                        f"'{best_pair[0]}' and '{best_pair[1]}' show a {direction} "
                        f"Pearson correlation of {best_pair[2]:.2f}."
                    ),
                }
            )

    # 4. Anomaly insight
    anomaly_report = detect_anomalies(working_df)
    summary_table = anomaly_report["summary_table"]
    if not summary_table.empty:
        outlier_cols = summary_table[summary_table["IQR Outliers"] > 0]
        if not outlier_cols.empty:
            top_outlier = outlier_cols.sort_values(
                by="IQR Outliers", ascending=False
            ).iloc[0]
            insights.append(
                {
                    "category": "Anomaly Alert",
                    "title": f"Outliers Detected in {top_outlier['Column']}",
                    "detail": (
                        f"'{top_outlier['Column']}' has {int(top_outlier['IQR Outliers'])} "
                        f"IQR outlier(s) ({top_outlier['IQR Outlier (%)']:.2f}% of valid rows)."
                    ),
                }
            )

    # 5. Trend insight (date + primary numerical column)
    if datetime_cols and numeric_cols:
        date_col = datetime_cols[0]
        num_col = numeric_cols[0]
        trend_df = working_df[[date_col, num_col]].copy()
        if not pd.api.types.is_datetime64_any_dtype(trend_df[date_col]):
            trend_df[date_col] = pd.to_datetime(
                trend_df[date_col], errors="coerce", format="mixed"
            )
        trend_df = trend_df.dropna(subset=[date_col, num_col])
        if trend_df[date_col].nunique() >= 2:
            daily = (
                trend_df.groupby(date_col, as_index=False)[num_col]
                .sum()
                .sort_values(by=date_col)
            )
            first_val = float(daily[num_col].iloc[0])
            last_val = float(daily[num_col].iloc[-1])
            change = last_val - first_val
            direction = "increased" if change > 0 else "decreased" if change < 0 else "remained flat"
            if first_val != 0 and change != 0:
                pct_change = round((change / abs(first_val)) * 100, 2)
                detail = (
                    f"Total '{num_col}' {direction} by {abs(change):,.2f} "
                    f"({pct_change:+.2f}%) from {daily[date_col].iloc[0].date()} "
                    f"to {daily[date_col].iloc[-1].date()}."
                )
            else:
                detail = (
                    f"Total '{num_col}' {direction} from {first_val:,.2f} to {last_val:,.2f} "
                    f"between {daily[date_col].iloc[0].date()} and {daily[date_col].iloc[-1].date()}."
                )
            insights.append(
                {
                    "category": "Trend",
                    "title": f"{num_col} Over Time",
                    "detail": detail,
                }
            )

    return {
        "insights": insights,
        "summary": f"Generated {len(insights)} data-backed business insight(s).",
    }

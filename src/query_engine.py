"""Natural-language query engine for SmartSheet.

Interprets structured analytical questions about a Pandas DataFrame using
safe, deterministic column matching and intent detection. All calculations
are executed strictly via Pandas and existing SmartSheet modules—never with
eval(), exec(), or generated code execution.
"""

import re
from typing import Any

import pandas as pd

from src.advanced_analysis import (
    _SYNONYM_GROUPS,
    detect_anomalies,
    filter_by_natural_language,
    generate_business_insights,
)
from src.cleaner import detect_missing_values
from src.derived_metrics import compute_derived_metric, infer_derived_metric
from src.profiler import profile_dataset
from src.visualizer import classify_columns


_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "in",
    "of",
    "on",
    "at",
    "to",
    "for",
    "by",
    "from",
    "with",
    "about",
    "this",
    "that",
    "these",
    "those",
    "what",
    "which",
    "who",
    "how",
    "many",
    "much",
    "show",
    "me",
    "give",
    "tell",
    "find",
    "get",
    "calculate",
    "compute",
    "value",
    "values",
    "data",
    "dataset",
    "column",
    "columns",
    "there",
    "any",
    "all",
    "does",
    "do",
    "has",
    "have",
    "and",
    "or",
    "between",
    "across",
    "per",
    "most",
    "least",
    "highest",
    "lowest",
    "maximum",
    "minimum",
    "max",
    "min",
    "average",
    "mean",
    "total",
    "sum",
    "top",
    "bottom",
    "compare",
    "correlation",
    "summarize",
    "summary",
    "describe",
    "overview",
    "rows",
    "row",
    "records",
    "record",
    "missing",
    "null",
    "nulls",
    "nan",
    "empty",
    "blank",
    "frequently",
    "frequent",
    "common",
    "often",
    "occurs",
    "occur",
}

_SUPPORTED_EXAMPLES = [
    "Summarize the dataset",
    "How many rows are in this dataset?",
    "Are there any missing values?",
    "Which column has the most missing values?",
    "What is the total of <numerical column>?",
    "What is the average value of <numerical column>?",
    "Which <category column> has the highest <numerical column>?",
    "Compare <numerical column> across <category column>",
    "Show the top 5 values of <numerical column>",
    "Show the correlation between numerical columns",
    "Show records where <column> is <value>",
    "Detect outliers or anomalies",
    "Generate business insights",
]


def _normalize_text(text: str) -> str:
    """Split camelCase/separators and normalize text to lowercase space-separated tokens."""
    # Insert space before uppercase letters in camelCase (e.g., UnitPrice -> Unit Price)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text))
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", spaced).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _singularize_token(token: str) -> str:
    """Return a basic singular form for simple English plural nouns."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ses") or token.endswith("xes") or token.endswith("ches") or token.endswith("shes"):
        return token[:-2]
    # Keep words like 'sales', 'status', 'address' intact
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "les")):
        return token[:-1]
    return token


def _singularize_phrase(phrase: str) -> str:
    """Normalize each token in a phrase to its basic singular form."""
    return " ".join(_singularize_token(tok) for tok in phrase.split())


def _build_response(
    *,
    question: str,
    detected_intent: str,
    selected_columns: list[str],
    answer: str,
    result_data: pd.DataFrame | None,
    explanation: str,
    confidence: str,
    validation_status: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Build a consistent structured query response dictionary."""
    return {
        "question": question,
        "detected_intent": detected_intent,
        "selected_columns": selected_columns,
        "answer": answer,
        "result_data": result_data,
        "explanation": explanation,
        "confidence": confidence,
        "validation_status": validation_status,
        "error": error,
    }


def _match_columns(
    question: str,
    columns: list[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """Match column names referenced in a natural-language question.

    Supports exact phrase, singular/plural, camelCase/compact, partial token,
    and common business-synonym matching while preserving ambiguity detection.

    Returns:
        A tuple of (unambiguously_matched_columns, ambiguous_groups) where
        ambiguous_groups maps a matched token/phrase to the competing columns.
    """
    norm_question = _normalize_text(question)
    singular_question = _singularize_phrase(norm_question)
    question_tokens = [
        tok for tok in norm_question.split() if tok not in _STOPWORDS
    ]
    singular_question_tokens = {_singularize_token(tok) for tok in question_tokens}

    exact_matches: list[str] = []
    partial_candidates: dict[str, list[str]] = {}
    synonym_candidates: dict[str, list[str]] = {}

    # Map each query token to any synonym group it belongs to
    active_synonym_groups: list[tuple[str, set[str]]] = []
    for tok in sorted(singular_question_tokens):
        for group in _SYNONYM_GROUPS:
            if tok in group:
                active_synonym_groups.append((tok, group))

    for col in columns:
        norm_col = _normalize_text(col)
        if not norm_col:
            continue
        singular_col = _singularize_phrase(norm_col)

        # Tier 1: whole-phrase match on normalized, singularized, or compact column name
        compact_col = norm_col.replace(" ", "")
        exact_pattern = rf"(?:^|\s){re.escape(norm_col)}(?:\s|$)"
        singular_pattern = rf"(?:^|\s){re.escape(singular_col)}(?:\s|$)"
        compact_pattern = rf"(?:^|\s){re.escape(compact_col)}(?:\s|$)"
        if (
            re.search(exact_pattern, norm_question)
            or re.search(singular_pattern, singular_question)
            or re.search(compact_pattern, norm_question)
        ):
            exact_matches.append(col)
            continue

        # Tier 2: significant token overlap (only when exact phrase did not match)
        col_tokens = [
            _singularize_token(tok)
            for tok in norm_col.split()
            if tok not in _STOPWORDS
        ]
        overlap = [tok for tok in col_tokens if tok in singular_question_tokens]
        if overlap:
            key = " ".join(sorted(set(overlap)))
            partial_candidates.setdefault(key, []).append(col)
            continue

        # Tier 3: common synonym group matching
        col_token_set = set(col_tokens)
        for query_tok, group in active_synonym_groups:
            if col_token_set & group:
                synonym_candidates.setdefault(query_tok, []).append(col)

    matched: list[str] = list(exact_matches)
    ambiguous: dict[str, list[str]] = {}

    for token_key, candidate_cols in partial_candidates.items():
        # Filter out candidates already superseded by an exact match containing the token
        remaining = [
            c
            for c in candidate_cols
            if not any(
                token_key in _singularize_phrase(_normalize_text(ex))
                for ex in exact_matches
            )
        ]
        if not remaining:
            continue
        if len(remaining) == 1:
            if remaining[0] not in matched:
                matched.append(remaining[0])
        else:
            ambiguous[token_key] = remaining

    for syn_token, candidate_cols in synonym_candidates.items():
        # Skip synonym candidates if an exact or partial match already resolved this synonym group
        group_for_tok = next(
            (g for t, g in active_synonym_groups if t == syn_token), set()
        )
        already_resolved_in_group = any(
            set(
                _singularize_token(w)
                for w in _normalize_text(m).split()
                if w not in _STOPWORDS
            )
            & group_for_tok
            for m in matched
        )
        if already_resolved_in_group:
            continue
        unique_candidates = list(dict.fromkeys(candidate_cols))
        if len(unique_candidates) == 1:
            if unique_candidates[0] not in matched:
                matched.append(unique_candidates[0])
        elif len(unique_candidates) > 1:
            ambiguous[syn_token] = unique_candidates

    return matched, ambiguous


def _resolve_columns_by_role(
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
    classified: dict[str, list[str]],
    desired_role: str,
) -> tuple[list[str], str | None]:
    """Extract matched columns of a given role or return an ambiguity message."""
    role_set = set(classified[desired_role])
    role_matches = [col for col in matched_cols if col in role_set]

    if role_matches:
        return role_matches, None

    for token_key, candidates in ambiguous_groups.items():
        role_candidates = [col for col in candidates if col in role_set]
        if len(role_candidates) == 1:
            return role_candidates, None
        if len(role_candidates) > 1:
            return [], (
                f"Your reference to '{token_key}' matches multiple {desired_role} "
                f"columns: {', '.join(role_candidates)}. Please specify the exact column name."
            )

    return [], None


def _extract_top_n(question: str, default_n: int = 5) -> int:
    """Extract the requested N in 'top N' or 'bottom N' queries."""
    match = re.search(r"\b(?:top|bottom|highest|lowest|first)\s+(\d+)\b", question.lower())
    if not match:
        return default_n
    n_val = int(match.group(1))
    return max(1, min(n_val, 100))


_CURRENCY_TOKENS = {
    "sales",
    "revenue",
    "price",
    "cost",
    "profit",
    "amount",
    "income",
    "expense",
    "spend",
    "turnover",
    "earnings",
    "margin",
}


def _is_currency_metric(column_name: str | None) -> bool:
    """Return True when a column name clearly represents a monetary metric."""
    if not column_name:
        return False
    tokens = set(re.sub(r"[^a-zA-Z0-9]+", " ", str(column_name).lower()).split())
    return bool(tokens & _CURRENCY_TOKENS)


def _format_number(value: Any, is_currency: bool = False) -> str:
    """Format numeric values cleanly for natural-language answers."""
    if isinstance(value, (int,)) and not isinstance(value, bool):
        formatted = f"{value:,}"
        return f"${formatted}" if is_currency else formatted
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if num.is_integer():
        formatted = f"{int(num):,}"
    else:
        formatted = f"{num:,.2f}"
    if is_currency:
        if formatted.startswith("-"):
            return f"-${formatted[1:]}"
        return f"${formatted}"
    return formatted


def _detect_intent(question: str) -> str:
    """Classify the user's question into a supported analytical intent."""
    q = question.lower().strip()

    # Check if the question explicitly asks for code execution or unsupported tasks
    if re.search(r"\b(predict|forecast|email|send|delete|drop|update|insert|train|sql|python|script)\b", q):
        return "unsupported"

    # Conditional WHERE query (e.g. "Show sales where Region is West")
    if re.search(r"\bwhere\b", q):
        return "conditional_filter"

    # Anomaly / outlier detection
    if re.search(r"\b(outlier|outliers|anomal\w*)\b", q):
        return "anomaly_detection"

    # Automated business insights
    if re.search(r"\b(insight|insights|takeaway|takeaways|finding|findings)\b", q):
        return "business_insights"

    # Most missing values column (must precede generic missing values & group extremum)
    if (
        ("missing" in q or "null" in q or "nan" in q or "blank" in q)
        and re.search(r"\b(which|what)\b.*\bcolumn\b", q)
        and re.search(r"\b(most|highest|largest|greatest|max)\b", q)
    ):
        return "most_missing_column"

    # Missing values check / count
    if re.search(r"\b(missing|null|nulls|nan|blanks?|empty\s+values?)\b", q):
        return "missing_values"

    # Row count
    if re.search(r"\bhow\s+many\s+(rows|records|entries|observations)\b", q) or re.search(
        r"\b(row\s+count|number\s+of\s+(rows|records|entries)|total\s+rows)\b", q
    ):
        return "row_count"

    # Dataset summary
    if re.search(r"\b(summarize|summary|overview|describe\s+(the\s+)?dataset)\b", q):
        return "dataset_summary"

    # Correlation
    if re.search(r"\b(correlat\w*|relationship\s+between\s+numerical)\b", q):
        return "correlation"

    # Top / Bottom N
    if re.search(r"\b(top|bottom)\s*\d*\b", q) or re.search(
        r"\b(highest|lowest)\s+\d+\b", q
    ):
        return "top_n"

    # Most frequent category
    if re.search(
        r"\b(most\s+frequent\w*|occurs?\s+most|most\s+common|appear\w*\s+most|mode)\b",
        q,
    ):
        return "most_frequent_category"

    # Min and Max together (check before group extremum so "What is min or max" routes here)
    has_min = bool(re.search(r"\b(min|minimum|smallest|lowest)\b", q))
    has_max = bool(re.search(r"\b(max|maximum|largest|highest|biggest)\b", q))
    if has_min and has_max:
        return "column_min_max"

    # Explicit overall total across all rows ("total sales across all products")
    if re.search(r"\b(total|sum)\b", q) and re.search(
        r"\b(across|for|of)\s+all\b", q
    ):
        return "column_sum"

    # Explicit individual transaction max/min ("highest individual transaction")
    if re.search(r"\b(individual|single)\s+(transaction|order|sale|record|entry|value)\b", q):
        if has_max and not has_min:
            return "column_max"
        if has_min and not has_max:
            return "column_min"

    # Group extremum: "which <category> has/generated the highest/lowest <metric>"
    if re.search(r"\bwhich\b", q) and re.search(
        r"\b(highest|most|largest|greatest|biggest|best|lowest|least|smallest|worst)\b",
        q,
    ) and not re.search(r"\bwhich\s+value\b", q):
        return "group_extremum"

    # Group comparison / grouped SUM:
    # "for each <col>", "for every <col>", "break down ... by <col>",
    # "compare <metric> across/by <col>", "<metric> by/per <col>"
    if re.search(
        r"\b(for\s+each|for\s+every|break\s*down|breakdown|compare|comparison|across|by|per)\b",
        q,
    ) and (
        re.search(
            r"\b(for\s+each|for\s+every|break\s*down|breakdown|compare|comparison|across|per)\b",
            q,
        )
        or re.search(r"\b(average|mean|total|sum|metric|sales|revenue|profit)\s+.*\bby\b", q)
        or re.search(r"\bby\s+(?:each\s+)?[a-z0-9_]+\b", q)
    ):
        return "group_comparison"

    if has_min:
        return "column_min"
    if has_max:
        return "column_max"

    # Average / Mean
    if re.search(r"\b(average|avg|mean)\b", q):
        return "column_average"

    # Sum / Total
    if re.search(r"\b(total|sum)\b", q):
        return "column_sum"

    return "unsupported"


def _handle_row_count(df: pd.DataFrame, question: str) -> dict[str, Any]:
    total_rows = len(df)
    total_cols = df.shape[1]
    result_df = pd.DataFrame(
        [{"Metric": "Total Rows", "Value": total_rows}, {"Metric": "Total Columns", "Value": total_cols}]
    )
    return _build_response(
        question=question,
        detected_intent="row_count",
        selected_columns=[],
        answer=f"There are {total_rows:,} row(s) and {total_cols} column(s) in this dataset.",
        result_data=result_df,
        explanation="Counted rows and columns directly from the active Pandas DataFrame.",
        confidence="high",
        validation_status="valid",
    )


def _handle_dataset_summary(
    df: pd.DataFrame,
    question: str,
    classified: dict[str, list[str]],
) -> dict[str, Any]:
    profile = profile_dataset(df)
    if profile["is_empty"]:
        return _build_response(
            question=question,
            detected_intent="dataset_summary",
            selected_columns=[],
            answer=(
                f"The dataset is empty ({profile['total_rows']} rows, "
                f"{profile['total_columns']} columns)."
            ),
            result_data=profile["column_summary"] if not profile["column_summary"].empty else None,
            explanation="Inspected dataset dimensions and column metadata using the SmartSheet profiler.",
            confidence="high",
            validation_status="valid",
        )

    answer = (
        f"This dataset has {profile['total_rows']:,} rows and {profile['total_columns']} columns "
        f"({len(classified['numerical'])} numerical, {len(classified['categorical'])} categorical, "
        f"{len(classified['datetime'])} date/time, and {len(classified['identifier'])} identifier). "
        f"It contains {profile['total_missing_values']:,} missing value(s) and "
        f"{profile['duplicate_rows']:,} duplicate row(s)."
    )
    return _build_response(
        question=question,
        detected_intent="dataset_summary",
        selected_columns=list(df.columns),
        answer=answer,
        result_data=profile["column_summary"],
        explanation="Generated dataset dimensions, column classifications, missing counts, and duplicates using profile_dataset and classify_columns.",
        confidence="high",
        validation_status="valid",
    )


def _handle_missing_values(
    df: pd.DataFrame,
    question: str,
    intent: str,
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
) -> dict[str, Any]:
    if df.shape[1] == 0:
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=[],
            answer="The dataset has no columns to check for missing values.",
            result_data=None,
            explanation="DataFrame has 0 columns.",
            confidence="high",
            validation_status="empty",
            error="Dataset has no columns.",
        )

    missing_info = detect_missing_values(df)
    missing_by_col = missing_info["missing_by_column"]
    missing_pct = missing_info["missing_percentage_by_column"]

    table_df = pd.DataFrame(
        [
            {
                "Column": col,
                "Missing Count": missing_by_col[col],
                "Missing (%)": missing_pct[col],
            }
            for col in missing_by_col
        ]
    ).sort_values(by="Missing Count", ascending=False).reset_index(drop=True)

    if intent == "most_missing_column":
        max_missing = max(missing_by_col.values(), default=0)
        if max_missing == 0:
            return _build_response(
                question=question,
                detected_intent=intent,
                selected_columns=[],
                answer="No columns have missing values (0 missing values across the dataset).",
                result_data=table_df,
                explanation="Checked missing value counts per column using detect_missing_values().",
                confidence="high",
                validation_status="valid",
            )
        top_cols = [col for col, cnt in missing_by_col.items() if cnt == max_missing]
        pct = missing_pct[top_cols[0]]
        col_text = ", ".join(top_cols)
        verb = "have" if len(top_cols) > 1 else "has"
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=top_cols,
            answer=f"{col_text} {verb} the most missing values with {max_missing:,} missing entry/entries ({pct:.2f}%).",
            result_data=table_df,
            explanation="Computed per-column missing counts and percentages via detect_missing_values() and selected the maximum.",
            confidence="high",
            validation_status="valid",
        )

    # Specific column missing-value query if user named a column
    if matched_cols:
        col = matched_cols[0]
        cnt = missing_by_col[col]
        pct = missing_pct[col]
        col_df = table_df[table_df["Column"] == col].reset_index(drop=True)
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=[col],
            answer=f"Column '{col}' has {cnt:,} missing value(s) ({pct:.2f}%).",
            result_data=col_df,
            explanation=f"Checked missing values in column '{col}' using detect_missing_values().",
            confidence="high",
            validation_status="valid",
        )

    if ambiguous_groups:
        first_token, candidates = next(iter(ambiguous_groups.items()))
        return _build_response(
            question=question,
            detected_intent="ambiguous",
            selected_columns=[],
            answer=f"Your question about '{first_token}' matches multiple columns: {', '.join(candidates)}.",
            result_data=None,
            explanation="Multiple columns matched the query token; refusing to guess.",
            confidence="low",
            validation_status="ambiguous",
            error=f"Ambiguous column reference '{first_token}': {', '.join(candidates)}.",
        )

    total_missing = missing_info["total_missing"]
    cols_with_missing = missing_info["columns_with_missing"]
    if total_missing == 0:
        answer = "No missing values were found in this dataset."
    else:
        answer = (
            f"Yes, there are {total_missing:,} missing value(s) across "
            f"{len(cols_with_missing)} column(s): {', '.join(cols_with_missing)}."
        )

    return _build_response(
        question=question,
        detected_intent=intent,
        selected_columns=cols_with_missing,
        answer=answer,
        result_data=table_df,
        explanation="Counted missing values across all columns using detect_missing_values().",
        confidence="high",
        validation_status="valid",
    )


def _handle_correlation(
    df: pd.DataFrame,
    question: str,
    classified: dict[str, list[str]],
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
) -> dict[str, Any]:
    num_cols = classified["numerical"]
    if len(num_cols) < 2:
        return _build_response(
            question=question,
            detected_intent="correlation",
            selected_columns=num_cols,
            answer="Correlation requires at least two numerical columns.",
            result_data=None,
            explanation="Fewer than two non-identifier numerical columns were found.",
            confidence="high",
            validation_status="unsupported",
            error="At least two numerical columns are required for correlation analysis.",
        )

    # If user explicitly named 2+ numerical columns, restrict to those; otherwise check ambiguity or use all numerical columns
    matched_num, amb_error = _resolve_columns_by_role(
        matched_cols, ambiguous_groups, classified, "numerical"
    )
    if amb_error:
        return _build_response(
            question=question,
            detected_intent="ambiguous",
            selected_columns=[],
            answer=amb_error,
            result_data=None,
            explanation="Ambiguous column reference in correlation query.",
            confidence="low",
            validation_status="ambiguous",
            error=amb_error,
        )

    target_cols = matched_num if len(matched_num) >= 2 else num_cols
    corr_matrix = df[target_cols].corr(numeric_only=True)

    # Build clean pairwise table
    pairs: list[dict[str, Any]] = []
    for i in range(len(target_cols)):
        for j in range(i + 1, len(target_cols)):
            c1, c2 = target_cols[i], target_cols[j]
            corr_val = corr_matrix.loc[c1, c2]
            pairs.append(
                {
                    "Column 1": c1,
                    "Column 2": c2,
                    "Correlation": None if pd.isna(corr_val) else round(float(corr_val), 4),
                }
            )

    pairs_df = pd.DataFrame(pairs)
    valid_pairs = pairs_df.dropna(subset=["Correlation"])

    if valid_pairs.empty:
        return _build_response(
            question=question,
            detected_intent="correlation",
            selected_columns=target_cols,
            answer="Correlation could not be computed because the selected numerical columns lack sufficient varying non-null pairs.",
            result_data=corr_matrix.reset_index().rename(columns={"index": "Column"}),
            explanation="Calculated Pearson correlation matrix with Pandas .corr(), yielding NaN due to missing or constant values.",
            confidence="medium",
            validation_status="valid",
        )

    strongest_idx = valid_pairs["Correlation"].abs().idxmax()
    strongest = valid_pairs.loc[strongest_idx]
    answer = (
        f"Computed correlations across {len(target_cols)} numerical column(s). "
        f"The strongest relationship is between '{strongest['Column 1']}' and "
        f"'{strongest['Column 2']}' (r = {strongest['Correlation']:.4f})."
    )
    if len(target_cols) == 2:
        answer = (
            f"The Pearson correlation between '{strongest['Column 1']}' and "
            f"'{strongest['Column 2']}' is {strongest['Correlation']:.4f}."
        )

    return _build_response(
        question=question,
        detected_intent="correlation",
        selected_columns=target_cols,
        answer=answer,
        result_data=pairs_df,
        explanation=f"Computed pairwise Pearson correlation coefficients on {target_cols} using Pandas .corr().",
        confidence="high",
        validation_status="valid",
    )


def _select_single_column_for_role(
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
    classified: dict[str, list[str]],
    role: str,
    allow_sole_fallback: bool = True,
) -> tuple[str | None, str, str | None]:
    """Resolve one column for a given role, returning (col, confidence, error_msg)."""
    role_cols = classified[role]
    if not role_cols:
        return None, "low", f"No {role} columns were found in this dataset."

    matched_role, amb_error = _resolve_columns_by_role(
        matched_cols, ambiguous_groups, classified, role
    )
    if amb_error:
        return None, "low", amb_error

    if len(matched_role) == 1:
        return matched_role[0], "high", None
    if len(matched_role) > 1:
        return (
            None,
            "low",
            f"Multiple {role} columns were mentioned ({', '.join(matched_role)}). Please ask about one column at a time.",
        )

    if allow_sole_fallback and len(role_cols) == 1:
        return role_cols[0], "medium", None

    return (
        None,
        "low",
        f"Please specify which {role} column to analyze. Available options: {', '.join(role_cols)}.",
    )


def _handle_numeric_metric(
    df: pd.DataFrame,
    question: str,
    intent: str,
    classified: dict[str, list[str]],
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
) -> dict[str, Any]:
    col, confidence, err = _select_single_column_for_role(
        matched_cols, ambiguous_groups, classified, "numerical",
        allow_sole_fallback=not bool(re.search(r"\b(profit|margin)\b", question.lower())),
    )
    derived_note = ""
    derived_source_cols: list[str] = []
    if (err or col is None) and not matched_cols:
        inferred_spec, infer_err = infer_derived_metric(
            df, question, classified["numerical"]
        )
        if infer_err:
            err = infer_err
        elif inferred_spec is not None:
            df, derived_meta = compute_derived_metric(df, inferred_spec)
            col = derived_meta["column_name"]
            derived_source_cols = list(derived_meta["source_columns"])
            derived_note = f"Computed derived metric '{col}' = {derived_meta['formula']}. "
            confidence = "high"
            err = None

    if err or col is None:
        status = "ambiguous" if (err and "specify" in err.lower() or (err and "multiple" in err.lower())) else "unsupported"
        return _build_response(
            question=question,
            detected_intent="ambiguous" if status == "ambiguous" else intent,
            selected_columns=[],
            answer=err or "Could not identify a numerical column.",
            result_data=None,
            explanation="Column selection validation prevented guessing an ambiguous numerical column.",
            confidence="low",
            validation_status=status,
            error=err,
        )

    valid_series = df[col].dropna()
    if valid_series.empty:
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=list(dict.fromkeys([col] + derived_source_cols)),
            answer=f"Column '{col}' contains only missing values, so a numerical calculation cannot be performed.",
            result_data=None,
            explanation=f"{derived_note}All values in '{col}' are missing.",
            confidence=confidence,
            validation_status="empty_column",
            error=f"Column '{col}' has no non-null values.",
        )

    if intent == "column_sum":
        total_val = valid_series.sum()
        result_df = pd.DataFrame(
            [{"Column": col, "Total": float(total_val), "Valid Count": int(len(valid_series))}]
        )
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=list(dict.fromkeys([col] + derived_source_cols)),
            answer=f"The total of '{col}' is {_format_number(total_val)} (across {len(valid_series):,} non-null values).",
            result_data=result_df,
            explanation=f"{derived_note}Calculated sum of non-null values in '{col}' using Pandas .sum().",
            confidence=confidence,
            validation_status="valid",
        )

    if intent == "column_average":
        mean_val = float(valid_series.mean())
        result_df = pd.DataFrame(
            [{"Column": col, "Average": mean_val, "Valid Count": int(len(valid_series))}]
        )
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=list(dict.fromkeys([col] + derived_source_cols)),
            answer=f"The average value of '{col}' is {_format_number(mean_val)} (across {len(valid_series):,} non-null values).",
            result_data=result_df,
            explanation=f"{derived_note}Calculated arithmetic mean of non-null values in '{col}' using Pandas .mean().",
            confidence=confidence,
            validation_status="valid",
        )

    min_val = valid_series.min()
    max_val = valid_series.max()
    if intent == "column_min":
        result_df = pd.DataFrame([{"Column": col, "Minimum": float(min_val)}])
        answer = f"The minimum value of '{col}' is {_format_number(min_val)}."
    elif intent == "column_max":
        result_df = pd.DataFrame([{"Column": col, "Maximum": float(max_val)}])
        answer = f"The maximum value of '{col}' is {_format_number(max_val)}."
    else:
        result_df = pd.DataFrame(
            [{"Column": col, "Minimum": float(min_val), "Maximum": float(max_val)}]
        )
        answer = (
            f"For '{col}', the minimum value is {_format_number(min_val)} "
            f"and the maximum value is {_format_number(max_val)}."
        )

    return _build_response(
        question=question,
        detected_intent=intent,
        selected_columns=[col],
        answer=answer,
        result_data=result_df,
        explanation=f"Calculated minimum/maximum of non-null values in '{col}' using Pandas.",
        confidence=confidence,
        validation_status="valid",
    )


def _handle_top_n(
    df: pd.DataFrame,
    question: str,
    classified: dict[str, list[str]],
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
) -> dict[str, Any]:
    n_rows = _extract_top_n(question, default_n=5)
    ascending = bool(re.search(r"\b(bottom|lowest|smallest)\b", question.lower()))

    col, confidence, err = _select_single_column_for_role(
        matched_cols, ambiguous_groups, classified, "numerical",
        allow_sole_fallback=not bool(re.search(r"\b(profit|margin)\b", question.lower())),
    )
    if err or col is None:
        return _build_response(
            question=question,
            detected_intent="ambiguous" if err and ("specify" in err.lower() or "multiple" in err.lower()) else "top_n",
            selected_columns=[],
            answer=err or "Could not identify a numerical column.",
            result_data=None,
            explanation="Column validation required an unambiguous numerical column for sorting.",
            confidence="low",
            validation_status="ambiguous" if err and ("specify" in err.lower() or "multiple" in err.lower()) else "unsupported",
            error=err,
        )

    valid_df = df.dropna(subset=[col])
    if valid_df.empty:
        return _build_response(
            question=question,
            detected_intent="top_n",
            selected_columns=[col],
            answer=f"Column '{col}' contains only missing values, so top values cannot be ranked.",
            result_data=None,
            explanation=f"All values in '{col}' are missing.",
            confidence=confidence,
            validation_status="empty_column",
            error=f"Column '{col}' has no non-null values.",
        )

    sorted_df = valid_df.sort_values(by=col, ascending=ascending).head(n_rows).reset_index(drop=True)
    direction = "bottom" if ascending else "top"
    values_preview = ", ".join(_format_number(v) for v in sorted_df[col].tolist())

    return _build_response(
        question=question,
        detected_intent="top_n",
        selected_columns=[col],
        answer=f"The {direction} {len(sorted_df)} value(s) of '{col}' are: {values_preview}.",
        result_data=sorted_df,
        explanation=f"Sorted non-null rows by '{col}' ({'ascending' if ascending else 'descending'}) and selected the top {len(sorted_df)}.",
        confidence=confidence,
        validation_status="valid",
    )


def _handle_most_frequent_category(
    df: pd.DataFrame,
    question: str,
    classified: dict[str, list[str]],
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
) -> dict[str, Any]:
    col, confidence, err = _select_single_column_for_role(
        matched_cols, ambiguous_groups, classified, "categorical"
    )
    if err or col is None:
        return _build_response(
            question=question,
            detected_intent="ambiguous" if err and ("specify" in err.lower() or "multiple" in err.lower()) else "most_frequent_category",
            selected_columns=[],
            answer=err or "Could not identify a categorical column.",
            result_data=None,
            explanation="Column validation required an unambiguous categorical column.",
            confidence="low",
            validation_status="ambiguous" if err and ("specify" in err.lower() or "multiple" in err.lower()) else "unsupported",
            error=err,
        )

    valid_series = df[col].dropna()
    if valid_series.empty:
        return _build_response(
            question=question,
            detected_intent="most_frequent_category",
            selected_columns=[col],
            answer=f"Column '{col}' contains only missing values.",
            result_data=None,
            explanation=f"All values in '{col}' are missing.",
            confidence=confidence,
            validation_status="empty_column",
            error=f"Column '{col}' has no non-null values.",
        )

    counts = valid_series.value_counts().reset_index()
    counts.columns = [col, "Count"]
    max_count = int(counts["Count"].iloc[0])
    top_categories = counts[counts["Count"] == max_count][col].astype(str).tolist()
    share_pct = round((max_count / len(valid_series)) * 100, 2)

    cat_text = ", ".join(top_categories)
    verb = "occur" if len(top_categories) > 1 else "occurs"
    return _build_response(
        question=question,
        detected_intent="most_frequent_category",
        selected_columns=[col],
        answer=(
            f"In '{col}', '{cat_text}' {verb} most frequently with {max_count:,} "
            f"occurrence(s) ({share_pct:.2f}% of non-null rows)."
        ),
        result_data=counts,
        explanation=f"Counted distinct non-null values in '{col}' using Pandas .value_counts().",
        confidence=confidence,
        validation_status="valid",
    )


def _handle_group_analysis(
    df: pd.DataFrame,
    question: str,
    intent: str,
    classified: dict[str, list[str]],
    matched_cols: list[str],
    ambiguous_groups: dict[str, list[str]],
) -> dict[str, Any]:
    cat_col, cat_conf, cat_err = _select_single_column_for_role(
        matched_cols, ambiguous_groups, classified, "categorical"
    )
    if cat_err or cat_col is None:
        return _build_response(
            question=question,
            detected_intent="ambiguous" if cat_err and ("specify" in cat_err.lower() or "multiple" in cat_err.lower()) else intent,
            selected_columns=[],
            answer=cat_err or "Could not identify a categorical column for grouping.",
            result_data=None,
            explanation="Group-by analysis requires an unambiguous categorical column.",
            confidence="low",
            validation_status="ambiguous" if cat_err and ("specify" in cat_err.lower() or "multiple" in cat_err.lower()) else "unsupported",
            error=cat_err,
        )

    num_col, num_conf, num_err = _select_single_column_for_role(
        matched_cols, ambiguous_groups, classified, "numerical",
        allow_sole_fallback=not bool(re.search(r"\b(profit|margin)\b", question.lower())),
    )
    derived_note = ""
    derived_source_cols: list[str] = []
    if num_err or num_col is None:
        inferred_spec, infer_err = infer_derived_metric(
            df, question, classified["numerical"]
        )
        if infer_err:
            num_err = infer_err
        elif inferred_spec is not None:
            df, derived_meta = compute_derived_metric(df, inferred_spec)
            num_col = derived_meta["column_name"]
            derived_source_cols = list(derived_meta["source_columns"])
            derived_note = f"Computed derived metric '{num_col}' = {derived_meta['formula']}. "
            num_conf = "high"
            num_err = None

    if num_err or num_col is None:
        return _build_response(
            question=question,
            detected_intent="ambiguous" if num_err and ("specify" in num_err.lower() or "multiple" in num_err.lower()) else intent,
            selected_columns=[cat_col],
            answer=num_err or "Could not identify a numerical column to aggregate.",
            result_data=None,
            explanation="Group-by analysis requires an unambiguous numerical metric column.",
            confidence="low",
            validation_status="ambiguous" if num_err and ("specify" in num_err.lower() or "multiple" in num_err.lower()) else "unsupported",
            error=num_err,
        )

    subset = df[[cat_col, num_col]].dropna()
    if subset.empty:
        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=list(dict.fromkeys([cat_col, num_col] + derived_source_cols)),
            answer=f"No rows have valid non-null values in both '{cat_col}' and '{num_col}'.",
            result_data=None,
            explanation=f"{derived_note}All paired values were missing.",
            confidence="medium",
            validation_status="empty_column",
            error="No valid non-null pairs available for grouping.",
        )

    use_mean = bool(re.search(r"\b(average|avg|mean)\b", question.lower()))
    agg_col = "Mean" if use_mean else "Total"
    grouped = (
        subset.groupby(cat_col, as_index=False)[num_col]
        .agg(Total="sum", Mean="mean", Count="count", Min="min", Max="max")
    )

    overall_conf = "high" if (cat_conf == "high" and num_conf == "high") else "medium"
    selected_cols = list(dict.fromkeys([cat_col, num_col] + derived_source_cols))
    is_money = _is_currency_metric(num_col)

    if intent == "group_extremum":
        ascending = bool(re.search(r"\b(lowest|least|smallest|worst)\b", question.lower()))
        sorted_df = grouped.sort_values(by=agg_col, ascending=ascending).reset_index(drop=True)
        best_val = sorted_df[agg_col].iloc[0]
        winners = sorted_df[sorted_df[agg_col] == best_val][cat_col].astype(str).tolist()
        label = "lowest" if ascending else "highest"
        metric_desc = "average" if use_mean else "total"
        winner_text = ", ".join(winners)
        verb = "have" if len(winners) > 1 else "has"

        return _build_response(
            question=question,
            detected_intent=intent,
            selected_columns=selected_cols,
            answer=(
                f"'{winner_text}' {verb} the {label} {metric_desc} {num_col} "
                f"at {_format_number(best_val, is_currency=is_money)}."
            ),
            result_data=sorted_df,
            explanation=f"{derived_note}Grouped '{num_col}' by '{cat_col}' using Pandas groupby() and sorted by {metric_desc}.",
            confidence=overall_conf,
            validation_status="valid",
        )

    # group_comparison
    sorted_df = grouped.sort_values(by=agg_col, ascending=False).reset_index(drop=True)
    top_row = sorted_df.iloc[0]
    bottom_row = sorted_df.iloc[-1]
    metric_desc = "average" if use_mean else "total"
    answer = (
        f"Compared {num_col} ({metric_desc}) across {len(sorted_df)} '{cat_col}' group(s). "
        f"Top: '{top_row[cat_col]}' ({_format_number(top_row[agg_col], is_currency=is_money)}); "
        f"Bottom: '{bottom_row[cat_col]}' ({_format_number(bottom_row[agg_col], is_currency=is_money)})."
    )
    return _build_response(
        question=question,
        detected_intent=intent,
        selected_columns=selected_cols,
        answer=answer,
        result_data=sorted_df,
        explanation=f"{derived_note}Aggregated '{num_col}' (sum, mean, count, min, max) grouped by '{cat_col}' via Pandas.",
        confidence=overall_conf,
        validation_status="valid",
    )


def answer_question(df: pd.DataFrame, question: str) -> dict[str, Any]:
    """Answer a natural-language question about a Pandas DataFrame safely.

    Args:
        df: Source DataFrame (never mutated).
        question: Natural-language question from the user.

    Returns:
        Structured dictionary containing question, detected_intent,
        selected_columns, answer, result_data, explanation, confidence,
        validation_status, and error.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected a pandas DataFrame, but received {type(df).__name__}."
        )

    if not isinstance(question, str) or not question.strip():
        return _build_response(
            question=str(question) if question is not None else "",
            detected_intent="unsupported",
            selected_columns=[],
            answer="Please enter a non-empty question about your dataset.",
            result_data=None,
            explanation="Received an empty question string.",
            confidence="low",
            validation_status="invalid_question",
            error="Question cannot be empty.",
        )

    clean_question = question.strip()
    working_df = df.copy()
    intent = _detect_intent(clean_question)

    if intent == "row_count":
        return _handle_row_count(working_df, clean_question)

    classified = classify_columns(working_df)

    if intent == "dataset_summary":
        return _handle_dataset_summary(working_df, clean_question, classified)

    if working_df.empty or working_df.shape[1] == 0:
        return _build_response(
            question=clean_question,
            detected_intent=intent,
            selected_columns=[],
            answer="This dataset has no rows or columns to analyze for that question.",
            result_data=None,
            explanation="Cannot compute column statistics or rankings on an empty dataset.",
            confidence="high",
            validation_status="empty",
            error="Dataset is empty.",
        )

    matched_cols, ambiguous_groups = _match_columns(
        clean_question, [str(c) for c in working_df.columns]
    )

    if intent == "conditional_filter":
        try:
            filter_res = filter_by_natural_language(working_df, clean_question)
        except ValueError as filter_err:
            err_msg = str(filter_err)
            is_ambig = "ambiguous" in err_msg.lower()
            return _build_response(
                question=clean_question,
                detected_intent="ambiguous" if is_ambig else "conditional_filter",
                selected_columns=[],
                answer=err_msg,
                result_data=None,
                explanation="Conditional filter validation prevented unsafe or ambiguous execution.",
                confidence="low",
                validation_status="ambiguous" if is_ambig else "invalid_condition",
                error=err_msg,
            )

        filtered_df = filter_res["filtered_df"]
        cond_cols = [c["column"] for c in filter_res["conditions_applied"]]

        # Check if the prefix before 'where' asks for an aggregate (e.g. total, average, count)
        prefix = re.split(r"\bwhere\b", clean_question, maxsplit=1, flags=re.IGNORECASE)[0]
        prefix_intent = _detect_intent(prefix)
        if prefix_intent in {"column_sum", "column_average", "column_min", "column_max"}:
            prefix_matched, prefix_ambig = _match_columns(
                prefix, [str(c) for c in working_df.columns]
            )
            agg_res = _handle_numeric_metric(
                filtered_df,
                clean_question,
                prefix_intent,
                classified,
                prefix_matched,
                prefix_ambig,
            )
            if not agg_res.get("error"):
                agg_res["detected_intent"] = "conditional_aggregation"
                agg_res["selected_columns"] = list(
                    dict.fromkeys(agg_res["selected_columns"] + cond_cols)
                )
                agg_res["explanation"] = (
                    f"{filter_res['explanation']} {agg_res['explanation']}"
                )
            return agg_res

        return _build_response(
            question=clean_question,
            detected_intent="conditional_filter",
            selected_columns=cond_cols,
            answer=filter_res["explanation"],
            result_data=filtered_df,
            explanation="Filtered rows safely using validated Pandas conditions (no eval/exec).",
            confidence="high",
            validation_status="valid",
        )

    if intent == "anomaly_detection":
        anomaly_res = detect_anomalies(working_df)
        summary_df = anomaly_res["summary_table"]
        return _build_response(
            question=clean_question,
            detected_intent="anomaly_detection",
            selected_columns=list(summary_df["Column"]) if not summary_df.empty else [],
            answer=anomaly_res["message"],
            result_data=summary_df if not summary_df.empty else None,
            explanation="Evaluated numerical columns using IQR (1.5x) and Z-score (|z| > 3.0) anomaly detection.",
            confidence="high",
            validation_status="valid",
        )

    if intent == "business_insights":
        insights_res = generate_business_insights(working_df)
        insights_list = insights_res["insights"]
        insights_df = pd.DataFrame(insights_list) if insights_list else None
        top_text = " ".join(item["detail"] for item in insights_list[:2])
        return _build_response(
            question=clean_question,
            detected_intent="business_insights",
            selected_columns=list(working_df.columns),
            answer=top_text or insights_res["summary"],
            result_data=insights_df,
            explanation=insights_res["summary"],
            confidence="high",
            validation_status="valid",
        )

    if intent in {"missing_values", "most_missing_column"}:
        return _handle_missing_values(
            working_df, clean_question, intent, matched_cols, ambiguous_groups
        )

    if intent == "correlation":
        return _handle_correlation(
            working_df, clean_question, classified, matched_cols, ambiguous_groups
        )

    if intent in {"column_sum", "column_average", "column_min", "column_max", "column_min_max"}:
        return _handle_numeric_metric(
            working_df, clean_question, intent, classified, matched_cols, ambiguous_groups
        )

    if intent == "top_n":
        return _handle_top_n(
            working_df, clean_question, classified, matched_cols, ambiguous_groups
        )

    if intent == "most_frequent_category":
        return _handle_most_frequent_category(
            working_df, clean_question, classified, matched_cols, ambiguous_groups
        )

    if intent in {"group_extremum", "group_comparison"}:
        return _handle_group_analysis(
            working_df, clean_question, intent, classified, matched_cols, ambiguous_groups
        )

    examples_text = "; ".join(_SUPPORTED_EXAMPLES[:4])
    return _build_response(
        question=clean_question,
        detected_intent="unsupported",
        selected_columns=matched_cols,
        answer=(
            "I could not confidently map that question to a supported analysis operation. "
            f"Try asking things like: {examples_text}."
        ),
        result_data=None,
        explanation=(
            "SmartSheet supports deterministic Pandas analyses (totals, averages, min/max, "
            "top N, group-by comparisons, category frequencies, missing values, correlations, "
            "row counts, and dataset summaries)."
        ),
        confidence="low",
        validation_status="unsupported",
        error="Unsupported or unrecognized question.",
    )

from html import escape
import io
from typing import Any

import pandas as pd
import streamlit as st

from src.advanced_analysis import (
    SUPPORTED_FILTER_OPERATORS,
    detect_anomalies,
    filter_by_natural_language,
    filter_dataset,
    generate_business_insights,
)
from src.cleaner import (
    convert_column_type,
    drop_missing_rows,
    fill_categorical_missing,
    fill_numeric_missing,
    remove_columns,
    remove_duplicates,
    rename_columns,
    standardize_text,
)
from src.file_loader import (
    DEFAULT_MAX_FILE_SIZE_MB,
    FileLoadError,
    inspect_excel_sheets,
    load_spreadsheet_bytes,
)
from src.llm_client import get_groq_model, is_groq_configured
from src.llm_query_handler import ask_smartsheet_with_llm
from src.profiler import profile_dataset
from src.report_generator import generate_excel_report
from src.ui_theme import (
    apply_plotly_theme,
    build_theme_css,
    render_kpi_card_html,
    render_page_header_html,
)
from src.visualizer import generate_chart, prepare_chart_data, recommend_charts


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Cache read-only dataset profiling to keep navigation and theme switching snappy."""
    return profile_dataset(df)


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_recommend_charts(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Cache automatic chart recommendations for the active DataFrame."""
    return recommend_charts(df)


# Configure page settings (must be the first Streamlit command)
st.set_page_config(
    page_title="SmartSheet – Excel Automation & Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    ("Overview", "⊞ Overview"),
    ("Upload Dataset", "⇪ Upload Dataset"),
    ("Data Cleaning", "✦ Data Cleaning"),
    ("Visualizations", "◔ Visualizations"),
    ("Ask SmartSheet", "◈ Ask SmartSheet"),
    ("Advanced Intelligence", "◎ Advanced Intelligence"),
    ("Reports", "⌸ Reports"),
    ("Settings", "⚙ Settings"),
]
NAV_KEYS = [item[0] for item in NAV_ITEMS]
NAV_LABELS = {key: label for key, label in NAV_ITEMS}


def _init_session_state() -> None:
    """Initialize required session state keys without overwriting existing values."""
    defaults: dict[str, Any] = {
        "theme": "light",
        "nav_page": "Overview",
        "uploaded_file_signature": None,
        "uploaded_file_name": None,
        "uploaded_file_size": None,
        "uploaded_file_warnings": [],
        "uploaded_excel_sheets": [],
        "selected_excel_sheet": None,
        "original_df": None,
        "cleaned_df": None,
        "cleaning_actions_summary": [],
        "generated_report_bytes": None,
        "generated_report_filename": None,
        "query_result": None,
        "ask_smartsheet_input": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _navigate_to(page_key: str) -> None:
    """Switch the active page while preserving uploaded dataset and app state."""
    st.session_state["nav_page"] = page_key


def _set_theme(theme_key: str) -> None:
    """Switch Light/Dark theme without affecting any dataset or analysis state."""
    st.session_state["theme"] = "dark" if theme_key == "dark" else "light"


def _clear_ask_smartsheet_state() -> None:
    """Clear the Ask SmartSheet input box and stored query response."""
    st.session_state["ask_smartsheet_input"] = ""
    st.session_state["query_result"] = None


def _set_example_question(question_text: str) -> None:
    """Populate the Ask SmartSheet input box with a selected example question."""
    st.session_state["ask_smartsheet_input"] = question_text


def _dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame into in-memory Excel (.xlsx) bytes."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned Data")
    return buffer.getvalue()


def _apply_cleaning_pipeline(
    source_df: pd.DataFrame,
    cleaning_config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Run selected cleaning operations on a copy of source_df and log actions."""
    result_df = source_df.copy()
    applied_steps: list[str] = []

    if cleaning_config["drop_missing"]:
        cols = cleaning_config["drop_missing_cols"] or None
        rows_before = len(result_df)
        result_df = drop_missing_rows(result_df, columns=cols)
        rows_dropped = rows_before - len(result_df)
        applied_steps.append(f"Dropped {rows_dropped} row(s) with missing values.")

    if cleaning_config["fill_numeric"]:
        cols = cleaning_config["fill_numeric_cols"]
        strategy = cleaning_config["fill_numeric_strategy"]
        custom_val = cleaning_config["fill_numeric_custom"]
        if cols:
            result_df = fill_numeric_missing(
                result_df,
                columns=cols,
                strategy=strategy,
                custom_value=custom_val,
            )
            applied_steps.append(
                f"Filled missing numeric values in {cols} using '{strategy}'."
            )

    if cleaning_config["fill_categorical"]:
        cols = cleaning_config["fill_categorical_cols"]
        strategy = cleaning_config["fill_categorical_strategy"]
        custom_val = cleaning_config["fill_categorical_custom"]
        if cols:
            result_df = fill_categorical_missing(
                result_df,
                columns=cols,
                strategy=strategy,
                custom_value=custom_val,
            )
            applied_steps.append(
                f"Filled missing categorical values in {cols} using '{strategy}'."
            )

    if cleaning_config["remove_dups"]:
        subset = cleaning_config["remove_dups_cols"] or None
        result_df, removed_count = remove_duplicates(result_df, subset=subset)
        applied_steps.append(f"Removed {removed_count} duplicate row(s).")

    if cleaning_config["standardize_text"]:
        cols = cleaning_config["standardize_text_cols"]
        strip_ws = cleaning_config["strip_whitespace"]
        case_choice = cleaning_config["text_case"]
        if cols:
            result_df = standardize_text(
                result_df,
                columns=cols,
                strip_whitespace=strip_ws,
                case=case_choice,
            )
            applied_steps.append(f"Standardised text in {cols}.")

    if cleaning_config["convert_type"] and cleaning_config["convert_col"]:
        target_col = cleaning_config["convert_col"]
        target_type = cleaning_config["convert_target_type"]
        result_df = convert_column_type(result_df, target_col, target_type)
        applied_steps.append(
            f"Converted column '{target_col}' to '{target_type}'."
        )

    if cleaning_config["rename_cols"] and cleaning_config["rename_map"]:
        result_df = rename_columns(result_df, cleaning_config["rename_map"])
        applied_steps.append(
            f"Renamed column(s): {cleaning_config['rename_map']}."
        )

    if cleaning_config["remove_cols"] and cleaning_config["remove_cols_list"]:
        cols_to_drop = cleaning_config["remove_cols_list"]
        result_df = remove_columns(result_df, cols_to_drop)
        applied_steps.append(f"Removed column(s): {cols_to_drop}.")

    return result_df, applied_steps


def _get_dataset_context() -> tuple[
    pd.DataFrame | None,
    pd.DataFrame | None,
    pd.DataFrame | None,
    str | None,
    str | None,
    bool,
]:
    """Return (original_df, cleaned_df, active_df, filename, status_label, is_cleaned)."""
    original_df: pd.DataFrame | None = st.session_state.get("original_df")
    cleaned_df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    filename: str | None = st.session_state.get("uploaded_file_name")
    is_cleaned = cleaned_df is not None
    active_df = cleaned_df if is_cleaned else original_df
    status_label = None
    if original_df is not None:
        status_label = "Cleaned" if is_cleaned else "Original"
    return original_df, cleaned_df, active_df, filename, status_label, is_cleaned


def _render_no_dataset_state(page_label: str) -> None:
    """Render a clean empty state prompting the user to upload a dataset."""
    st.markdown(
        f'<div class="ss-empty-state">'
        f'<p class="ss-empty-title">No dataset loaded yet</p>'
        f'<p class="ss-empty-text">Upload a CSV, XLSX, or XLS file to start using '
        f'{escape(page_label)}.</p>'
        f"</div>",
        unsafe_allow_html=True,
    )
    col_l, col_mid, col_r = st.columns([2, 1, 2])
    col_mid.button(
        "Go to Upload Dataset",
        type="primary",
        on_click=_navigate_to,
        args=("Upload Dataset",),
        width="stretch",
        key=f"cta_upload_from_{page_label.lower().replace(' ', '_')}",
    )


def _render_sidebar() -> str:
    """Render compact SaaS sidebar navigation and quick theme switch."""
    with st.sidebar:
        st.markdown(
            '<div class="ss-brand">'
            '<p class="ss-brand-title">'
            '<span class="ss-brand-mark">S</span>SmartSheet'
            "</p>"
            '<p class="ss-brand-sub">Excel Automation & Intelligence</p>'
            "</div>",
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            label="Navigation",
            options=NAV_KEYS,
            format_func=lambda k: NAV_LABELS[k],
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()

        # Quick theme toggle synchronized with Settings page
        current_theme = st.session_state["theme"]
        st.caption("Appearance")
        t_col1, t_col2 = st.columns(2)
        t_col1.button(
            "Light",
            type="primary" if current_theme == "light" else "secondary",
            on_click=_set_theme,
            args=("light",),
            width="stretch",
            key="sidebar_theme_light",
        )
        t_col2.button(
            "Dark",
            type="primary" if current_theme == "dark" else "secondary",
            on_click=_set_theme,
            args=("dark",),
            width="stretch",
            key="sidebar_theme_dark",
        )

        st.divider()

        # Subtle dataset status footer
        filename = st.session_state.get("uploaded_file_name")
        cleaned = st.session_state.get("cleaned_df") is not None
        if filename:
            state_text = "Cleaned active" if cleaned else "Original active"
            st.caption(f"Dataset: {filename}")
            st.caption(f"Status: {state_text}")
        else:
            st.caption("No dataset loaded")

    return selected_page


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------


def _render_overview_page() -> None:
    original_df, cleaned_df, active_df, filename, status_label, is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Welcome to SmartSheet",
            subtitle=(
                "A unified workspace to upload, profile, clean, visualize, "
                "query, and report on your spreadsheet data."
            ),
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    # Top action strip
    cta_col1, cta_col2, cta_spacer = st.columns([1.2, 1.2, 3])
    cta_col1.button(
        "Upload Dataset" if active_df is None else "Replace Dataset",
        type="primary",
        on_click=_navigate_to,
        args=("Upload Dataset",),
        width="stretch",
        key="overview_upload_cta",
    )
    if active_df is not None:
        cta_col2.button(
            "Ask SmartSheet",
            type="secondary",
            on_click=_navigate_to,
            args=("Ask SmartSheet",),
            width="stretch",
            key="overview_ask_cta",
        )

    st.write("")

    # Dataset summary KPI cards (real data only—no fabricated metrics)
    if active_df is not None:
        profile = _cached_profile_dataset(active_df)
        row_val = f"{profile['total_rows']:,}"
        col_val = f"{profile['total_columns']:,}"
        miss_val = f"{profile['total_missing_values']:,}"
        dup_val = f"{profile['duplicate_rows']:,}"
        hint = "Active cleaned dataset" if is_cleaned else "Active original dataset"
    else:
        row_val = "—"
        col_val = "—"
        miss_val = "—"
        dup_val = "—"
        hint = "Upload a file to populate"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi_card_html("Total Rows", row_val, hint), unsafe_allow_html=True)
    k2.markdown(render_kpi_card_html("Total Columns", col_val, hint), unsafe_allow_html=True)
    k3.markdown(render_kpi_card_html("Missing Values", miss_val, hint), unsafe_allow_html=True)
    k4.markdown(render_kpi_card_html("Duplicate Records", dup_val, hint), unsafe_allow_html=True)

    st.write("")

    if active_df is not None and filename is not None:
        size_bytes = st.session_state.get("uploaded_file_size") or 0
        size_kb = f"{size_bytes / 1024:,.1f} KB" if size_bytes > 0 else "Unknown size"
        version_desc = (
            "Cleaned dataset (explicit cleaning changes applied)"
            if is_cleaned
            else "Original uploaded dataset (unmodified)"
        )
        st.markdown(
            f'<div class="ss-card">'
            f'<p class="ss-card-title">Current Dataset</p>'
            f'<p class="ss-card-text"><strong>{escape(filename)}</strong> ({escape(size_kb)}) — '
            f"{escape(version_desc)}. Original rows: {len(original_df):,} · "
            f"Active rows: {len(active_df):,} · Columns: {active_df.shape[1]}.</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Quick access cards
    st.subheader("Quick Access")
    q1, q2, q3 = st.columns(3)
    with q1:
        st.markdown(
            '<div class="ss-card">'
            '<p class="ss-card-title">Data Cleaning</p>'
            '<p class="ss-card-text">Handle missing values, remove duplicates, '
            "standardize text, rename or drop columns, and convert types safely.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            "Open Data Cleaning",
            on_click=_navigate_to,
            args=("Data Cleaning",),
            width="stretch",
            key="qa_cleaning",
        )
    with q2:
        st.markdown(
            '<div class="ss-card">'
            '<p class="ss-card-title">Visualizations</p>'
            '<p class="ss-card-text">Explore automatically recommended interactive '
            "charts tailored to your dataset structure and active theme.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            "Open Visualizations",
            on_click=_navigate_to,
            args=("Visualizations",),
            width="stretch",
            key="qa_viz",
        )
    with q3:
        st.markdown(
            '<div class="ss-card">'
            '<p class="ss-card-title">Reports</p>'
            '<p class="ss-card-text">Export a formatted five-sheet Excel workbook '
            "with summary metrics, column profiling, statistics, data, and chart tables.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.button(
            "Open Reports",
            on_click=_navigate_to,
            args=("Reports",),
            width="stretch",
            key="qa_reports",
        )

    st.write("")

    # Simple 4-step workflow
    st.subheader("How SmartSheet Works")
    w1, w2, w3, w4 = st.columns(4)
    steps = [
        ("STEP 1", "Upload your dataset", "Import CSV, XLSX, or XLS files into memory with automatic schema detection."),
        ("STEP 2", "Explore and clean", "Review profiling stats and apply explicit, non-destructive cleaning steps."),
        ("STEP 3", "Generate insights", "Inspect auto-recommended charts, outliers, and data-backed business insights."),
        ("STEP 4", "Ask and export", "Query data in natural language and download formatted Excel reports."),
    ]
    for col, (badge, title, desc) in zip((w1, w2, w3, w4), steps):
        col.markdown(
            f'<div class="ss-card">'
            f'<span class="ss-step-badge">{badge}</span>'
            f'<p class="ss-card-title">{title}</p>'
            f'<p class="ss-card-text">{desc}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_upload_page() -> None:
    original_df, _cleaned_df, _active_df, filename, status_label, _is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Upload Dataset",
            subtitle="Import a spreadsheet to preview rows, inspect columns, and generate a profiling report.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ss-card">'
        '<p class="ss-card-title">Supported Formats</p>'
        '<p class="ss-card-text">Drag and drop a <strong>CSV</strong>, <strong>XLSX</strong>, '
        f"or <strong>XLS</strong> file below (up to {DEFAULT_MAX_FILE_SIZE_MB} MB). "
        "Your original dataset is always preserved unchanged in session memory.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        label="Upload a CSV, XLSX, or XLS file",
        type=["csv", "xlsx", "xls"],
        key="main_file_uploader",
    )

    if uploaded_file is not None:
        file_signature = f"{uploaded_file.name}_{uploaded_file.size}"
        raw_bytes = uploaded_file.getvalue()
        is_excel = uploaded_file.name.lower().endswith((".xlsx", ".xls"))
        try:
            sheet_names: list[str] = []
            selected_sheet: str | int = 0
            if is_excel:
                sheet_names = inspect_excel_sheets(raw_bytes, uploaded_file.name)
                if len(sheet_names) > 1:
                    chosen_sheet = st.selectbox(
                        "Select worksheet to load",
                        options=sheet_names,
                        key=f"sheet_select_{file_signature}",
                    )
                    selected_sheet = chosen_sheet
                else:
                    selected_sheet = sheet_names[0]

            load_signature = f"{file_signature}_{selected_sheet if is_excel else 'csv'}"
            if st.session_state.get("uploaded_file_signature") != load_signature:
                with st.spinner("Validating and reading spreadsheet..."):
                    load_res = load_spreadsheet_bytes(
                        raw_bytes,
                        filename=uploaded_file.name,
                        sheet_name=selected_sheet,
                        max_file_size_mb=DEFAULT_MAX_FILE_SIZE_MB,
                    )

                st.session_state["uploaded_file_signature"] = load_signature
                st.session_state["uploaded_file_name"] = uploaded_file.name
                st.session_state["uploaded_file_size"] = uploaded_file.size
                st.session_state["uploaded_file_warnings"] = load_res["warnings"]
                st.session_state["uploaded_excel_sheets"] = load_res["sheet_names"]
                st.session_state["selected_excel_sheet"] = load_res["selected_sheet"]
                st.session_state["original_df"] = load_res["df"]
                st.session_state["cleaned_df"] = None
                st.session_state["cleaning_actions_summary"] = []
                st.session_state["generated_report_bytes"] = None
                st.session_state["generated_report_filename"] = None
                st.session_state["query_result"] = None
                st.rerun()

            sheet_note = (
                f" (sheet: '{st.session_state['selected_excel_sheet']}')"
                if st.session_state.get("selected_excel_sheet")
                else ""
            )
            st.success(f"Loaded '{uploaded_file.name}'{sheet_note} successfully.")
            for warn_msg in st.session_state.get("uploaded_file_warnings", []):
                st.warning(warn_msg)
        except FileLoadError as load_error:
            st.error(str(load_error))
            return
        except Exception as error:
            st.error(f"An unexpected error occurred while reading '{uploaded_file.name}': {error}")
            return

    original_df = st.session_state.get("original_df")
    if original_df is None:
        st.info("Upload a CSV, XLSX, or XLS file above to inspect your data.")
        return

    # Profile the original uploaded dataset
    profile = _cached_profile_dataset(original_df)

    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(render_kpi_card_html("Total Rows", f"{profile['total_rows']:,}"), unsafe_allow_html=True)
    c2.markdown(render_kpi_card_html("Total Columns", f"{profile['total_columns']:,}"), unsafe_allow_html=True)
    c3.markdown(
        render_kpi_card_html("Missing Values", f"{profile['total_missing_values']:,}"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        render_kpi_card_html("Duplicate Rows", f"{profile['duplicate_rows']:,}"),
        unsafe_allow_html=True,
    )

    if profile["is_empty"]:
        st.warning("The uploaded dataset has no rows or no columns to preview.")

    st.write("")
    st.subheader("Dataset Preview (First 10 Rows)")
    st.dataframe(original_df.head(10), width="stretch")

    st.subheader("Column Names")
    st.write(profile["column_names"])

    st.subheader("Column Profiling Summary")
    if not profile["column_summary"].empty:
        st.dataframe(profile["column_summary"], width="stretch", hide_index=True)
    else:
        st.info("No columns available to profile.")

    st.subheader("Numerical Descriptive Statistics")
    if not profile["numeric_summary"].empty:
        st.dataframe(profile["numeric_summary"], width="stretch")
    else:
        st.info("No numerical columns with data were found in this dataset.")


def _render_cleaning_page() -> None:
    original_df, cleaned_df_state, active_df, filename, status_label, _is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Data Cleaning",
            subtitle="Apply explicit, non-destructive cleaning operations. Your original dataset is never overwritten.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    if original_df is None or active_df is None or filename is None:
        _render_no_dataset_state("Data Cleaning")
        return

    # Clear Original vs. Cleaned status strip
    if cleaned_df_state is not None:
        st.info(
            f"Showing active **Cleaned Dataset** ({len(cleaned_df_state):,} rows, "
            f"{cleaned_df_state.shape[1]} cols). Original dataset ({len(original_df):,} rows, "
            f"{original_df.shape[1]} cols) remains preserved."
        )
    else:
        st.caption(
            "Currently working from the Original Uploaded Dataset. "
            "Changes are only applied when you click **Apply Cleaning**."
        )

    available_columns = list(active_df.columns)
    numeric_columns = list(active_df.select_dtypes(include="number").columns)
    categorical_columns = list(active_df.select_dtypes(exclude="number").columns)
    text_columns = [
        col
        for col in available_columns
        if (
            pd.api.types.is_string_dtype(active_df[col])
            or pd.api.types.is_object_dtype(active_df[col])
        )
        and not pd.api.types.is_bool_dtype(active_df[col])
        and not pd.api.types.is_datetime64_any_dtype(active_df[col])
    ]

    with st.expander("A. Missing Value Handling", expanded=True):
        drop_missing = st.checkbox("Drop rows with missing values")
        drop_missing_cols = (
            st.multiselect(
                "Columns to check for missing values (leave empty for all columns)",
                options=available_columns,
                key="drop_missing_cols",
            )
            if drop_missing
            else []
        )

        fill_numeric = st.checkbox("Fill missing numerical values")
        fill_numeric_cols: list[str] = []
        fill_numeric_strategy = "mean"
        fill_numeric_custom: float | None = None
        if fill_numeric:
            if numeric_columns:
                fill_numeric_cols = st.multiselect(
                    "Select numerical columns to fill",
                    options=numeric_columns,
                    key="fill_numeric_cols",
                )
                fill_numeric_strategy = st.selectbox(
                    "Numerical fill strategy",
                    options=["mean", "median", "custom"],
                    key="fill_numeric_strategy",
                )
                if fill_numeric_strategy == "custom":
                    fill_numeric_custom = st.number_input(
                        "Custom numeric replacement value",
                        value=0.0,
                        key="fill_numeric_custom",
                    )
            else:
                st.info("No numerical columns available.")

        fill_categorical = st.checkbox("Fill missing categorical values")
        fill_categorical_cols: list[str] = []
        fill_categorical_strategy = "mode"
        fill_categorical_custom: str | None = None
        if fill_categorical:
            if categorical_columns:
                fill_categorical_cols = st.multiselect(
                    "Select categorical columns to fill",
                    options=categorical_columns,
                    key="fill_categorical_cols",
                )
                fill_categorical_strategy = st.selectbox(
                    "Categorical fill strategy",
                    options=["mode", "custom"],
                    key="fill_categorical_strategy",
                )
                if fill_categorical_strategy == "custom":
                    fill_categorical_custom = st.text_input(
                        "Custom categorical replacement value",
                        value="Unknown",
                        key="fill_categorical_custom",
                    )
            else:
                st.info("No categorical columns available.")

    with st.expander("B. Duplicate Removal", expanded=False):
        remove_dups = st.checkbox("Remove duplicate rows (keep first occurrence)")
        remove_dups_cols = (
            st.multiselect(
                "Columns to check for duplicates (leave empty for all columns)",
                options=available_columns,
                key="remove_dups_cols",
            )
            if remove_dups
            else []
        )

    with st.expander("C. Text Standardisation", expanded=False):
        standardize_text_opt = st.checkbox("Standardise text columns")
        standardize_text_cols: list[str] = []
        strip_whitespace = True
        text_case_choice: str | None = None
        if standardize_text_opt:
            if text_columns:
                standardize_text_cols = st.multiselect(
                    "Select text columns to standardise",
                    options=text_columns,
                    key="standardize_text_cols",
                )
                strip_whitespace = st.checkbox(
                    "Trim leading and trailing whitespace",
                    value=True,
                    key="strip_whitespace",
                )
                case_label = st.selectbox(
                    "Letter case conversion",
                    options=["Keep original", "lowercase", "UPPERCASE"],
                    key="text_case_label",
                )
                if case_label == "lowercase":
                    text_case_choice = "lower"
                elif case_label == "UPPERCASE":
                    text_case_choice = "upper"
            else:
                st.info("No text columns available.")

    with st.expander("D. Column Management", expanded=False):
        rename_cols_opt = st.checkbox("Rename columns")
        rename_map: dict[str, str] = {}
        if rename_cols_opt and available_columns:
            cols_to_rename = st.multiselect(
                "Select columns to rename",
                options=available_columns,
                key="cols_to_rename",
            )
            for col_to_rename in cols_to_rename:
                new_name = st.text_input(
                    f"New name for '{col_to_rename}'",
                    value=str(col_to_rename),
                    key=f"rename_input_{col_to_rename}",
                )
                if new_name.strip() != str(col_to_rename):
                    rename_map[col_to_rename] = new_name

        remove_cols_opt = st.checkbox("Remove selected columns")
        remove_cols_list = (
            st.multiselect(
                "Select columns to remove",
                options=available_columns,
                key="remove_cols_list",
            )
            if remove_cols_opt
            else []
        )

    with st.expander("E. Data Type Conversion", expanded=False):
        convert_type_opt = st.checkbox("Convert column data type")
        convert_col: str | None = None
        convert_target_type = "string"
        if convert_type_opt and available_columns:
            convert_col = st.selectbox(
                "Select column to convert",
                options=available_columns,
                key="convert_col",
            )
            convert_target_type = st.selectbox(
                "Target data type",
                options=["string", "integer", "float", "datetime"],
                key="convert_target_type",
            )

    cleaning_config = {
        "drop_missing": drop_missing,
        "drop_missing_cols": drop_missing_cols,
        "fill_numeric": fill_numeric,
        "fill_numeric_cols": fill_numeric_cols,
        "fill_numeric_strategy": fill_numeric_strategy,
        "fill_numeric_custom": fill_numeric_custom,
        "fill_categorical": fill_categorical,
        "fill_categorical_cols": fill_categorical_cols,
        "fill_categorical_strategy": fill_categorical_strategy,
        "fill_categorical_custom": fill_categorical_custom,
        "remove_dups": remove_dups,
        "remove_dups_cols": remove_dups_cols,
        "standardize_text": standardize_text_opt,
        "standardize_text_cols": standardize_text_cols,
        "strip_whitespace": strip_whitespace,
        "text_case": text_case_choice,
        "rename_cols": rename_cols_opt,
        "rename_map": rename_map,
        "remove_cols": remove_cols_opt,
        "remove_cols_list": remove_cols_list,
        "convert_type": convert_type_opt,
        "convert_col": convert_col,
        "convert_target_type": convert_target_type,
    }

    has_selected_operations = any(
        [
            drop_missing,
            fill_numeric and bool(fill_numeric_cols),
            fill_categorical and bool(fill_categorical_cols),
            remove_dups,
            standardize_text_opt and bool(standardize_text_cols),
            rename_cols_opt and bool(rename_map),
            remove_cols_opt and bool(remove_cols_list),
            convert_type_opt and bool(convert_col),
        ]
    )

    if has_selected_operations:
        st.subheader("Preview of Proposed Changes")
        show_preview = st.checkbox(
            "Show proposed cleaning preview (before applying)",
            value=True,
            key="show_proposed_preview",
        )
        if show_preview:
            try:
                proposed_df, proposed_steps = _apply_cleaning_pipeline(
                    active_df, cleaning_config
                )
                for step in proposed_steps:
                    st.write(f"- {step}")

                p_col1, p_col2, p_col3, p_col4 = st.columns(4)
                p_col1.metric("Before Rows", len(active_df))
                p_col2.metric(
                    "Proposed Rows",
                    len(proposed_df),
                    delta=len(proposed_df) - len(active_df),
                )
                p_col3.metric("Before Columns", active_df.shape[1])
                p_col4.metric(
                    "Proposed Columns",
                    proposed_df.shape[1],
                    delta=proposed_df.shape[1] - active_df.shape[1],
                )
                st.dataframe(proposed_df.head(10), width="stretch")
            except Exception as preview_error:
                st.warning(f"Proposed operation warning: {preview_error}")
    else:
        st.info("Select one or more cleaning operations above, then click Apply Cleaning.")

    btn_col1, btn_col2, btn_spacer = st.columns([1.2, 1.3, 3.5])
    apply_clicked = btn_col1.button(
        "Apply Cleaning",
        type="primary",
        disabled=not has_selected_operations,
        width="stretch",
        key="apply_cleaning_btn",
    )
    reset_clicked = (
        btn_col2.button(
            "Reset to Original",
            width="stretch",
            key="reset_cleaning_btn",
        )
        if cleaned_df_state is not None
        else False
    )

    if reset_clicked:
        st.session_state["cleaned_df"] = None
        st.session_state["cleaning_actions_summary"] = []
        st.session_state["generated_report_bytes"] = None
        st.session_state["generated_report_filename"] = None
        st.session_state["query_result"] = None
        st.info("Cleaned dataset reset. Showing original uploaded dataset.")
        st.rerun()

    if apply_clicked:
        try:
            new_cleaned_df, applied_steps = _apply_cleaning_pipeline(
                active_df, cleaning_config
            )
            st.session_state["cleaned_df"] = new_cleaned_df
            st.session_state["cleaning_actions_summary"] = applied_steps
            st.session_state["generated_report_bytes"] = None
            st.session_state["generated_report_filename"] = None
            st.session_state["query_result"] = None
            st.success("Cleaning operations applied successfully!")
        except Exception as clean_error:
            st.error(f"Could not apply cleaning operations: {clean_error}")

    cleaned_df_result: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if cleaned_df_result is not None:
        st.divider()
        st.subheader("Cleaned Dataset Summary (Original vs. Cleaned)")
        for step in st.session_state.get("cleaning_actions_summary", []):
            st.write(f"- {step}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Original Rows", len(original_df))
        m2.metric(
            "Cleaned Rows",
            len(cleaned_df_result),
            delta=len(cleaned_df_result) - len(original_df),
        )
        m3.metric("Original Columns", original_df.shape[1])
        m4.metric(
            "Cleaned Columns",
            cleaned_df_result.shape[1],
            delta=cleaned_df_result.shape[1] - original_df.shape[1],
        )

        st.subheader("Cleaned Dataset Preview (First 10 Rows)")
        st.dataframe(cleaned_df_result.head(10), width="stretch")

        st.subheader("Download Cleaned Dataset")
        base_name = filename.rsplit(".", 1)[0]
        dl_col1, dl_col2, dl_spacer = st.columns([1.4, 1.6, 3])
        csv_bytes = cleaned_df_result.to_csv(index=False).encode("utf-8")
        dl_col1.download_button(
            label="Download Cleaned CSV",
            data=csv_bytes,
            file_name=f"{base_name}_cleaned.csv",
            mime="text/csv",
            width="stretch",
        )
        excel_bytes = _dataframe_to_excel_bytes(cleaned_df_result)
        dl_col2.download_button(
            label="Download Cleaned Excel (.xlsx)",
            data=excel_bytes,
            file_name=f"{base_name}_cleaned.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )


def _render_visualizations_page() -> None:
    _original_df, _cleaned_df, active_df, filename, status_label, is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Visualizations",
            subtitle="Automatically recommended interactive charts adapted to your dataset and selected theme.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    if active_df is None:
        _render_no_dataset_state("Visualizations")
        return

    theme_key = st.session_state["theme"]
    st.caption(
        f"Visualizing: {'Cleaned dataset' if is_cleaned else 'Original uploaded dataset'}."
    )

    chart_recommendations = _cached_recommend_charts(active_df)
    if not chart_recommendations:
        st.info(
            "No suitable charts could be automatically generated for this dataset "
            "(for example, it may be empty or contain only single-value, "
            "identifier, or high-cardinality columns)."
        )
        return

    for start_idx in range(0, len(chart_recommendations), 2):
        chart_cols = st.columns(2)
        for offset, chart_config in enumerate(
            chart_recommendations[start_idx : start_idx + 2]
        ):
            with chart_cols[offset]:
                fig = generate_chart(active_df, chart_config)
                fig = apply_plotly_theme(fig, theme_key)
                st.plotly_chart(fig, width="stretch")
                st.caption(chart_config["description"])

                chart_data = prepare_chart_data(active_df, chart_config)
                chart_csv = chart_data.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download chart data (CSV)",
                    data=chart_csv,
                    file_name=f"chart_{start_idx + offset + 1}_data.csv",
                    mime="text/csv",
                    key=f"download_chart_data_{start_idx + offset}",
                )


def _render_ask_smartsheet_page() -> None:
    _original_df, _cleaned_df, active_df, filename, status_label, is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Ask SmartSheet",
            subtitle="Ask natural-language questions about your active dataset. Every answer is computed directly via Pandas.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    if active_df is None:
        _render_no_dataset_state("Ask SmartSheet")
        return

    groq_ready = is_groq_configured()
    active_model = get_groq_model()
    source_desc = "Cleaned dataset" if is_cleaned else "Original uploaded dataset"

    if groq_ready:
        st.caption(
            f"Querying: {source_desc} · Groq AI planner available (`{active_model}`). "
            "Only schema metadata is sent to Groq."
        )
        use_groq_ai = st.checkbox(
            "Use Groq AI query planner (falls back to deterministic engine on error)",
            value=True,
            key="use_groq_ai_planner",
        )
    else:
        st.caption(
            f"Querying: {source_desc} · Rule-based engine active "
            "(configure `GROQ_API_KEY` in `.env` or Streamlit secrets to enable Groq AI planning)."
        )
        use_groq_ai = False

    # Quick-select example questions
    st.caption("Quick examples")
    examples = [
        "Summarize the dataset",
        "Calculate total revenue for each product",
        "Which product generated the highest sales?",
        "Are there any missing values?",
        "Detect outliers or anomalies",
    ]
    ex_cols = st.columns(len(examples))
    for idx, (col, ex_text) in enumerate(zip(ex_cols, examples)):
        col.button(
            ex_text,
            on_click=_set_example_question,
            args=(ex_text,),
            width="stretch",
            key=f"example_q_{idx}",
        )

    st.write("")
    user_question = st.text_area(
        "Your question",
        placeholder="e.g., Calculate total revenue for each product, or Which product generated the highest sales?",
        height=92,
        key="ask_smartsheet_input",
    )

    ask_col1, ask_col2, ask_spacer = st.columns([1.2, 1.0, 4.0])
    ask_clicked = ask_col1.button(
        "Ask SmartSheet",
        type="primary",
        width="stretch",
        key="ask_smartsheet_btn",
    )
    ask_col2.button(
        "Clear",
        on_click=_clear_ask_smartsheet_state,
        width="stretch",
        key="clear_smartsheet_btn",
    )

    if ask_clicked:
        with st.spinner("Analyzing dataset..."):
            st.session_state["query_result"] = ask_smartsheet_with_llm(
                active_df,
                user_question,
                use_llm=use_groq_ai,
            )

    query_result: dict[str, Any] | None = st.session_state.get("query_result")
    if query_result is not None:
        st.divider()
        answer_text = escape(str(query_result["answer"]))
        if query_result.get("error"):
            st.markdown(
                f'<div class="ss-callout-warning">{answer_text}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="ss-callout-success">{answer_text}</div>',
                unsafe_allow_html=True,
            )

        meta_cols = ", ".join(query_result["selected_columns"]) or "None"
        query_mode = query_result.get("query_mode", "rule_based")
        st.caption(
            f"Mode: `{query_mode}` · "
            f"Intent: `{query_result['detected_intent']}` · "
            f"Columns: {meta_cols} · "
            f"Confidence: `{query_result['confidence']}`"
        )
        st.write(query_result["explanation"])

        if query_result.get("structured_plan"):
            with st.expander("View validated analysis plan", expanded=False):
                st.json(query_result["structured_plan"])

        result_table = query_result.get("result_data")
        if isinstance(result_table, pd.DataFrame) and not result_table.empty:
            st.subheader("Supporting Data")
            st.dataframe(result_table, width="stretch", hide_index=True)


def _render_advanced_intelligence_page() -> None:
    _original_df, _cleaned_df, active_df, filename, status_label, _is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Advanced Intelligence",
            subtitle="Run safe conditional filters, statistical anomaly detection, and automated business insights.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    if active_df is None:
        _render_no_dataset_state("Advanced Intelligence")
        return

    adv_tab1, adv_tab2, adv_tab3 = st.tabs(
        [
            "Conditional Data Analysis",
            "Anomaly Detection",
            "Automatic Business Insights",
        ]
    )

    with adv_tab1:
        st.subheader("Safe Conditional Filtering")
        filter_mode = st.radio(
            "Filter input mode",
            options=["Natural Language Condition", "Structured Rule Builder"],
            horizontal=True,
            key="adv_filter_mode",
        )

        if filter_mode == "Natural Language Condition":
            nl_filter_query = st.text_input(
                "Enter a filtering condition",
                placeholder="e.g., Show rows where Region is West and Quantity is greater than 10",
                key="adv_nl_filter_input",
            )
            if st.button("Run Filter", type="primary", key="adv_nl_filter_btn"):
                try:
                    nl_result = filter_by_natural_language(active_df, nl_filter_query)
                    st.success(nl_result["explanation"])
                    st.dataframe(nl_result["filtered_df"], width="stretch")
                    filtered_csv = (
                        nl_result["filtered_df"].to_csv(index=False).encode("utf-8")
                    )
                    st.download_button(
                        label="Download Filtered Data (CSV)",
                        data=filtered_csv,
                        file_name="filtered_results.csv",
                        mime="text/csv",
                        key="adv_nl_download_csv",
                    )
                except Exception as filter_error:
                    st.error(f"Filter error: {filter_error}")
        else:
            if active_df.shape[1] == 0:
                st.info("No columns available to filter.")
            else:
                cols_list = [str(c) for c in active_df.columns]
                op_options = sorted(SUPPORTED_FILTER_OPERATORS)

                c1_col, c1_op, c1_val = st.columns([2, 2, 2])
                cond1_col = c1_col.selectbox(
                    "Column (Condition 1)", options=cols_list, key="adv_c1_col"
                )
                cond1_op = c1_op.selectbox(
                    "Operator (Condition 1)", options=op_options, key="adv_c1_op"
                )
                cond1_val = c1_val.text_input("Value (Condition 1)", key="adv_c1_val")
                cond1_val_end = (
                    st.text_input("Upper bound (for 'between')", key="adv_c1_val_end")
                    if cond1_op == "between"
                    else None
                )

                use_second_cond = st.checkbox(
                    "Add a second AND condition", key="adv_use_c2"
                )
                cond2_data: dict[str, Any] | None = None
                if use_second_cond:
                    c2_col, c2_op, c2_val = st.columns([2, 2, 2])
                    cond2_col = c2_col.selectbox(
                        "Column (Condition 2)", options=cols_list, key="adv_c2_col"
                    )
                    cond2_op = c2_op.selectbox(
                        "Operator (Condition 2)", options=op_options, key="adv_c2_op"
                    )
                    cond2_val = c2_val.text_input(
                        "Value (Condition 2)", key="adv_c2_val"
                    )
                    cond2_val_end = (
                        st.text_input(
                            "Upper bound (Condition 2 'between')",
                            key="adv_c2_val_end",
                        )
                        if cond2_op == "between"
                        else None
                    )
                    cond2_data = {
                        "column": cond2_col,
                        "operator": cond2_op,
                        "value": cond2_val,
                        "value_end": cond2_val_end,
                    }

                if st.button("Apply Filter", type="primary", key="adv_struct_filter_btn"):
                    conditions = [
                        {
                            "column": cond1_col,
                            "operator": cond1_op,
                            "value": cond1_val,
                            "value_end": cond1_val_end,
                        }
                    ]
                    if cond2_data is not None:
                        conditions.append(cond2_data)
                    try:
                        struct_result = filter_dataset(active_df, conditions)
                        st.success(struct_result["explanation"])
                        st.dataframe(struct_result["filtered_df"], width="stretch")
                        filtered_csv = (
                            struct_result["filtered_df"]
                            .to_csv(index=False)
                            .encode("utf-8")
                        )
                        st.download_button(
                            label="Download Filtered Data (CSV)",
                            data=filtered_csv,
                            file_name="filtered_results.csv",
                            mime="text/csv",
                            key="adv_struct_download_csv",
                        )
                    except Exception as struct_error:
                        st.error(f"Filter error: {struct_error}")

    with adv_tab2:
        st.subheader("Outlier & Anomaly Detection")
        t_col1, t_col2 = st.columns(2)
        iqr_mult = t_col1.number_input(
            "IQR Multiplier",
            min_value=0.5,
            max_value=5.0,
            value=1.5,
            step=0.1,
            key="adv_iqr_mult",
        )
        z_thresh = t_col2.number_input(
            "Z-Score Threshold",
            min_value=1.0,
            max_value=6.0,
            value=3.0,
            step=0.5,
            key="adv_z_thresh",
        )

        anomaly_report = detect_anomalies(
            active_df,
            iqr_multiplier=float(iqr_mult),
            z_threshold=float(z_thresh),
        )
        k1, k2 = st.columns(2)
        k1.markdown(
            render_kpi_card_html(
                "Total IQR Outliers", f"{anomaly_report['total_iqr_outliers']:,}"
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            render_kpi_card_html(
                "Total Z-Score Outliers", f"{anomaly_report['total_zscore_outliers']:,}"
            ),
            unsafe_allow_html=True,
        )
        st.write("")
        st.caption(anomaly_report["message"])

        anomaly_table = anomaly_report["summary_table"]
        if not anomaly_table.empty:
            st.dataframe(anomaly_table, width="stretch", hide_index=True)

            outlier_col_choice = st.selectbox(
                "Inspect flagged IQR outlier rows for column",
                options=list(anomaly_table["Column"]),
                key="adv_outlier_inspect_col",
            )
            flagged_idx = anomaly_report["iqr_outlier_indices"].get(
                outlier_col_choice, []
            )
            if flagged_idx:
                st.write(
                    f"Showing {len(flagged_idx)} flagged IQR outlier row(s) for '{outlier_col_choice}':"
                )
                st.dataframe(active_df.loc[flagged_idx], width="stretch")
            else:
                st.info(f"No IQR outliers detected in '{outlier_col_choice}'.")
        else:
            st.info("No numerical columns available for anomaly detection.")

    with adv_tab3:
        st.subheader("Automatic Business Insights")
        insights_report = generate_business_insights(active_df)
        st.caption(insights_report["summary"])
        if insights_report["insights"]:
            for item in insights_report["insights"]:
                st.markdown(
                    f'<div class="ss-card">'
                    f'<span class="ss-badge">{escape(item["category"])}</span>'
                    f'<p class="ss-card-title">{escape(item["title"])}</p>'
                    f'<p class="ss-card-text">{escape(item["detail"])}</p>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No business insights could be generated for this dataset.")


def _render_reports_page() -> None:
    _original_df, _cleaned_df, active_df, filename, status_label, is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Reports",
            subtitle="Generate and download a professionally formatted five-sheet Excel analysis workbook.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    if active_df is None or filename is None:
        _render_no_dataset_state("Reports")
        return

    r1, r2 = st.columns([2, 1])
    with r1:
        st.markdown(
            '<div class="ss-card">'
            '<p class="ss-card-title">Included Workbook Sheets</p>'
            '<p class="ss-card-text">'
            "<strong>1. Executive Summary</strong> — Overview KPIs, filename, timestamp, and narrative.<br>"
            "<strong>2. Column Analysis</strong> — Data types, missing counts, percentages, and unique values.<br>"
            "<strong>3. Statistical Summary</strong> — Descriptive metrics for numerical columns.<br>"
            "<strong>4. Cleaned Dataset</strong> — Active cleaned or original dataset export.<br>"
            "<strong>5. Chart Data</strong> — Aggregated tables backing automatic visualizations."
            "</p></div>",
            unsafe_allow_html=True,
        )
    with r2:
        st.markdown(
            f'<div class="ss-card">'
            f'<p class="ss-card-title">Export Source</p>'
            f'<p class="ss-card-text">'
            f"<strong>File:</strong> {escape(filename)}<br>"
            f"<strong>Version:</strong> {'Cleaned' if is_cleaned else 'Original'}<br>"
            f"<strong>Rows:</strong> {len(active_df):,}<br>"
            f"<strong>Columns:</strong> {active_df.shape[1]}"
            f"</p></div>",
            unsafe_allow_html=True,
        )

    btn_col1, btn_col2, spacer = st.columns([1.4, 1.8, 3])
    if btn_col1.button(
        "Generate Report",
        type="primary",
        width="stretch",
        key="generate_excel_report_btn",
    ):
        try:
            with st.spinner("Generating Excel workbook..."):
                report_bytes = generate_excel_report(
                    active_df,
                    filename=filename,
                    is_cleaned=is_cleaned,
                )
            report_base_name = filename.rsplit(".", 1)[0]
            st.session_state["generated_report_bytes"] = report_bytes
            st.session_state["generated_report_filename"] = (
                f"{report_base_name}_smartsheet_report.xlsx"
            )
            st.success("Excel report generated successfully!")
        except Exception as report_error:
            st.error(f"Could not generate Excel report: {report_error}")

    saved_report_bytes: bytes | None = st.session_state.get("generated_report_bytes")
    saved_report_filename: str | None = st.session_state.get(
        "generated_report_filename"
    )
    if saved_report_bytes is not None and saved_report_filename is not None:
        btn_col2.download_button(
            label="Download Excel Report (.xlsx)",
            data=saved_report_bytes,
            file_name=saved_report_filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key="download_generated_excel_report",
        )


def _render_settings_page() -> None:
    _original_df, _cleaned_df, _active_df, filename, status_label, _is_cleaned = (
        _get_dataset_context()
    )
    st.markdown(
        render_page_header_html(
            title="Settings",
            subtitle="Configure workspace appearance and review application information.",
            dataset_name=filename,
            dataset_status=status_label,
        ),
        unsafe_allow_html=True,
    )

    current_theme = st.session_state["theme"]
    st.markdown(
        f'<div class="ss-card">'
        f'<p class="ss-card-title">Theme & Appearance</p>'
        f'<p class="ss-card-text">Active theme: <strong>{current_theme.title()}</strong>. '
        "Switching themes updates the entire workspace and charts while preserving your "
        "uploaded dataset and analysis state.</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    col1, col2, spacer = st.columns([1.2, 1.2, 3.6])
    col1.button(
        "Light Theme",
        type="primary" if current_theme == "light" else "secondary",
        on_click=_set_theme,
        args=("light",),
        width="stretch",
        key="settings_theme_light",
    )
    col2.button(
        "Dark Theme",
        type="primary" if current_theme == "dark" else "secondary",
        on_click=_set_theme,
        args=("dark",),
        width="stretch",
        key="settings_theme_dark",
    )

    st.write("")
    groq_status = "Configured" if is_groq_configured() else "Not configured (rule-based mode)"
    active_model = get_groq_model()
    st.markdown(
        f'<div class="ss-card">'
        f'<p class="ss-card-title">Application Information</p>'
        f'<p class="ss-card-text">'
        f"<strong>Product:</strong> SmartSheet – Excel Automation & Intelligence Platform<br>"
        f"<strong>Groq AI Status:</strong> {escape(groq_status)}<br>"
        f"<strong>Configured Model:</strong> <code>{escape(active_model)}</code><br>"
        f"<strong>Privacy:</strong> Credentials remain server-side only and are never displayed or stored in session state."
        f"</p></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------

_init_session_state()
st.markdown(build_theme_css(st.session_state["theme"]), unsafe_allow_html=True)

active_page = _render_sidebar()

PAGE_DISPATCH = {
    "Overview": _render_overview_page,
    "Upload Dataset": _render_upload_page,
    "Data Cleaning": _render_cleaning_page,
    "Visualizations": _render_visualizations_page,
    "Ask SmartSheet": _render_ask_smartsheet_page,
    "Advanced Intelligence": _render_advanced_intelligence_page,
    "Reports": _render_reports_page,
    "Settings": _render_settings_page,
}

PAGE_DISPATCH.get(active_page, _render_overview_page)()

"""Centralized design system and Light/Dark theming for SmartSheet.

Inspired by Notion, Linear, and Stripe: clean typography, subtle borders,
generous whitespace, and restrained accent colors—without neon, glows,
glassmorphism, or flashy effects.
"""

from html import escape
from typing import Any

import plotly.graph_objects as go


THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "name": "Light",
        "bg": "#F8F8F6",
        "surface": "#FFFFFF",
        "surface_alt": "#F2F2EE",
        "sidebar_bg": "#F3F3F0",
        "text_primary": "#25272D",
        "text_secondary": "#707782",
        "accent": "#6865A8",
        "accent_hover": "#575494",
        "accent_soft": "rgba(104, 101, 168, 0.10)",
        "border": "#E7E7E3",
        "success_bg": "#EEF7F2",
        "success_text": "#1E6040",
        "success_border": "#CBE6D6",
        "warning_bg": "#FDF5E8",
        "warning_text": "#855210",
        "warning_border": "#F2DEC0",
        "error_bg": "#FBEFEF",
        "error_text": "#8F2A2A",
        "error_border": "#EBCFCF",
        "info_bg": "#F1F1FA",
        "info_text": "#3E3C73",
        "info_border": "#D9D8EE",
        "grid": "#ECECE8",
        "chart_palette": [
            "#6865A8",
            "#4A7C7E",
            "#8A6D9B",
            "#B08354",
            "#5B7A9E",
            "#7D8B74",
        ],
        "plotly_template": "plotly_white",
        "color_scheme": "light",
    },
    "dark": {
        "name": "Dark",
        "bg": "#17191F",
        "surface": "#22252D",
        "surface_alt": "#2A2E38",
        "sidebar_bg": "#1D2027",
        "text_primary": "#F1F1F2",
        "text_secondary": "#B0B4BE",
        "accent": "#A5A0CF",
        "accent_hover": "#B7B3DA",
        "accent_soft": "rgba(165, 160, 207, 0.16)",
        "border": "#353944",
        "success_bg": "#1A2B24",
        "success_text": "#8FD1AD",
        "success_border": "#2B4A3C",
        "warning_bg": "#2E2619",
        "warning_text": "#E7BD7A",
        "warning_border": "#4D3E25",
        "error_bg": "#301F21",
        "error_text": "#E8A0A0",
        "error_border": "#523236",
        "info_bg": "#252436",
        "info_text": "#C6C2EA",
        "info_border": "#3C3A57",
        "grid": "#2E323D",
        "chart_palette": [
            "#A5A0CF",
            "#7BB0B2",
            "#B69AC7",
            "#D0A678",
            "#8AA8C9",
            "#A1B398",
        ],
        "plotly_template": "plotly_dark",
        "color_scheme": "dark",
    },
}


def get_theme(theme_key: str) -> dict[str, Any]:
    """Return the theme token dict for 'light' or 'dark' (default 'light')."""
    normalized = str(theme_key).strip().lower()
    return THEMES.get(normalized, THEMES["light"])


def build_theme_css(theme_key: str) -> str:
    """Build complete CSS overriding Streamlit surfaces, text, inputs, and controls."""
    t = get_theme(theme_key)
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    color-scheme: {t['color_scheme']};
    --ss-bg: {t['bg']};
    --ss-surface: {t['surface']};
    --ss-surface-alt: {t['surface_alt']};
    --ss-sidebar: {t['sidebar_bg']};
    --ss-text: {t['text_primary']};
    --ss-muted: {t['text_secondary']};
    --ss-accent: {t['accent']};
    --ss-accent-hover: {t['accent_hover']};
    --ss-accent-soft: {t['accent_soft']};
    --ss-border: {t['border']};
}}

/* Global app shell & typography */
html, body, .stApp, [data-testid="stAppViewContainer"] {{
    background-color: {t['bg']} !important;
    color: {t['text_primary']} !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}}

[data-testid="stHeader"] {{
    background-color: {t['bg']} !important;
    border-bottom: 1px solid {t['border']};
}}

.block-container {{
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1280px;
}}

/* Ensure headings, paragraphs, labels, and captions stay readable in both themes */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"] {{
    color: {t['text_primary']};
}}

.stApp [data-testid="stCaptionContainer"], .stApp small {{
    color: {t['text_secondary']} !important;
}}

/* Sidebar styling */
[data-testid="stSidebar"] {{
    background-color: {t['sidebar_bg']} !important;
    border-right: 1px solid {t['border']} !important;
}}

[data-testid="stSidebar"] * {{
    color: {t['text_primary']};
}}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
    color: {t['text_secondary']} !important;
}}

/* Sidebar radio navigation styled as crisp SaaS nav items */
[data-testid="stSidebar"] [role="radiogroup"] {{
    gap: 2px;
}}

[data-testid="stSidebar"] [role="radiogroup"] label {{
    display: flex;
    align-items: center;
    padding: 0.45rem 0.7rem !important;
    border-radius: 7px !important;
    border: 1px solid transparent !important;
    cursor: pointer;
    transition: background-color 140ms ease, border-color 140ms ease;
    margin: 0 !important;
}}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {{
    background-color: {t['accent_soft']} !important;
}}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    font-weight: 600 !important;
}}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
    color: {t['accent']} !important;
    font-weight: 600 !important;
}}

/* Hide raw radio circle inside sidebar nav for cleaner SaaS look */
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
    display: none !important;
}}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
    border-radius: 7px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    padding: 0.48rem 1rem !important;
    min-height: 2.35rem !important;
    transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
    box-shadow: none !important;
}}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stDownloadButton > button[kind="primary"] {{
    background-color: {t['accent']} !important;
    border: 1px solid {t['accent']} !important;
    color: #FFFFFF !important;
}}

.stButton > button[kind="primary"] *,
.stButton > button[data-testid="stBaseButton-primary"] * {{
    color: #FFFFFF !important;
}}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {{
    background-color: {t['accent_hover']} !important;
    border-color: {t['accent_hover']} !important;
}}

.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"],
.stDownloadButton > button {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    color: {t['text_primary']} !important;
}}

.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover,
.stDownloadButton > button:hover {{
    background-color: {t['surface_alt']} !important;
    border-color: {t['accent']} !important;
}}

.stButton > button:disabled {{
    opacity: 0.5 !important;
}}

/* Text inputs, number inputs, textareas, selectboxes, multiselects */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {{
    background-color: {t['surface']} !important;
    color: {t['text_primary']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 7px !important;
}}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {{
    color: {t['text_secondary']} !important;
    opacity: 0.85 !important;
}}

[data-baseweb="select"] > div,
[data-baseweb="popover"] ul,
[data-baseweb="menu"] {{
    background-color: {t['surface']} !important;
    color: {t['text_primary']} !important;
    border-color: {t['border']} !important;
    border-radius: 7px !important;
}}

[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-baseweb="menu"] li,
[role="option"] {{
    color: {t['text_primary']} !important;
    background-color: {t['surface']} !important;
}}

[role="option"]:hover,
[aria-selected="true"][role="option"] {{
    background-color: {t['accent_soft']} !important;
}}

[data-baseweb="tag"] {{
    background-color: {t['accent_soft']} !important;
    color: {t['text_primary']} !important;
    border: 1px solid {t['border']} !important;
}}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {{
    background-color: {t['surface']} !important;
    border: 1.5px dashed {t['border']} !important;
    border-radius: 10px !important;
    padding: 1.5rem !important;
}}

[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: {t['accent']} !important;
    background-color: {t['accent_soft']} !important;
}}

[data-testid="stFileUploaderDropzone"] * {{
    color: {t['text_primary']} !important;
}}

[data-testid="stFileUploaderDropzone"] small {{
    color: {t['text_secondary']} !important;
}}

/* Tabs */
[data-testid="stTabs"] [role="tablist"] {{
    border-bottom: 1px solid {t['border']};
    gap: 0.5rem;
}}

[data-testid="stTabs"] button[role="tab"] {{
    color: {t['text_secondary']} !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    padding: 0.55rem 0.9rem !important;
    font-weight: 500 !important;
}}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: {t['accent']} !important;
    border-bottom: 2px solid {t['accent']} !important;
    font-weight: 600 !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 9px !important;
    overflow: hidden;
}}

[data-testid="stExpander"] summary {{
    background-color: {t['surface']} !important;
    color: {t['text_primary']} !important;
    font-weight: 500 !important;
}}

[data-testid="stExpander"] summary:hover {{
    background-color: {t['surface_alt']} !important;
}}

/* Metrics */
[data-testid="stMetric"] {{
    background-color: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
    padding: 1rem 1.15rem !important;
}}

[data-testid="stMetricLabel"] p {{
    color: {t['text_secondary']} !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}}

[data-testid="stMetricValue"] {{
    color: {t['text_primary']} !important;
    font-weight: 600 !important;
    font-size: 1.55rem !important;
}}

/* Alerts */
[data-testid="stAlert"] {{
    border-radius: 8px !important;
    border-width: 1px !important;
    box-shadow: none !important;
}}

/* Horizontal divider */
hr {{
    border-color: {t['border']} !important;
    margin: 1.25rem 0 !important;
}}

/* DataFrame container */
[data-testid="stDataFrame"] {{
    border: 1px solid {t['border']} !important;
    border-radius: 9px !important;
    overflow: hidden;
}}

/* Code / inline JSON */
pre, code {{
    background-color: {t['surface_alt']} !important;
    color: {t['text_primary']} !important;
    border-radius: 5px;
}}

/* Custom SmartSheet SaaS components */
.ss-brand {{
    padding: 0.25rem 0 0.75rem 0;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid {t['border']};
}}

.ss-brand-title {{
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {t['text_primary']};
    margin: 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}}

.ss-brand-mark {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background-color: {t['accent']};
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 700;
}}

.ss-brand-sub {{
    font-size: 0.76rem;
    color: {t['text_secondary']};
    margin: 0.2rem 0 0 0;
}}

.ss-page-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    padding-bottom: 1.15rem;
    margin-bottom: 1.35rem;
    border-bottom: 1px solid {t['border']};
    flex-wrap: wrap;
}}

.ss-page-title {{
    font-size: 1.65rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {t['text_primary']};
    margin: 0;
    line-height: 1.25;
}}

.ss-page-subtitle {{
    font-size: 0.94rem;
    color: {t['text_secondary']};
    margin: 0.3rem 0 0 0;
    line-height: 1.45;
}}

.ss-status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.32rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    color: {t['text_secondary']};
    white-space: nowrap;
}}

.ss-status-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: {t['accent']};
    display: inline-block;
}}

.ss-status-dot-muted {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: {t['text_secondary']};
    opacity: 0.55;
    display: inline-block;
}}

.ss-card {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 10px;
    padding: 1.2rem 1.3rem;
    margin-bottom: 0.9rem;
}}

.ss-card-title {{
    font-size: 0.98rem;
    font-weight: 600;
    color: {t['text_primary']};
    margin: 0 0 0.35rem 0;
}}

.ss-card-text {{
    font-size: 0.88rem;
    color: {t['text_secondary']};
    margin: 0;
    line-height: 1.5;
}}

.ss-kpi-card {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: 10px;
    padding: 1.05rem 1.2rem;
}}

.ss-kpi-label {{
    font-size: 0.8rem;
    font-weight: 500;
    color: {t['text_secondary']};
    margin: 0 0 0.35rem 0;
}}

.ss-kpi-value {{
    font-size: 1.65rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: {t['text_primary']};
    margin: 0;
    line-height: 1.2;
}}

.ss-kpi-hint {{
    font-size: 0.76rem;
    color: {t['text_secondary']};
    margin: 0.3rem 0 0 0;
}}

.ss-step-badge {{
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    color: {t['accent']};
    background-color: {t['accent_soft']};
    border-radius: 5px;
    padding: 0.16rem 0.45rem;
    margin-bottom: 0.55rem;
}}

.ss-badge {{
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    color: {t['accent']};
    background-color: {t['accent_soft']};
    border-radius: 5px;
    padding: 0.15rem 0.5rem;
    margin-bottom: 0.4rem;
}}

.ss-empty-state {{
    background-color: {t['surface']};
    border: 1px dashed {t['border']};
    border-radius: 10px;
    padding: 2.2rem 1.5rem;
    text-align: center;
    margin: 1rem 0;
}}

.ss-empty-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: {t['text_primary']};
    margin: 0 0 0.35rem 0;
}}

.ss-empty-text {{
    font-size: 0.9rem;
    color: {t['text_secondary']};
    margin: 0;
}}

/* Alert contrast polish */
.ss-callout-success {{
    background-color: {t['success_bg']};
    border: 1px solid {t['success_border']};
    color: {t['success_text']};
    border-radius: 9px;
    padding: 0.95rem 1.1rem;
    font-size: 0.95rem;
    font-weight: 500;
    line-height: 1.45;
    margin: 0.6rem 0 0.9rem 0;
}}

.ss-callout-warning {{
    background-color: {t['warning_bg']};
    border: 1px solid {t['warning_border']};
    color: {t['warning_text']};
    border-radius: 9px;
    padding: 0.95rem 1.1rem;
    font-size: 0.95rem;
    font-weight: 500;
    line-height: 1.45;
    margin: 0.6rem 0 0.9rem 0;
}}
</style>
"""


def apply_plotly_theme(fig: go.Figure, theme_key: str) -> go.Figure:
    """Apply restrained, theme-aware Light/Dark styling to a Plotly figure."""
    t = get_theme(theme_key)
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        colorway=t["chart_palette"],
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            size=12,
            color=t["text_primary"],
        ),
        title=dict(
            font=dict(size=14, color=t["text_primary"]),
            x=0.02,
            xanchor="left",
        ),
        margin=dict(l=48, r=24, t=52, b=48),
        hoverlabel=dict(
            bgcolor=t["surface_alt"],
            bordercolor=t["border"],
            font=dict(color=t["text_primary"], size=12),
        ),
        legend=dict(
            font=dict(color=t["text_secondary"], size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        gridcolor=t["grid"],
        linecolor=t["border"],
        tickfont=dict(color=t["text_secondary"]),
        title_font=dict(color=t["text_secondary"]),
        zerolinecolor=t["border"],
    )
    fig.update_yaxes(
        gridcolor=t["grid"],
        linecolor=t["border"],
        tickfont=dict(color=t["text_secondary"]),
        title_font=dict(color=t["text_secondary"]),
        zerolinecolor=t["border"],
    )
    return fig


def render_page_header_html(
    title: str,
    subtitle: str,
    dataset_name: str | None = None,
    dataset_status: str | None = None,
) -> str:
    """Return HTML for a clean SaaS page header with optional dataset status pill."""
    if dataset_name:
        label = f"{dataset_name} · {dataset_status}" if dataset_status else dataset_name
        pill = (
            f'<div class="ss-status-pill">'
            f'<span class="ss-status-dot"></span>{escape(label)}'
            f"</div>"
        )
    else:
        pill = (
            '<div class="ss-status-pill">'
            '<span class="ss-status-dot-muted"></span>No dataset loaded'
            "</div>"
        )

    return (
        f'<div class="ss-page-header">'
        f'<div>'
        f'<h1 class="ss-page-title">{escape(title)}</h1>'
        f'<p class="ss-page-subtitle">{escape(subtitle)}</p>'
        f"</div>"
        f"{pill}"
        f"</div>"
    )


def render_kpi_card_html(label: str, value: str, hint: str = "") -> str:
    """Return HTML for a single restrained KPI summary card."""
    hint_html = f'<p class="ss-kpi-hint">{escape(hint)}</p>' if hint else ""
    return (
        f'<div class="ss-kpi-card">'
        f'<p class="ss-kpi-label">{escape(label)}</p>'
        f'<p class="ss-kpi-value">{escape(value)}</p>'
        f"{hint_html}"
        f"</div>"
    )


# SmartSheet – Excel Automation & Intelligence Platform

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen)](https://smartsheet-i7hkf4byllfgdbpy4wx4qx.streamlit.app/)

An intelligent platform for automated data analysis,
cleaning, visualization, and natural-language querying.

**Turn raw CSV and Excel spreadsheets into clean data, interactive visualizations, natural-language answers, and executive-ready reports in minutes.**

SmartSheet is a Python-based spreadsheet automation and data intelligence platform built with **Streamlit**, **Pandas**, **NumPy**, **OpenPyXL**, **Plotly**, and optional **Groq LLM** query planning. It pairs a minimal, Notion/Linear/Stripe-inspired interface (with full **Light** and **Dark** themes) with deterministic, auditable data processing.

---

## Problem Statement

Business analysts, operations teams, and non-technical spreadsheet users spend hours repeating manual tasks in Excel: checking for missing values and duplicates, standardizing messy text, building summary charts, answering ad-hoc questions, and formatting multi-tab reports. Existing AI tools often send raw data externally or execute unvalidated code that can hallucinate numbers.

**SmartSheet** solves this by combining:
- **Deterministic Pandas execution** for every calculation, filter, and summary.
- **Explicit, non-destructive data cleaning** that always preserves the original uploaded dataset.
- **Schema-only AI query planning** (via Groq) where only column metadata—never raw rows—is shared with the LLM, and every generated plan is validated before execution with automatic rule-based fallback.

---

## Key Features

SmartSheet is organized into an **8-page workspace**:

1. **Overview** — Landing dashboard with real-time dataset KPI cards (Total Rows, Total Columns, Missing Values, Duplicate Records), active dataset status, quick-access actions, and a 4-step workflow guide.
2. **Upload Dataset** — Drag-and-drop ingestion for **CSV, XLSX, and XLS** files (up to 50 MB) with encoding fallback (`utf-8`, `utf-8-sig`, `cp1252`, `latin-1`), multi-sheet Excel selection, blank/duplicate header normalization, mixed-type warnings, 10-row preview, and automated column profiling.
3. **Data Cleaning** — Modular, explicit cleaning pipeline (applied only when you click **Apply Cleaning**):
   - Missing-value handling (drop rows, fill numeric with mean/median/custom, fill categorical with mode/custom)
   - Duplicate detection and removal
   - Text standardization (trim whitespace, lowercase/uppercase)
   - Column management (safe rename with duplicate protection, column removal)
   - Safe type conversion (`string`, `integer`, `float`, `datetime`)
   - Before-and-after metrics plus CSV and `.xlsx` export
4. **Visualizations** — Automatic recommendation and rendering of up to 6 non-redundant interactive **Plotly Express** charts (line, bar, aggregated bar, scatter, histogram, pie) adapted to Light and Dark themes, with per-chart CSV data export.
5. **Ask SmartSheet** — Natural-language analytics assistant supporting totals, averages, min/max, top-N rankings, group-by comparisons, conditional `WHERE` queries, correlations, missing-value checks, anomaly summaries, and **safe derived metrics** (`Sales = Quantity × Price`, `Revenue = Quantity × Unit Price`, `Profit = Revenue − Cost`). Uses Groq AI planning when configured and falls back seamlessly to the deterministic rule-based engine.
6. **Advanced Intelligence** — Three dedicated analytical tabs:
   - **Conditional Data Analysis:** Natural-language and structured `AND` filtering across numeric, categorical, and datetime columns.
   - **Anomaly Detection:** IQR and Z-score outlier detection with per-column counts, percentages, bounds, and flagged-row inspection.
   - **Automatic Business Insights:** Data-backed cards covering data quality, duplicates, top category drivers, correlations, outliers, and time trends.
7. **Reports** — In-memory generation of a formatted 5-sheet `.xlsx` workbook via OpenPyXL:
   - `Executive Summary`
   - `Column Analysis`
   - `Statistical Summary`
   - `Cleaned Dataset`
   - `Chart Data`
8. **Settings** — Instant **Light / Dark** theme switching (preserving uploaded data and state) and Groq configuration status.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **UI & App Framework** | Streamlit, Custom CSS (`Inter` typography, Light/Dark design tokens) |
| **Data Processing** | Python 3.13, Pandas, NumPy |
| **Visualizations** | Plotly Express |
| **Spreadsheet I/O & Reports** | OpenPyXL, xlrd |
| **AI Query Planning (Optional)** | Groq Python SDK (`openai/gpt-oss-20b` default), `python-dotenv` |
| **Testing** | Python `unittest`, `streamlit.testing.v1.AppTest` |

---

## Architecture Overview

```text
SmartSheet/
├── app.py                      # 8-page Streamlit UI, session state & caching
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template (placeholders only)
├── .gitignore                  # Excludes .env, .venv, caches, and secrets
├── src/
│   ├── ui_theme.py             # Centralized Light/Dark CSS & Plotly theming
│   ├── file_loader.py          # Safe CSV/XLSX/XLS validation, encoding & sheet handling
│   ├── profiler.py             # Dataset dimensions, missingness, types & stats
│   ├── cleaner.py              # Non-destructive cleaning operations
│   ├── visualizer.py           # Column role classification & Plotly chart engine
│   ├── report_generator.py     # Formatted 5-sheet OpenPyXL workbook builder
│   ├── advanced_analysis.py    # Conditional filtering, IQR/Z-score & insights
│   ├── derived_metrics.py      # Safe binary arithmetic & metric inference
│   ├── query_engine.py         # Deterministic natural-language query engine
│   ├── llm_client.py           # Groq SDK wrapper with bounded retries & key redaction
│   └── llm_query_handler.py    # Schema-only AI planner, validator & rule-based fallback
├── tests/                      # 98 automated unit & edge-case tests
├── sample_data/                # Optional local sample spreadsheets
└── assets/                     # Screenshots & static media
```

---

## Screenshots

> Add screenshots to `assets/` and update the image paths below once captured.

| Overview (Light Theme) | Overview (Dark Theme) |
| :---: | :---: |
| ![Overview Light](assets/overview_light.png) | ![Overview Dark](assets/overview_dark.png) |

| Ask SmartSheet & Derived Metrics | Visualizations & Reports |
| :---: | :---: |
| ![Ask SmartSheet](assets/ask_smartsheet.png) | ![Visualizations](assets/visualizations.png) |

---

## Installation & Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/SmartSheet.git
cd SmartSheet
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq API (Optional)

SmartSheet works fully offline using its deterministic query engine. To enable optional Groq AI query planning:

```bash
cp .env.example .env
```

Edit `.env` and add your API key:

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

> **Security note:** Never commit `.env` or `.streamlit/secrets.toml`. Only schema metadata (column names, roles, dtypes, null counts) is sent to Groq—never raw dataset rows or credentials.

---

## Running Locally

```bash
streamlit run app.py
```

---

## Running Tests

Run Python syntax compilation and the full 98-test regression suite:

```bash
python -m py_compile app.py src/*.py tests/*.py
python -m unittest discover -s tests -v
```

---

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (verifying `.env` is **not** committed).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Under **Advanced settings → Secrets**, add your Groq credentials in TOML format (optional):
   ```toml
   GROQ_API_KEY = "your_actual_groq_api_key"
   GROQ_MODEL = "openai/gpt-oss-20b"
   ```
5. Click **Deploy**.

---

## Future Improvements

- Multi-step compound derived metrics (e.g., `(Quantity × Unit Price) − (Quantity × Unit Cost)`)
- Locale-aware currency detection from uploaded spreadsheets
- Persisted cleaning recipes / reusable automation templates
- Sample datasets bundled in `sample_data/` for one-click demos

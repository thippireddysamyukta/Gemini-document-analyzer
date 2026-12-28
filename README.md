# 📊 Gemini Data Science Document Analyzer

A portfolio-grade **Data Science & NLP Document Analyzer** built with **Python**, **Pandas**, **NumPy**, **Scikit-learn**, **Plotly**, **Streamlit**, and **Google Gemini (`gemini-2.5-flash`)**.

Upload tabular datasets (`CSV`, `XLSX`, `XLS`) or unstructured documents (`PDF`, `DOCX`, `TXT`, `MD`) to run automated **Exploratory Data Analysis (EDA)**, **statistical outlier detection**, **K-Means clustering**, **TF-IDF keyword extraction**, **extractive summarization**, interactive **Plotly visualizations**, and optional **Gemini AI insights & grounded Q&A**.

---

## Table of Contents

- [Why This Project Stands Out](#why-this-project-stands-out)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Running the App](#running-the-app)
- [Built-In Sample Data](#built-in-sample-data)
- [Running Unit Tests](#running-unit-tests)
- [Environment Configuration](#environment-configuration)
- [License](#license)

---

## Why This Project Stands Out

- **Data Science First:** Every core analytical workflow—profiling, IQR outlier detection, Pearson correlations, `StandardScaler` + `KMeans` segmentation, TF-IDF ranking, readability scoring, and extractive summarization—works **100% locally without requiring an API key**.
- **AI Layer as an Accelerator:** Integrates the official `google-genai` SDK (`gemini-2.5-flash` / `gemini-2.5-pro`) for executive summaries, EDA interpretation, and context-grounded Q&A.
- **Modular & Testable:** Clean separation across loader, analytics, visualization, AI service, and Streamlit UI layers—backed by `pytest` unit tests.

---

## Features

### 1. Tabular Data EDA Mode (`.csv`, `.xlsx`, `.xls`)
- **Dataset KPI Overview:** Row/column counts, missing cell count & percentage, duplicate row count, and memory footprint.
- **Column Quality Profile:** Data types, non-null counts, missing percentages, unique counts, and downloadable CSV profile report.
- **Descriptive Statistics:** Count, mean, median, std, min, quartiles, max, and **skewness**.
- **Outlier Detection:** Automated **1.5 × IQR** bounds and outlier counts/percentages per numeric feature.
- **Interactive Plotly Visualizations:** Missing-value bar chart, histograms with marginal boxplots, categorical frequency charts, and annotated Pearson correlation heatmaps with ranked strongest feature pairs.
- **K-Means Clustering:** Standardizes numeric columns with `StandardScaler`, runs `KMeans` (`k = 2..6`), plots interactive cluster scatter views, and displays mean cluster profiles.

### 2. Document NLP Mode (`.pdf`, `.docx`, `.txt`, `.md`)
- **Quantitative Text Statistics:** Word count, sentence count, lexical diversity (type-token ratio), average word/sentence length, estimated reading time, and **Flesch Reading Ease** approximation.
- **TF-IDF Keyword & Keyphrase Extraction:** Unigram/bigram ranking using Scikit-learn `TfidfVectorizer` with interactive horizontal bar charts.
- **Word Frequency Analysis:** Stopword-filtered content word frequencies with percentage share.
- **Sentence Length Distribution:** Plotly histogram of words per sentence.
- **Offline Extractive Summarization:** Selects top representative sentences using TF-IDF weighting.

### 3. Gemini AI Insights & Grounded Q&A
- **AI EDA Report:** Turns statistical summaries into data quality assessments, notable correlations, cleaning suggestions, and modeling next steps.
- **AI Executive Summary:** Produces structured Markdown summaries of research papers, notes, and reports.
- **Grounded Q&A:** Answers questions strictly from the loaded document or statistical digest.

---

## Architecture

```text
Upload File / Built-in Sample
            │
            ▼
   src/document_loader.py  (CSV / Excel / PDF / DOCX / TXT / MD)
      ├── Tabular ──► src/data_analytics.py (Pandas, NumPy, IQR, Corr, K-Means)
      └── Text    ──► src/text_analytics.py (TF-IDF, Readability, Summary)
            │
            ├──► src/visualizations.py (Interactive Plotly Charts)
            └──► src/gemini_service.py (Optional Gemini 2.5 Flash/Pro Insights & Q&A)
                        │
                        ▼
                     app.py (Streamlit Dashboard)
```

---

## Tech Stack

| Layer | Libraries / Tools |
| --- | --- |
| **Data Science & ML** | `pandas`, `numpy`, `scikit-learn` (`TfidfVectorizer`, `StandardScaler`, `KMeans`) |
| **Visualization** | `plotly` (express & graph objects) |
| **Document Parsing** | `pypdf`, `python-docx`, `openpyxl` |
| **Web Interface** | `streamlit` |
| **Generative AI** | `google-genai` (`gemini-2.5-flash`, `gemini-2.5-pro`) |
| **Testing** | `pytest` |

---

## Project Structure

```text
Gemini-document-analyzer/
├── app.py                              # Multi-mode Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── document_loader.py              # Multi-format file loader (CSV, XLSX, PDF, DOCX, TXT, MD)
│   ├── data_analytics.py               # EDA profiling, IQR outliers, correlations, K-Means
│   ├── text_analytics.py               # NLP metrics, TF-IDF keywords, frequencies, summary
│   ├── visualizations.py               # Plotly interactive chart builders
│   └── gemini_service.py               # Google Gemini API wrapper & graceful fallback
├── sample_data/
│   ├── sample_students.csv             # 30-row dataset with missing values & an outlier
│   └── sample_research_note.txt        # Sample ML/data-science research note
├── tests/
│   └── test_analytics.py               # Unit tests for analytics, loader, and AI wrapper
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── .gitignore
├── LICENSE                             # MIT License
└── README.md
```

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/thippireddysamyukta/Gemini-document-analyzer.git
   cd Gemini-document-analyzer
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Optional) Configure your Gemini API key:**
   ```powershell
   # Windows (PowerShell)
   $env:GEMINI_API_KEY="your_api_key_here"
   ```
   ```bash
   # macOS / Linux
   export GEMINI_API_KEY="your_api_key_here"
   ```
   You can also paste the key directly into the Streamlit sidebar.

---

## Running the App

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## Built-In Sample Data

Select either built-in sample from the sidebar to explore immediately:
- **`sample_data/sample_students.csv`** — 30-row academic performance dataset containing numeric/categorical features, missing values, and a deliberate outlier (`study_hours_per_week = 42`) to showcase profiling, IQR detection, correlations, and K-Means clustering.
- **`sample_data/sample_research_note.txt`** — A sample student-retention ML note to showcase TF-IDF keyword extraction, readability scoring, extractive summarization, and Gemini Q&A.

---

## Running Unit Tests

```bash
pytest -v
```

---

## Environment Configuration

| Variable | Required | Purpose |
| --- | :---: | --- |
| `GEMINI_API_KEY` | Optional | Enables Gemini AI summaries, EDA reports, and Q&A (`GOOGLE_API_KEY` is also checked as fallback). |

---

## License

Licensed under the [MIT License](LICENSE).

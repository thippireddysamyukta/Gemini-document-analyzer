# 📄 Gemini Document Analyzer

An AI-powered document analysis web application built with **Google Gemini (`gemini-2.5-flash`)** and **Gradio**. Upload PDFs or text-based documents to generate structured summaries, key insights, action items, risk reviews, or grounded answers to custom questions.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Analysis Modes](#analysis-modes)
- [How It Works](#how-it-works)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Security & Error Handling](#security--error-handling)
- [Possible Enhancements](#possible-enhancements)

---

## Overview

**Gemini Document Analyzer** streamlines reading and reviewing long or dense documents by combining Gemini's multimodal document understanding with a clean Gradio web interface. Plain-text formats (`.txt`, `.md`, `.csv`, `.json`, `.log`) are read directly as UTF-8, while binary formats like `.pdf` are uploaded via the Gemini Files API and automatically cleaned up after analysis completes.

## Features

- **Multi-Format Upload:** Supports `.pdf`, `.txt`, `.md`, `.csv`, `.json`, and `.log` files.
- **6 Analysis Modes:** Switch between comprehensive reporting, summaries, bullet takeaways, action-item tables, risk audits, and custom Q&A.
- **Optional Focus Prompt:** Add a custom question or focus area to steer any analysis mode (or use dedicated **Custom Q&A** mode for strictly document-grounded answers).
- **Automatic File Cleanup:** Deletes temporary uploaded files from the Gemini Files API inside a `finally` block once analysis finishes.
- **Environment-Based Auth:** Reads `GEMINI_API_KEY` (with fallback to `GOOGLE_API_KEY`) from environment variables—no hardcoded API keys.
- **Structured Markdown Output:** Renders headings, bullet points, and tables cleanly in the right-hand Gradio panel.
- **Low-Temperature Grounding:** Uses `temperature=0.2` for consistent, factual responses.

## Analysis Modes

| Mode | Output Format & Focus |
| --- | --- |
| **Comprehensive Analysis** | Full 5-part report: Executive Summary, Key Takeaways, Entities/Dates/Metrics, Action Items, and Risks/Open Questions |
| **Executive Summary** | Concise 1–2 paragraph summary plus 3–5 bullet highlights |
| **Key Points & Insights** | Grouped bullet list of core arguments and findings |
| **Action Items & Decisions** | Markdown table (`Item \| Owner \| Deadline/Context`) of tasks and decisions |
| **Risks & Open Questions** | List of ambiguities, assumptions, gaps, and potential risks |
| **Custom Q&A** | Answers strictly from the uploaded document without guessing |

## How It Works

```text
Upload Document (.pdf, .txt, .md, .csv, .json, .log)
        │
        ├── Plain-text file ──► Read UTF-8 content directly
        └── PDF / other file ─► Upload via Gemini Files API (client.files.upload)
        │
        ▼
Select Analysis Mode (+ optional Custom Question)
        │
        ▼
Gemini 2.5 Flash (temperature=0.2)
        │
        ▼
Formatted Markdown Report (Gradio Output)
        │
        ▼
Cleanup: Delete uploaded Gemini file (finally block)
```

## Tech Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.10+ |
| AI Model / SDK | Google Gemini API (`google-genai`, `gemini-2.5-flash`) |
| Web Interface | Gradio (`gr.Blocks`, Markdown output) |

## Project Structure

```text
Gemini-document-analyzer/
├── .gitignore          # Python, virtualenv, and secret file ignores
├── README.md           # Project documentation
├── app.py              # Document upload, Gemini analysis modes, cleanup, and Gradio UI
└── requirements.txt    # Python dependencies (gradio, google-genai)
```

## Prerequisites

- Python **3.10+** (uses modern union type annotations)
- A valid **Google Gemini API key**

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/thippireddysamyukta/Gemini-document-analyzer.git
   cd Gemini-document-analyzer
   ```

2. **(Optional) Create and activate a virtual environment:**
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

4. **Set your Gemini API key:**
   ```powershell
   # Windows (PowerShell)
   $env:GEMINI_API_KEY="your_api_key_here"
   ```
   ```bash
   # macOS / Linux
   export GEMINI_API_KEY="your_api_key_here"
   ```
   *(The app also checks `GOOGLE_API_KEY` as a fallback.)*

## Usage

Start the application:

```bash
python app.py
```

1. Open the local URL shown in the terminal (typically `http://127.0.0.1:7860`).
2. Upload a document using **Upload Document**.
3. Choose an **Analysis Mode**.
4. Optionally add a **Custom Question / Focus** (required when **Custom Q&A** is selected).
5. Click **Analyze Document** to view the formatted Markdown report.
6. Click **Clear Inputs** to reset the file and question fields.

## Security & Error Handling

- **No Hardcoded Secrets:** API keys are loaded strictly from `GEMINI_API_KEY` or `GOOGLE_API_KEY` environment variables.
- **Friendly Input Checks:** Guides the user if no file is uploaded, if the file is empty, if the API key is missing, or if **Custom Q&A** is submitted without a question.
- **Remote File Cleanup:** Always attempts to delete uploaded Gemini Files API objects after each request finishes.

## Possible Enhancements

- Support multi-document comparison across two or more uploaded files.
- Add downloadable export of analysis reports as `.md` or `.pdf`.
- Add conversation history for follow-up questions on the same document.
- Support streaming responses for longer documents.

"""Google Gemini API wrapper for AI summaries, EDA insights, and grounded Q&A."""

from __future__ import annotations

import os
from typing import Final

DEFAULT_MODEL: Final[str] = "gemini-2.5-flash"
MAX_CONTEXT_CHARS: Final[int] = 16000


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Resolve Gemini API key from explicit input or environment variables."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )


class GeminiAnalyzer:
    """Thin client wrapper around the official google-genai SDK."""

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL) -> None:
        self.api_key = resolve_api_key(api_key)
        self.model = model
        self._client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if not self.is_configured:
            raise RuntimeError(
                "Gemini API key not configured. Set GEMINI_API_KEY in your environment "
                "or paste it in the sidebar."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _generate(self, prompt: str) -> str:
        client = self._get_client()
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return response.text or "No response generated."

    def summarize_document(self, text: str) -> str:
        """Generate a structured, data-science-oriented executive summary."""
        context = text[:MAX_CONTEXT_CHARS]
        prompt = f"""
You are a senior Data Science mentor helping a student analyze a document.
Using ONLY the content provided below, return a clean Markdown analysis with:
1. **Executive Summary** (3-4 sentences)
2. **Key Findings / Takeaways** (bullet points)
3. **Methodology / Data Concepts Mentioned** (if any; otherwise state none explicitly mentioned)
4. **Actionable Next Steps or Study Questions**

Document Content:
{context}
"""
        return self._generate(prompt)

    def generate_eda_insights(self, dataset_summary: str) -> str:
        """Interpret statistical EDA summaries into concise data science recommendations."""
        context = dataset_summary[:MAX_CONTEXT_CHARS]
        prompt = f"""
You are a senior Data Scientist reviewing an automated Exploratory Data Analysis (EDA) summary.
Provide a concise, practical Markdown report containing:
1. **Data Quality Assessment** (missing values, duplicates, potential outliers)
2. **Notable Statistical Patterns & Correlations**
3. **Recommended Cleaning & Feature Engineering Steps**
4. **Suggested Modeling or Visualization Next Steps**

Ground every observation strictly in the summary below.

EDA Summary:
{context}
"""
        return self._generate(prompt)

    def answer_question(self, context: str, question: str) -> str:
        """Answer a user question grounded strictly in the loaded document or EDA digest."""
        clipped_context = context[:MAX_CONTEXT_CHARS]
        prompt = f"""
Answer the user's question using ONLY the context provided below.
If the answer cannot be found in the context, reply:
"I couldn't find enough information in the loaded document/dataset to answer that."

Context:
{clipped_context}

Question:
{question}
"""
        return self._generate(prompt)

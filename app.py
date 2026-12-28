import os
from pathlib import Path
import gradio as gr
from google import genai
from google.genai import types

MODEL_NAME = "gemini-2.5-flash"

ANALYSIS_PROMPTS = {
    "Comprehensive Analysis": (
        "Analyze the attached document thoroughly and return a well-structured Markdown report with:\n"
        "1. **Executive Summary** (3–5 sentences)\n"
        "2. **Key Takeaways & Insights** (bullet points)\n"
        "3. **Important Entities, Dates, or Metrics** (if present)\n"
        "4. **Action Items / Recommendations** (if present)\n"
        "5. **Risks, Gaps, or Open Questions**"
    ),
    "Executive Summary": (
        "Provide a concise, accurate executive summary of the attached document in Markdown. "
        "Capture the main purpose, core findings, and conclusion in 1–2 short paragraphs plus 3–5 bullet highlights."
    ),
    "Key Points & Insights": (
        "Extract the most important points, arguments, and insights from the attached document "
        "as a clearly grouped Markdown bullet list."
    ),
    "Action Items & Decisions": (
        "Identify every action item, next step, responsibility, deadline, and key decision mentioned in the document. "
        "Present them in a Markdown table when possible (Item | Owner | Deadline/Context). "
        "If none are found, state that clearly."
    ),
    "Risks & Open Questions": (
        "Review the attached document for potential risks, ambiguities, missing information, "
        "assumptions, or open questions. Present them clearly in Markdown."
    ),
    "Custom Q&A": (
        "Answer the user's question accurately using ONLY the information present in the attached document. "
        "If the answer is not in the document, clearly say so instead of guessing."
    ),
}

PLAIN_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".log"}


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key. Set the `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) environment variable before running."
        )
    return genai.Client(api_key=api_key)


def _build_prompt(mode: str, custom_question: str) -> str:
    base_prompt = ANALYSIS_PROMPTS[mode]
    question = (custom_question or "").strip()

    if mode == "Custom Q&A":
        if not question:
            raise ValueError("Please enter a question when using the **Custom Q&A** mode.")
        return f"{base_prompt}\n\nQuestion:\n{question}"

    if question:
        return f"{base_prompt}\n\nAdditional user focus / question:\n{question}"

    return base_prompt


def analyze_document(file_path: str | None, mode: str, custom_question: str) -> str:
    """Analyze an uploaded document with Google Gemini and return Markdown output."""
    if not file_path:
        return "Please upload a document (PDF, TXT, MD, CSV, or JSON) to analyze."

    path = Path(file_path)
    if not path.exists():
        return "The uploaded file could not be found. Please try uploading it again."

    try:
        prompt = _build_prompt(mode, custom_question)
        client = _get_client()
    except ValueError as exc:
        return f"⚠️ **Configuration / Input Error:** {exc}"

    uploaded_file = None
    try:
        if path.suffix.lower() in PLAIN_TEXT_EXTENSIONS:
            text_content = path.read_text(encoding="utf-8", errors="replace")
            if not text_content.strip():
                return "The uploaded text file appears to be empty."
            contents = [
                prompt,
                f"Document filename: {path.name}\n\n---\n{text_content}\n---",
            ]
        else:
            uploaded_file = client.files.upload(file=str(path))
            contents = [prompt, uploaded_file]

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return response.text or "No analysis text was returned by the model."
    except Exception as exc:
        return f"❌ **Analysis Error:** {exc}"
    finally:
        if uploaded_file is not None and getattr(uploaded_file, "name", None):
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="Gemini Document Analyzer") as demo:
        gr.Markdown(
            "# 📄 Gemini Document Analyzer\n"
            "Upload a document (**PDF, TXT, MD, CSV, or JSON**) to generate structured summaries, "
            "key takeaways, action items, risk reviews, or document-grounded answers using **Google Gemini**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Upload Document",
                    file_types=[".pdf", ".txt", ".md", ".csv", ".json", ".log"],
                    type="filepath",
                )
                mode_input = gr.Dropdown(
                    choices=list(ANALYSIS_PROMPTS.keys()),
                    value="Comprehensive Analysis",
                    label="Analysis Mode",
                )
                question_input = gr.Textbox(
                    label="Custom Question / Focus (Optional, required for Custom Q&A)",
                    placeholder="e.g., What are the main deadlines and deliverables mentioned?",
                    lines=3,
                )
                analyze_btn = gr.Button("Analyze Document", variant="primary")
                clear_btn = gr.ClearButton(
                    components=[file_input, question_input],
                    value="Clear Inputs",
                )

            with gr.Column(scale=2):
                output_md = gr.Markdown(
                    value="*Upload a document and click **Analyze Document** to see results here.*"
                )

        analyze_btn.click(
            fn=analyze_document,
            inputs=[file_input, mode_input, question_input],
            outputs=output_md,
        )

        clear_btn.click(
            fn=lambda: "*Upload a document and click **Analyze Document** to see results here.*",
            inputs=None,
            outputs=output_md,
        )

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch()

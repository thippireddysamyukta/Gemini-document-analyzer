"""Streamlit dashboard for Data Science Document & Dataset Analysis powered by Google Gemini."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.data_analytics import (
    build_data_context_summary,
    compute_column_profile,
    compute_correlation_matrix,
    compute_dataset_overview,
    compute_numeric_summary,
    detect_outliers_iqr,
    extract_top_correlations,
    run_kmeans_segmentation,
)
from src.document_loader import LoadedContent, load_file
from src.gemini_service import DEFAULT_MODEL, GeminiAnalyzer
from src.text_analytics import (
    compute_text_stats,
    extract_tfidf_keywords,
    extract_word_frequencies,
    extractive_summary,
    sentence_length_series,
)
from src.visualizations import (
    plot_categorical_counts,
    plot_cluster_scatter,
    plot_correlation_heatmap,
    plot_missing_values,
    plot_numeric_distribution,
    plot_sentence_lengths,
    plot_tfidf_keywords,
    plot_word_frequencies,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "sample_data" / "sample_students.csv"
SAMPLE_TXT = BASE_DIR / "sample_data" / "sample_research_note.txt"


def _render_sidebar() -> tuple[LoadedContent | None, GeminiAnalyzer]:
    with st.sidebar:
        st.header("Data Source")
        source_mode = st.radio(
            "Choose input",
            ["Upload File", "Sample CSV (EDA)", "Sample Research Note (NLP)"],
            index=1,
        )

        loaded: LoadedContent | None = None
        if source_mode == "Upload File":
            uploaded = st.file_uploader(
                "Upload a document or dataset",
                type=["csv", "xlsx", "xls", "pdf", "docx", "txt", "md"],
            )
            if uploaded is not None:
                try:
                    loaded = load_file(uploaded, filename=uploaded.name)
                except Exception as exc:
                    st.error(f"Could not read file: {exc}")
        elif source_mode == "Sample CSV (EDA)" and SAMPLE_CSV.exists():
            loaded = load_file(SAMPLE_CSV)
        elif source_mode == "Sample Research Note (NLP)" and SAMPLE_TXT.exists():
            loaded = load_file(SAMPLE_TXT)

        st.divider()
        st.header("Gemini AI Settings")
        api_key = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            help="Leave blank to use GEMINI_API_KEY from environment. All Data Science & NLP analytics work without a key.",
        )
        model_name = st.selectbox(
            "Model",
            [DEFAULT_MODEL, "gemini-2.5-pro"],
            index=0,
        )
        analyzer = GeminiAnalyzer(api_key=api_key, model=model_name)
        if analyzer.is_configured:
            st.success("Gemini API configured")
        else:
            st.info("No API key detected — offline EDA & NLP tools remain fully available.")

    return loaded, analyzer


def _render_tabular_mode(content: LoadedContent, analyzer: GeminiAnalyzer) -> None:
    df = content.dataframe
    if df is None or df.empty:
        st.warning("The uploaded tabular file is empty.")
        return

    overview = compute_dataset_overview(df)
    col_profile = compute_column_profile(df)
    num_summary = compute_numeric_summary(df)
    outliers_df = detect_outliers_iqr(df)
    corr_matrix = compute_correlation_matrix(df)
    top_corr = extract_top_correlations(df)
    numeric_cols = list(df.select_dtypes(include="number").columns)
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    st.subheader(f"Dataset Overview — `{content.filename}`")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Rows", f"{overview['rows']:,}")
    m2.metric("Columns", f"{overview['columns']:,}")
    m3.metric("Missing Cells", f"{overview['missing_cells']} ({overview['missing_pct']}%)")
    m4.metric("Duplicates", f"{overview['duplicate_rows']}")
    m5.metric("Memory", f"{overview['memory_kb']} KB")

    tab_profile, tab_viz, tab_cluster, tab_ai = st.tabs(
        ["Profile & Outliers", "Distributions & Correlations", "K-Means Clustering", "Gemini AI Insights & Q&A"]
    )

    with tab_profile:
        st.markdown("#### Data Preview")
        st.dataframe(df.head(15), use_container_width=True)

        st.markdown("#### Column Quality Profile")
        st.dataframe(col_profile, use_container_width=True)
        st.plotly_chart(plot_missing_values(col_profile), use_container_width=True)

        if not num_summary.empty:
            st.markdown("#### Numeric Descriptive Statistics")
            st.dataframe(num_summary, use_container_width=True)

        if not outliers_df.empty:
            st.markdown("#### Outlier Detection (1.5 × IQR Rule)")
            st.dataframe(outliers_df, use_container_width=True)

        st.download_button(
            "Download Column Profile (CSV)",
            data=col_profile.to_csv(index=False).encode("utf-8"),
            file_name=f"{Path(content.filename).stem}_profile.csv",
            mime="text/csv",
        )

    with tab_viz:
        if numeric_cols:
            selected_num = st.selectbox("Select numeric column for distribution", numeric_cols)
            st.plotly_chart(plot_numeric_distribution(df, selected_num), use_container_width=True)
        if categorical_cols:
            selected_cat = st.selectbox("Select categorical column for frequency counts", categorical_cols)
            st.plotly_chart(plot_categorical_counts(df, selected_cat), use_container_width=True)
        if not corr_matrix.empty:
            st.plotly_chart(plot_correlation_heatmap(corr_matrix), use_container_width=True)
            if not top_corr.empty:
                st.markdown("#### Strongest Feature Correlations")
                st.dataframe(top_corr, use_container_width=True)
        else:
            st.info("At least two numeric columns are required to compute a correlation matrix.")

    with tab_cluster:
        if len(numeric_cols) < 2:
            st.info("K-Means clustering requires at least two numeric columns.")
        else:
            max_k = min(6, max(2, len(df.dropna(subset=numeric_cols))))
            k = st.slider("Number of clusters (k)", min_value=2, max_value=max_k, value=min(3, max_k))
            clustered, profile = run_kmeans_segmentation(df, n_clusters=k)
            if clustered.empty:
                st.warning("Not enough complete numeric rows to run K-Means clustering.")
            else:
                c1, c2 = st.columns(2)
                x_col = c1.selectbox("X-axis feature", numeric_cols, index=0)
                y_col = c2.selectbox("Y-axis feature", numeric_cols, index=min(1, len(numeric_cols) - 1))
                st.plotly_chart(plot_cluster_scatter(clustered, x_col, y_col), use_container_width=True)
                st.markdown("#### Cluster Mean Profile")
                st.dataframe(profile, use_container_width=True)

    with tab_ai:
        digest = build_data_context_summary(df)
        with st.expander("View statistical context sent to Gemini"):
            st.text(digest)

        if st.button("Generate AI EDA Report"):
            if not analyzer.is_configured:
                st.warning("Please configure GEMINI_API_KEY in the sidebar or environment first.")
            else:
                with st.spinner("Analyzing dataset with Gemini..."):
                    try:
                        report = analyzer.generate_eda_insights(digest)
                        st.markdown(report)
                    except Exception as exc:
                        st.error(f"Gemini request failed: {exc}")

        st.divider()
        question = st.text_input("Ask a question about this dataset")
        if st.button("Ask Dataset") and question.strip():
            if not analyzer.is_configured:
                st.warning("Please configure GEMINI_API_KEY in the sidebar or environment first.")
            else:
                with st.spinner("Generating grounded answer..."):
                    try:
                        answer = analyzer.answer_question(digest, question.strip())
                        st.markdown(answer)
                    except Exception as exc:
                        st.error(f"Gemini request failed: {exc}")


def _render_text_mode(content: LoadedContent, analyzer: GeminiAnalyzer) -> None:
    text = content.text
    if not text.strip():
        st.warning("No extractable text was found in this document.")
        return

    stats = compute_text_stats(text)
    st.subheader(f"Document NLP Analytics — `{content.filename}`")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Words", f"{stats['words']:,}")
    m2.metric("Sentences", f"{stats['sentences']:,}")
    m3.metric("Lexical Diversity", f"{stats['lexical_diversity']:.3f}")
    m4.metric("Flesch Ease", f"{stats['flesch_reading_ease']}")
    m5.metric("Est. Reading Time", f"{stats['reading_time_min']} min")

    tab_nlp, tab_summary, tab_ai = st.tabs(
        ["TF-IDF & Frequency Analysis", "Extractive Summary & Text", "Gemini AI Summary & Q&A"]
    )

    with tab_nlp:
        top_n = st.slider("Top terms to display", min_value=5, max_value=25, value=12)
        keywords_df = extract_tfidf_keywords(text, top_n=top_n, ngram_range=(1, 2))
        freq_df = extract_word_frequencies(text, top_n=top_n)
        sent_df = sentence_length_series(text)

        left, right = st.columns(2)
        with left:
            if not keywords_df.empty:
                st.plotly_chart(plot_tfidf_keywords(keywords_df), use_container_width=True)
                st.dataframe(keywords_df, use_container_width=True)
        with right:
            if not freq_df.empty:
                st.plotly_chart(plot_word_frequencies(freq_df), use_container_width=True)
                st.dataframe(freq_df, use_container_width=True)

        if not sent_df.empty:
            st.plotly_chart(plot_sentence_lengths(sent_df), use_container_width=True)

    with tab_summary:
        n_sent = st.slider("Extractive summary length (sentences)", min_value=1, max_value=6, value=3)
        st.markdown("#### Offline TF-IDF Extractive Summary")
        for idx, sentence in enumerate(extractive_summary(text, num_sentences=n_sent), start=1):
            st.markdown(f"{idx}. {sentence}")

        st.markdown("#### Extracted Document Text")
        st.text_area("Raw text", value=text[:15000], height=280)

    with tab_ai:
        if st.button("Generate Gemini Executive Summary"):
            if not analyzer.is_configured:
                st.warning("Please configure GEMINI_API_KEY in the sidebar or environment first.")
            else:
                with st.spinner("Summarizing document with Gemini..."):
                    try:
                        summary = analyzer.summarize_document(text)
                        st.markdown(summary)
                    except Exception as exc:
                        st.error(f"Gemini request failed: {exc}")

        st.divider()
        question = st.text_input("Ask a question about this document")
        if st.button("Ask Document") and question.strip():
            if not analyzer.is_configured:
                st.warning("Please configure GEMINI_API_KEY in the sidebar or environment first.")
            else:
                with st.spinner("Finding grounded answer..."):
                    try:
                        answer = analyzer.answer_question(text, question.strip())
                        st.markdown(answer)
                    except Exception as exc:
                        st.error(f"Gemini request failed: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="Gemini Data Science Document Analyzer",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 Gemini Data Science Document Analyzer")
    st.caption(
        "Combine classical Data Science & NLP analytics (Pandas, NumPy, Scikit-learn, Plotly) "
        "with Google Gemini AI insights for datasets and research documents."
    )

    loaded, analyzer = _render_sidebar()
    if loaded is None:
        st.info("Upload a CSV, Excel, PDF, DOCX, TXT, or MD file from the sidebar, or choose a built-in sample.")
        return

    if loaded.file_type == "tabular":
        _render_tabular_mode(loaded, analyzer)
    else:
        _render_text_mode(loaded, analyzer)


if __name__ == "__main__":
    main()

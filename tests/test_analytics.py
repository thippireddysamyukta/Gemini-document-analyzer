"""Unit tests for data science, NLP, loader, and Gemini wrapper modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_analytics import (
    compute_column_profile,
    compute_correlation_matrix,
    compute_dataset_overview,
    compute_numeric_summary,
    detect_outliers_iqr,
    extract_top_correlations,
    run_kmeans_segmentation,
)
from src.document_loader import load_file
from src.gemini_service import GeminiAnalyzer
from src.text_analytics import (
    compute_text_stats,
    extract_tfidf_keywords,
    extract_word_frequencies,
    extractive_summary,
)

SAMPLE_TEXT = (
    "Machine learning models rely on clean training data and robust feature engineering. "
    "Exploratory data analysis reveals missing values, skewness, and extreme outliers. "
    "Cross-validation helps evaluate model generalization and prevent overfitting. "
    "Interpretable models like logistic regression complement tree ensembles."
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hours": [2, 4, 6, 8, 10, 12, 40],
            "score": [50, 58, 66, 74, 82, 90, 99],
            "dept": ["DS", "DS", "CS", "CS", "Stats", "Stats", None],
        }
    )


def test_text_stats_and_tfidf() -> None:
    stats = compute_text_stats(SAMPLE_TEXT)
    assert stats["words"] > 20
    assert stats["sentences"] == 4
    assert 0.0 <= stats["lexical_diversity"] <= 1.0
    assert 0.0 <= stats["flesch_reading_ease"] <= 100.0

    keywords = extract_tfidf_keywords(SAMPLE_TEXT, top_n=5)
    assert not keywords.empty
    assert list(keywords.columns) == ["keyword", "tfidf_score"]

    freqs = extract_word_frequencies(SAMPLE_TEXT, top_n=5)
    assert not freqs.empty
    assert "models" in freqs["term"].tolist()

    summary = extractive_summary(SAMPLE_TEXT, num_sentences=2)
    assert len(summary) == 2


def test_data_analytics_eda_and_clustering() -> None:
    df = _sample_df()
    overview = compute_dataset_overview(df)
    assert overview["rows"] == 7
    assert overview["columns"] == 3
    assert overview["missing_cells"] == 1

    profile = compute_column_profile(df)
    assert len(profile) == 3

    num_summary = compute_numeric_summary(df)
    assert "median" in num_summary.columns
    assert "skewness" in num_summary.columns

    outliers = detect_outliers_iqr(df)
    hours_row = outliers[outliers["column"] == "hours"].iloc[0]
    assert hours_row["outlier_count"] == 1

    corr = compute_correlation_matrix(df)
    assert corr.shape == (2, 2)

    top_corr = extract_top_correlations(df)
    assert not top_corr.empty
    assert top_corr.iloc[0]["correlation"] > 0.7

    clustered, cluster_profile = run_kmeans_segmentation(df, n_clusters=2)
    assert "cluster" in clustered.columns
    assert len(cluster_profile) == 2


def test_document_loader_and_gemini_fallback(tmp_path: Path) -> None:
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    loaded_csv = load_file(csv_path)
    assert loaded_csv.file_type == "tabular"
    assert loaded_csv.dataframe is not None
    assert loaded_csv.dataframe.shape == (2, 2)

    txt_path = tmp_path / "note.txt"
    txt_path.write_text("Hello data science.", encoding="utf-8")
    loaded_txt = load_file(txt_path)
    assert loaded_txt.file_type == "text"
    assert "data science" in loaded_txt.text

    with pytest.raises(ValueError, match="Unsupported file type"):
        bad_path = tmp_path / "archive.zip"
        bad_path.write_bytes(b"123")
        load_file(bad_path)

    analyzer = GeminiAnalyzer(api_key="")
    assert analyzer.is_configured is False
    with pytest.raises(RuntimeError, match="API key not configured"):
        analyzer.summarize_document("test")

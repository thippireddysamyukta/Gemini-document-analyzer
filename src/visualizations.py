"""Interactive Plotly visualization builders for EDA and NLP analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_missing_values(column_profile: pd.DataFrame) -> go.Figure:
    """Bar chart of missing value percentages per column."""
    fig = px.bar(
        column_profile.sort_values("missing_pct", ascending=False),
        x="column",
        y="missing_pct",
        text="missing_count",
        title="Missing Values by Column (%)",
        labels={"column": "Column", "missing_pct": "Missing (%)"},
        color="missing_pct",
        color_continuous_scale="OrRd",
    )
    fig.update_layout(height=380, coloraxis_showscale=False)
    fig.update_traces(textposition="outside")
    return fig


def plot_numeric_distribution(df: pd.DataFrame, column: str) -> go.Figure:
    """Histogram with marginal boxplot for a selected numeric column."""
    fig = px.histogram(
        df,
        x=column,
        marginal="box",
        nbins=25,
        title=f"Distribution of {column}",
        color_discrete_sequence=["#2563eb"],
    )
    fig.update_layout(height=400, bargap=0.05)
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Annotated Pearson correlation heatmap."""
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap (Pearson r)",
    )
    fig.update_layout(height=440)
    return fig


def plot_categorical_counts(df: pd.DataFrame, column: str, top_n: int = 12) -> go.Figure:
    """Bar chart of the most frequent categories in a column."""
    counts = (
        df[column]
        .astype("string")
        .fillna("(Missing)")
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    counts.columns = [column, "count"]
    fig = px.bar(
        counts,
        x=column,
        y="count",
        text="count",
        title=f"Top Categories in {column}",
        color_discrete_sequence=["#0f766e"],
    )
    fig.update_layout(height=380)
    fig.update_traces(textposition="outside")
    return fig


def plot_cluster_scatter(clustered_df: pd.DataFrame, x_col: str, y_col: str) -> go.Figure:
    """Scatter plot visualizing K-Means clusters across two numeric features."""
    fig = px.scatter(
        clustered_df,
        x=x_col,
        y=y_col,
        color="cluster",
        title=f"K-Means Clusters: {x_col} vs {y_col}",
        opacity=0.85,
    )
    fig.update_layout(height=420)
    return fig


def plot_tfidf_keywords(keywords_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top TF-IDF keywords/keyphrases."""
    plot_df = keywords_df.sort_values("tfidf_score", ascending=True)
    fig = px.bar(
        plot_df,
        x="tfidf_score",
        y="keyword",
        orientation="h",
        title="Top TF-IDF Keywords & Keyphrases",
        labels={"tfidf_score": "Mean TF-IDF Score", "keyword": "Term"},
        color="tfidf_score",
        color_continuous_scale="Blues",
    )
    fig.update_layout(height=430, coloraxis_showscale=False)
    return fig


def plot_word_frequencies(freq_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of most frequent content words."""
    plot_df = freq_df.sort_values("count", ascending=True)
    fig = px.bar(
        plot_df,
        x="count",
        y="term",
        orientation="h",
        title="Most Frequent Content Words",
        labels={"count": "Frequency", "term": "Word"},
        color_discrete_sequence=["#7c3aed"],
    )
    fig.update_layout(height=430)
    return fig


def plot_sentence_lengths(sent_df: pd.DataFrame) -> go.Figure:
    """Histogram of words per sentence."""
    fig = px.histogram(
        sent_df,
        x="word_count",
        nbins=20,
        title="Sentence Length Distribution (Words per Sentence)",
        labels={"word_count": "Words per Sentence"},
        color_discrete_sequence=["#0891b2"],
    )
    fig.update_layout(height=360, bargap=0.08)
    return fig

"""Exploratory Data Analysis (EDA) helpers using Pandas, NumPy, and Scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def compute_dataset_overview(df: pd.DataFrame) -> dict[str, int | float]:
    """Return high-level dataset profiling metrics."""
    rows, cols = df.shape
    total_cells = rows * cols
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round((missing_cells / total_cells) * 100, 2) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum())
    numeric_cols = int(df.select_dtypes(include=[np.number]).shape[1])
    categorical_cols = int(cols - numeric_cols)
    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2)

    return {
        "rows": rows,
        "columns": cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "memory_kb": memory_kb,
    }


def compute_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-column data quality profile table."""
    rows = len(df)
    records = []
    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        records.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "missing_count": missing,
                "missing_pct": round((missing / rows) * 100, 2) if rows else 0.0,
                "unique_values": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)


def compute_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics including median and skewness for numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        return pd.DataFrame()

    summary = num_df.describe().T
    summary["median"] = num_df.median()
    summary["skewness"] = num_df.skew(numeric_only=True)
    ordered_cols = ["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max", "skewness"]
    available = [c for c in ordered_cols if c in summary.columns]
    return summary[available].round(3).reset_index().rename(columns={"index": "column"})


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Detect outliers in numeric columns using the 1.5 * IQR rule."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        return pd.DataFrame(
            columns=["column", "q1", "q3", "iqr", "lower_bound", "upper_bound", "outlier_count", "outlier_pct"]
        )

    records = []
    for col in num_df.columns:
        series = num_df[col].dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((series < lower) | (series > upper)).sum())
        records.append(
            {
                "column": col,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "outlier_count": outliers,
                "outlier_pct": round((outliers / len(series)) * 100, 2),
            }
        )
    return pd.DataFrame(records).sort_values("outlier_count", ascending=False).reset_index(drop=True)


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        return pd.DataFrame()
    return num_df.corr(numeric_only=True).round(3)


def extract_top_correlations(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the strongest unique numeric feature pairs ranked by |r|."""
    corr = compute_correlation_matrix(df)
    if corr.empty:
        return pd.DataFrame(columns=["feature_1", "feature_2", "correlation", "strength"])

    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.isna(val):
                continue
            r = float(val)
            abs_r = abs(r)
            if abs_r >= 0.7:
                strength = "Strong"
            elif abs_r >= 0.4:
                strength = "Moderate"
            else:
                strength = "Weak"
            pairs.append(
                {
                    "feature_1": cols[i],
                    "feature_2": cols[j],
                    "correlation": round(r, 3),
                    "strength": strength,
                }
            )

    if not pairs:
        return pd.DataFrame(columns=["feature_1", "feature_2", "correlation", "strength"])

    result = pd.DataFrame(pairs)
    result["abs_r"] = result["correlation"].abs()
    return (
        result.sort_values("abs_r", ascending=False)
        .drop(columns=["abs_r"])
        .head(top_n)
        .reset_index(drop=True)
    )


def run_kmeans_segmentation(df: pd.DataFrame, n_clusters: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster complete numeric rows using StandardScaler + K-Means.

    Returns a copy of the scored subset with a `cluster` column and a cluster profile summary.
    """
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if num_df.shape[1] < 2 or len(num_df) < n_clusters:
        return pd.DataFrame(), pd.DataFrame()

    scaler = StandardScaler()
    scaled = scaler.fit_transform(num_df)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)

    clustered = num_df.copy()
    clustered["cluster"] = labels.astype(str)
    profile = clustered.groupby("cluster").mean().round(2).reset_index()
    profile.insert(1, "count", clustered.groupby("cluster").size().values)
    return clustered, profile


def build_data_context_summary(df: pd.DataFrame, max_rows: int = 5) -> str:
    """Create a compact text digest of a DataFrame for Gemini prompting."""
    overview = compute_dataset_overview(df)
    col_profile = compute_column_profile(df)
    num_summary = compute_numeric_summary(df)
    outliers = detect_outliers_iqr(df)
    top_corr = extract_top_correlations(df, top_n=5)

    parts = [
        f"Dataset Shape: {overview['rows']} rows x {overview['columns']} columns",
        f"Numeric columns: {overview['numeric_columns']} | Categorical columns: {overview['categorical_columns']}",
        f"Missing cells: {overview['missing_cells']} ({overview['missing_pct']}%) | Duplicate rows: {overview['duplicate_rows']}",
        "\nColumn Profile:\n" + col_profile.to_string(index=False),
    ]
    if not num_summary.empty:
        parts.append("\nNumeric Summary:\n" + num_summary.to_string(index=False))
    if not outliers.empty:
        parts.append("\nIQR Outliers:\n" + outliers.to_string(index=False))
    if not top_corr.empty:
        parts.append("\nTop Correlations:\n" + top_corr.to_string(index=False))
    parts.append(f"\nSample Rows (first {min(max_rows, len(df))}):\n" + df.head(max_rows).to_string(index=False))
    return "\n".join(parts)

"""Exploratory Data Analysis utilities and interactive Plotly visualizations."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import (
    CATEGORICAL_FEATURES,
    FEATURE_SCHEMA,
    NUMERIC_FEATURES,
    PALETTE,
    TARGET_COL,
)


def get_missing_summary(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column missing-value summary including '?' placeholders."""
    rows = []
    n_rows = len(df_raw)
    for col in df_raw.columns:
        q_count = int((df_raw[col].astype(str).str.strip() == "?").sum())
        nan_count = int(df_raw[col].isna().sum())
        total = q_count + nan_count
        rows.append(
            {
                "Column": col,
                "Placeholder ('?')": q_count,
                "NaN Count": nan_count,
                "Total Missing": total,
                "Missing (%)": round((total / n_rows) * 100, 2) if n_rows else 0.0,
            }
        )
    return pd.DataFrame(rows)


def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for numerical clinical features."""
    cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    summary = df[cols].describe().T
    summary["missing"] = df[cols].isna().sum()
    return summary.round(2)


def plot_target_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot the binary heart disease target distribution."""
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["No Disease (0)", "Disease Present (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    colors = [PALETTE["emerald"], PALETTE["crimson"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v} ({v / sum(values):.1%})" for v in values],
                textposition="outside",
                width=0.5,
            )
        ]
    )
    fig.update_layout(
        title="Target Class Distribution (Binarized UCI Target)",
        yaxis_title="Patient Count",
        xaxis_title="Outcome",
        template="plotly_white",
        height=360,
        margin=dict(t=55, b=40, l=40, r=20),
        yaxis=dict(range=[0, max(values) * 1.18 if values else 10]),
    )
    return fig


def plot_numeric_distribution(df: pd.DataFrame, feature: str) -> go.Figure:
    """Plot a histogram + marginal box plot of a numerical feature split by target."""
    meta = FEATURE_SCHEMA.get(feature, {})
    label = meta.get("label", feature)
    unit = meta.get("unit", "")
    axis_label = f"{label} ({unit})" if unit else label

    plot_df = df[[feature, TARGET_COL]].dropna().copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map(
        {0: "No Disease", 1: "Disease Present"}
    )

    fig = px.histogram(
        plot_df,
        x=feature,
        color="Outcome",
        barmode="overlay",
        marginal="box",
        opacity=0.72,
        color_discrete_map={
            "No Disease": PALETTE["teal"],
            "Disease Present": PALETTE["crimson"],
        },
        labels={feature: axis_label},
        title=f"{label} Distribution by Heart Disease Outcome",
    )
    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(t=55, b=40, l=40, r=20),
        legend_title_text="Outcome",
    )
    return fig


def plot_categorical_vs_target(df: pd.DataFrame, feature: str) -> go.Figure:
    """Plot grouped counts and disease prevalence for a categorical feature."""
    meta = FEATURE_SCHEMA.get(feature, {})
    label = meta.get("label", feature)
    options = meta.get("options", {})

    plot_df = df[[feature, TARGET_COL]].dropna().copy()
    plot_df["Category"] = plot_df[feature].map(
        lambda v: options.get(float(v), str(v))
    )
    plot_df["Outcome"] = plot_df[TARGET_COL].map(
        {0: "No Disease", 1: "Disease Present"}
    )

    grouped = (
        plot_df.groupby(["Category", "Outcome"], as_index=False)
        .size()
        .rename(columns={"size": "Count"})
    )

    fig = px.bar(
        grouped,
        x="Category",
        y="Count",
        color="Outcome",
        barmode="group",
        color_discrete_map={
            "No Disease": PALETTE["teal"],
            "Disease Present": PALETTE["crimson"],
        },
        title=f"{label} vs. Heart Disease Outcome",
    )
    fig.update_layout(
        template="plotly_white",
        height=380,
        xaxis_title=label,
        yaxis_title="Patient Count",
        margin=dict(t=55, b=40, l=40, r=20),
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Plot Pearson correlation heatmap across numeric features and target."""
    cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL] if c in df.columns]
    corr = df[cols].corr(numeric_only=True).round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Feature Correlation Matrix (Pearson r)",
    )
    fig.update_layout(
        template="plotly_white",
        height=540,
        margin=dict(t=55, b=40, l=40, r=20),
    )
    return fig


def plot_age_vs_thalach(df: pd.DataFrame) -> go.Figure:
    """Plot Age vs. Max Heart Rate Achieved colored by target outcome."""
    plot_df = df[["age", "thalach", TARGET_COL]].dropna().copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map(
        {0: "No Disease", 1: "Disease Present"}
    )

    fig = px.scatter(
        plot_df,
        x="age",
        y="thalach",
        color="Outcome",
        opacity=0.8,
        color_discrete_map={
            "No Disease": PALETTE["teal"],
            "Disease Present": PALETTE["crimson"],
        },
        labels={
            "age": "Age (years)",
            "thalach": "Max Heart Rate Achieved (bpm)",
        },
        title="Age vs. Maximum Heart Rate Achieved by Outcome",
    )
    fig.update_layout(
        template="plotly_white",
        height=400,
        margin=dict(t=55, b=40, l=40, r=20),
    )
    return fig

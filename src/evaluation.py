"""Model evaluation metrics, JSON persistence, and interactive comparison charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from config import METRICS_SUMMARY_PATH, MODELS_DIR, PALETTE


def compute_model_metrics(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted classification pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    supports_proba = hasattr(pipeline, "predict_proba")
    y_prob = pipeline.predict_proba(X_test)[:, 1] if supports_proba else None

    cm = confusion_matrix(y_test, y_pred)
    metrics: dict[str, Any] = {
        "model_name": model_name,
        "supports_probability": supports_proba,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["No Disease (0)", "Disease Present (1)"],
            output_dict=True,
            zero_division=0,
        ),
    }

    if y_prob is not None:
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))
        metrics["roc_curve"] = {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "thresholds": [float(x) for x in thresholds],
        }
    else:
        metrics["roc_auc"] = None
        metrics["roc_curve"] = None

    return metrics


def save_metrics_summary(
    summary: dict[str, Any],
    path: Path = METRICS_SUMMARY_PATH,
) -> Path:
    """Persist computed evaluation metrics to JSON."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path


def load_metrics_summary(path: Path = METRICS_SUMMARY_PATH) -> dict[str, Any]:
    """Load persisted evaluation metrics from JSON."""
    if not path.exists():
        raise FileNotFoundError(
            f"Metrics summary not found at {path}. Run `python -m src.train` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def plot_confusion_matrix_heatmap(
    cm: list[list[int]],
    model_name: str,
) -> go.Figure:
    """Create a Plotly heatmap for a 2x2 binary confusion matrix."""
    labels = ["No Disease (0)", "Disease Present (1)"]
    annotations_text = [
        [f"TN: {cm[0][0]}", f"FP: {cm[0][1]}"],
        [f"FN: {cm[1][0]}", f"TP: {cm[1][1]}"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=annotations_text,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        height=360,
        margin=dict(t=55, b=45, l=60, r=20),
    )
    return fig


def plot_roc_curves(models_metrics: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot overlaid ROC curves for all evaluated models."""
    fig = go.Figure()
    color_cycle = [PALETTE["teal"], PALETTE["blue"], PALETTE["navy"]]

    for idx, (key, m) in enumerate(models_metrics.items()):
        roc_data = m.get("roc_curve")
        if not roc_data:
            continue
        auc_val = m.get("roc_auc", 0.0)
        fig.add_trace(
            go.Scatter(
                x=roc_data["fpr"],
                y=roc_data["tpr"],
                mode="lines",
                name=f"{m['model_name']} (AUC = {auc_val:.3f})",
                line=dict(color=color_cycle[idx % len(color_cycle)], width=3),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.500)",
            line=dict(color="#94A3B8", width=2, dash="dash"),
        )
    )

    fig.update_layout(
        title="ROC Curve Comparison (Test Set)",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Sensitivity / Recall)",
        template="plotly_white",
        height=420,
        margin=dict(t=55, b=45, l=50, r=20),
        legend=dict(x=0.45, y=0.08, bgcolor="rgba(255,255,255,0.85)"),
    )
    return fig


def plot_model_comparison_bar(models_metrics: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    colors = [PALETTE["teal"], PALETTE["blue"]]

    fig = go.Figure()
    for idx, (_, m) in enumerate(models_metrics.items()):
        values = [round(float(m.get(k) or 0.0), 4) for k in metric_keys]
        fig.add_trace(
            go.Bar(
                name=m["model_name"],
                x=metric_labels,
                y=values,
                marker_color=colors[idx % len(colors)],
                text=[f"{v:.1%}" for v in values],
                textposition="outside",
            )
        )

    fig.update_layout(
        title="Model Performance Comparison (Held-Out Test Set)",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.12], tickformat=".0%"),
        barmode="group",
        template="plotly_white",
        height=420,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig

"""HEARTWISE: Heart Disease Risk Prediction System (Educational ML Dashboard)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    EDUCATIONAL_DISCLAIMER,
    FEATURE_SCHEMA,
    LOGO_PATH,
    NUMERIC_FEATURES,
    PALETTE,
    TARGET_COL,
    UCI_DATASET_ATTRIBUTION,
    UCI_DATASET_NAME,
)
from src.data_loader import inspect_dataset, load_heart_disease_data, load_raw_dataset
from src.eda import (
    get_missing_summary,
    get_numeric_summary,
    plot_age_vs_thalach,
    plot_categorical_vs_target,
    plot_correlation_heatmap,
    plot_numeric_distribution,
    plot_target_distribution,
)
from src.evaluation import (
    load_metrics_summary,
    plot_confusion_matrix_heatmap,
    plot_model_comparison_bar,
    plot_roc_curves,
)
from src.prediction import MODEL_REGISTRY, predict_heart_disease_risk

st.set_page_config(
    page_title="HEARTWISE | Cardiovascular Risk Analytics",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean medical-tech styling, typography, and card surfaces."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["text"]};
        }}
        .hw-card {{
            background-color: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }}
        .hw-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE["muted"]};
            margin-bottom: 0.3rem;
        }}
        .hw-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {PALETTE["navy"]};
            line-height: 1.2;
        }}
        .hw-kpi-sub {{
            font-size: 0.82rem;
            color: {PALETTE["teal"]};
            margin-top: 0.25rem;
            font-weight: 500;
        }}
        .hw-disclaimer {{
            background-color: #FEF3C7;
            border-left: 4px solid {PALETTE["amber"]};
            border-radius: 6px;
            padding: 0.85rem 1.1rem;
            color: #78350F;
            font-size: 0.9rem;
            margin-bottom: 1.2rem;
        }}
        .hw-section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {PALETTE["navy"]};
            margin-bottom: 0.6rem;
        }}
        .hw-badge-low {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            background-color: #D1FAE5;
            color: #065F46;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .hw-badge-moderate {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            background-color: #FEF3C7;
            color: #92400E;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .hw-badge-elevated {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            background-color: #FEE2E2;
            color: #991B1B;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def cached_load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load raw and processed datasets once per session."""
    df_raw = load_raw_dataset()
    df_clean = load_heart_disease_data()
    inspection = inspect_dataset(df_raw)
    return df_raw, df_clean, inspection


@st.cache_data
def cached_load_metrics() -> dict:
    """Load real computed evaluation metrics from JSON."""
    return load_metrics_summary()


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Render a clean medical-tech KPI card."""
    st.markdown(
        f"""
        <div class="hw-card">
            <div class="hw-kpi-label">{label}</div>
            <div class="hw-kpi-value">{value}</div>
            <div class="hw-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(df_clean: pd.DataFrame, metrics_summary: dict) -> None:
    """Page 1: Executive overview, dataset & model summary, and real KPIs."""
    st.title("HEARTWISE — Cardiovascular Risk Analytics")
    st.caption(
        "Educational Machine Learning System for Heart Disease Risk Estimation | "
        "Growfinix 1-Month ML Internship"
    )

    st.markdown(
        f'<div class="hw-disclaimer"><strong>Educational Notice:</strong> {EDUCATIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    models = metrics_summary["models"]
    lr_m = models["logistic_regression"]
    svm_m = models["svm_calibrated"]
    best_auc = max(lr_m["roc_auc"], svm_m["roc_auc"])
    best_auc_name = (
        lr_m["model_name"] if lr_m["roc_auc"] >= svm_m["roc_auc"] else svm_m["model_name"]
    )
    best_recall = max(lr_m["recall"], svm_m["recall"])
    best_recall_name = (
        lr_m["model_name"] if lr_m["recall"] >= svm_m["recall"] else svm_m["model_name"]
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Patient Records",
            f"{len(df_clean)}",
            f"{int(df_clean[TARGET_COL].sum())} positive ({df_clean[TARGET_COL].mean():.1%})",
        )
    with col2:
        render_kpi_card(
            "Clinical Features",
            f"{len(ALL_FEATURES)}",
            f"{len(NUMERIC_FEATURES)} numeric · {len(CATEGORICAL_FEATURES)} categorical",
        )
    with col3:
        render_kpi_card(
            "Best Test ROC-AUC",
            f"{best_auc:.1%}",
            best_auc_name,
        )
    with col4:
        render_kpi_card(
            "Best Test Recall",
            f"{best_recall:.1%}",
            best_recall_name,
        )

    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="hw-card">
                <div class="hw-section-title">Project Objective & Scope</div>
                <p>
                HEARTWISE demonstrates an end-to-end, leak-free supervised machine learning
                workflow on clinical cardiovascular records. It compares two distinct
                linear and kernel-based classifiers—<strong>Logistic Regression</strong> and
                <strong>Calibrated RBF-SVM</strong>—trained on the exact same stratified
                80/20 split with preprocessing fitted strictly on training data.
                </p>
                <p style="margin-bottom:0;">
                Use the sidebar to explore dataset distributions, inspect held-out test
                evaluation metrics, or test interactive risk estimation with schema validation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="hw-card">
                <div class="hw-section-title">Dataset & Pipeline Architecture</div>
                <ul>
                    <li><strong>Source:</strong> {UCI_DATASET_NAME}</li>
                    <li><strong>Split:</strong> {metrics_summary["dataset"]["train_rows"]} train / {metrics_summary["dataset"]["test_rows"]} test (stratified, seed=42)</li>
                    <li><strong>Preprocessing:</strong> Median/Mode <code>SimpleImputer</code> + <code>OneHotEncoder</code> + <code>StandardScaler</code></li>
                    <li><strong>Probability Calibration:</strong> 5-fold Platt scaling (sigmoid) for SVM</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.plotly_chart(plot_target_distribution(df_clean), use_container_width=True)


def render_data_exploration(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    inspection: dict,
) -> None:
    """Page 2: Schema, data quality, missingness, distributions, and correlations."""
    st.title("Data Exploration & Quality Audit")
    st.caption(f"Source: {UCI_DATASET_NAME} ({inspection['shape'][0]} rows × {inspection['shape'][1]} columns)")

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Dimensions", f"{inspection['shape'][0]} × {inspection['shape'][1]}", "Rows × Columns")
    with c2:
        render_kpi_card("Missing ('?')", f"{inspection['total_missing']}", "4 in ca · 2 in thal")
    with c3:
        render_kpi_card("Duplicate Rows", f"{inspection['duplicate_rows']}", "Exact row duplicates")

    with st.expander("Dataset Preview (First 5 Raw Records) & Schema Types", expanded=True):
        st.dataframe(inspection["head"], use_container_width=True)
        dtype_df = pd.DataFrame(
            {
                "Column": list(df_clean.columns),
                "Standardized Dtype": [str(df_clean[c].dtype) for c in df_clean.columns],
                "Role": [
                    "Target (Binarized)"
                    if c == TARGET_COL
                    else ("Numeric" if c in NUMERIC_FEATURES else "Categorical")
                    for c in df_clean.columns
                ],
            }
        )
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    st.subheader("Missing Values & Target Binarization Audit")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.dataframe(get_missing_summary(df_raw), use_container_width=True, hide_index=True)
        st.info(
            "Missing `'?'` placeholders are converted to `NaN` and imputed inside "
            "`sklearn` Pipelines fitted **only on the training split**—no records are silently dropped."
        )
    with col_b:
        raw_dist = pd.DataFrame(
            {
                "Original `num` Grade": list(inspection["raw_target_distribution"].keys()),
                "Patient Count": list(inspection["raw_target_distribution"].values()),
                "Binarized `target`": [
                    "0 (No Disease)" if k == "0" else "1 (Disease Present)"
                    for k in inspection["raw_target_distribution"].keys()
                ],
            }
        )
        st.dataframe(raw_dist, use_container_width=True, hide_index=True)

    st.subheader("Numerical & Categorical Feature Relationships")
    tab_num, tab_cat, tab_corr, tab_stats = st.tabs(
        ["Numerical Distributions", "Categorical Breakdown", "Correlation & Scatter", "Summary Statistics"]
    )

    with tab_num:
        selected_num = st.selectbox(
            "Select Numerical Feature",
            options=NUMERIC_FEATURES,
            format_func=lambda k: f"{FEATURE_SCHEMA[k]['label']} ({k})",
        )
        st.plotly_chart(plot_numeric_distribution(df_clean, selected_num), use_container_width=True)

    with tab_cat:
        selected_cat = st.selectbox(
            "Select Categorical Feature",
            options=CATEGORICAL_FEATURES,
            format_func=lambda k: f"{FEATURE_SCHEMA[k]['label']} ({k})",
        )
        st.plotly_chart(plot_categorical_vs_target(df_clean, selected_cat), use_container_width=True)

    with tab_corr:
        st.plotly_chart(plot_correlation_heatmap(df_clean), use_container_width=True)
        st.plotly_chart(plot_age_vs_thalach(df_clean), use_container_width=True)

    with tab_stats:
        st.dataframe(get_numeric_summary(df_clean), use_container_width=True)


def render_model_performance(metrics_summary: dict) -> None:
    """Page 3: Real held-out test metrics, confusion matrices, ROC, and clinical trade-offs."""
    st.title("Model Performance & Evaluation")
    ds = metrics_summary["dataset"]
    st.caption(
        f"Evaluated on identical held-out test split: {ds['test_rows']} patients "
        f"(80/20 stratified split, random_state={ds['random_state']})"
    )

    models = metrics_summary["models"]
    rows = []
    for m in models.values():
        rows.append(
            {
                "Model": m["model_name"],
                "Accuracy": f"{m['accuracy']:.2%}",
                "Precision": f"{m['precision']:.2%}",
                "Recall (Sensitivity)": f"{m['recall']:.2%}",
                "F1 Score": f"{m['f1_score']:.2%}",
                "ROC-AUC": f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col_bar, col_roc = st.columns(2)
    with col_bar:
        st.plotly_chart(plot_model_comparison_bar(models), use_container_width=True)
    with col_roc:
        st.plotly_chart(plot_roc_curves(models), use_container_width=True)

    st.subheader("Confusion Matrices (Test Set)")
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        lr_m = models["logistic_regression"]
        st.plotly_chart(
            plot_confusion_matrix_heatmap(lr_m["confusion_matrix"], lr_m["model_name"]),
            use_container_width=True,
        )
    with cm_col2:
        svm_m = models["svm_calibrated"]
        st.plotly_chart(
            plot_confusion_matrix_heatmap(svm_m["confusion_matrix"], svm_m["model_name"]),
            use_container_width=True,
        )

    st.markdown(
        """
        <div class="hw-card">
            <div class="hw-section-title">Why Accuracy Alone Is Insufficient in Healthcare Classification</div>
            <p>
            In cardiovascular risk screening, <strong>False Negatives (FN)</strong>—failing to flag a
            patient who actually has heart disease—carry a much higher clinical cost than
            <strong>False Positives (FP)</strong>, which lead to non-invasive follow-up testing.
            </p>
            <ul style="margin-bottom:0;">
                <li><strong>Recall (Sensitivity)</strong> measures how many true disease cases are caught (<code>TP / (TP + FN)</code>).</li>
                <li><strong>Precision</strong> measures how reliable a positive flag is (<code>TP / (TP + FP)</code>).</li>
                <li><strong>ROC-AUC</strong> evaluates ranking discrimination across all probability thresholds, independent of a single 0.50 cutoff.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_prediction() -> None:
    """Page 4: Schema-generated patient input form with validation and model selector."""
    st.title("Interactive Risk Prediction")
    st.markdown(
        f'<div class="hw-disclaimer"><strong>Educational Output — Not a Medical Diagnosis:</strong> {EDUCATIONAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    model_key = st.selectbox(
        "Select Prediction Pipeline",
        options=list(MODEL_REGISTRY.keys()),
        format_func=lambda k: MODEL_REGISTRY[k]["display_name"],
    )

    with st.form("heartwise_prediction_form"):
        st.subheader("Patient Clinical Parameters")
        inputs: dict = {}

        col1, col2, col3 = st.columns(3)
        groups = [
            (col1, "Demographics & Vitals", ["age", "sex", "trestbps", "chol", "fbs"]),
            (col2, "Symptoms & Resting ECG", ["cp", "restecg", "exang", "ca"]),
            (col3, "Exercise & Stress Test", ["thalach", "oldpeak", "slope", "thal"]),
        ]

        for col_obj, group_title, feature_list in groups:
            with col_obj:
                st.markdown(f"**{group_title}**")
                for feat in feature_list:
                    schema = FEATURE_SCHEMA[feat]
                    if schema["kind"] == "numeric":
                        unit = f" ({schema['unit']})" if schema.get("unit") else ""
                        if schema.get("dtype") == "int":
                            inputs[feat] = st.number_input(
                                f"{schema['label']}{unit}",
                                min_value=int(schema["min"]),
                                max_value=int(schema["max"]),
                                value=int(schema["default"]),
                                step=int(schema["step"]),
                                help=schema["description"],
                                key=f"input_{feat}",
                            )
                        else:
                            inputs[feat] = st.number_input(
                                f"{schema['label']}{unit}",
                                min_value=float(schema["min"]),
                                max_value=float(schema["max"]),
                                value=float(schema["default"]),
                                step=float(schema["step"]),
                                help=schema["description"],
                                key=f"input_{feat}",
                            )
                    else:
                        options = schema["options"]
                        codes = list(options.keys())
                        default_idx = codes.index(schema["default"])
                        inputs[feat] = st.selectbox(
                            schema["label"],
                            options=codes,
                            index=default_idx,
                            format_func=lambda c, opts=options: opts[c],
                            help=schema["description"],
                            key=f"input_{feat}",
                        )

        submitted = st.form_submit_button("Estimate Educational Risk", type="primary", use_container_width=True)

    if submitted:
        try:
            result = predict_heart_disease_risk(inputs, model_key=model_key)
        except (ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
            return

        badge_cls = {
            "Low": "hw-badge-low",
            "Moderate": "hw-badge-moderate",
            "Elevated": "hw-badge-elevated",
        }.get(result["risk_band"] or "Moderate", "hw-badge-moderate")

        prob_text = (
            f"{result['probability']:.1%}"
            if result["supports_probability"] and result["probability"] is not None
            else "Not supported by selected model"
        )

        st.markdown(
            f"""
            <div class="hw-card">
                <div class="hw-section-title">Prediction Result — {result['model_name']}</div>
                <p style="font-size:1.15rem; font-weight:700; color:{PALETTE['navy']}; margin-bottom:0.4rem;">
                    {result['label']} (Class {result['prediction']})
                </p>
                <p style="margin-bottom:0.5rem;">
                    <strong>Estimated Probability:</strong> {prob_text}
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <strong>Educational Risk Tier:</strong>
                    <span class="{badge_cls}">{result['risk_band']}</span>
                </p>
                <p style="font-size:0.86rem; color:{PALETTE['muted']}; margin-bottom:0;">
                    {result['disclaimer']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_about() -> None:
    """Page 5: Architecture, dataset attribution, methodology, limitations, and internship info."""
    st.title("About HEARTWISE")

    st.markdown(
        f"""
        <div class="hw-card">
            <div class="hw-section-title">Project Overview</div>
            <p>
            <strong>HEARTWISE</strong> (Heart Disease Risk Prediction System) is a production-structured
            educational machine learning project developed for the <strong>Growfinix 1-Month Machine
            Learning Internship</strong>. It demonstrates rigorous data auditing, leak-free
            preprocessing pipelines, calibrated model comparison, and interactive clinical-style analytics.
            </p>
        </div>

        <div class="hw-card">
            <div class="hw-section-title">Dataset Source & Methodology</div>
            <ul>
                <li><strong>Dataset:</strong> {UCI_DATASET_NAME} (303 records, 13 predictors, binarized target)</li>
                <li><strong>Citation:</strong> {UCI_DATASET_ATTRIBUTION}</li>
                <li><strong>Leak-Free Pipeline:</strong> Stratified 80/20 split (<code>random_state=42</code>); median/mode imputation, one-hot encoding, and <code>StandardScaler</code> fitted strictly on the 242-row training set.</li>
                <li><strong>Models:</strong> Logistic Regression (L2, L-BFGS) and RBF-kernel Support Vector Machine wrapped in 5-fold <code>CalibratedClassifierCV</code> (Platt scaling) for calibrated probability estimates.</li>
                <li><strong>Stack:</strong> Python 3.12, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib, Seaborn, Streamlit, Jupyter.</li>
            </ul>
        </div>

        <div class="hw-card">
            <div class="hw-section-title">Limitations & Medical Disclaimer</div>
            <ul>
                <li><strong>Small Historical Cohort:</strong> Trained on 303 patients collected in 1988 at the Cleveland Clinic Foundation; results may not generalize to diverse modern populations.</li>
                <li><strong>Binary Simplification:</strong> Angiographic severity grades 1–4 are collapsed into a single positive class.</li>
                <li><strong>Non-Diagnostic:</strong> {EDUCATIONAL_DISCLAIMER}</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=72)
        st.markdown("## HEARTWISE")
        st.caption("Cardiovascular Risk Analytics")
        page = st.radio(
            "Navigation",
            options=[
                "Dashboard",
                "Data Exploration",
                "Model Performance",
                "Risk Prediction",
                "About",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(
            "Educational ML Demo · Growfinix Internship\n\n"
            "Not a medical diagnostic tool."
        )

    df_raw, df_clean, inspection = cached_load_data()
    metrics_summary = cached_load_metrics()

    if page == "Dashboard":
        render_dashboard(df_clean, metrics_summary)
    elif page == "Data Exploration":
        render_data_exploration(df_raw, df_clean, inspection)
    elif page == "Model Performance":
        render_model_performance(metrics_summary)
    elif page == "Risk Prediction":
        render_risk_prediction()
    elif page == "About":
        render_about()


if __name__ == "__main__":
    main()

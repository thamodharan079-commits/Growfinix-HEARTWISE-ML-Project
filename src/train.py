"""Model training script for Logistic Regression and Calibrated SVM pipelines."""

from __future__ import annotations

from typing import Any

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from config import (
    LR_MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    SVM_MODEL_PATH,
    TEST_SIZE,
)
from src.data_loader import load_heart_disease_data
from src.evaluation import compute_model_metrics, save_metrics_summary
from src.preprocessing import build_preprocessor, get_train_test_split


def build_logistic_regression_pipeline() -> Pipeline:
    """Build an unfitted Logistic Regression pipeline with leak-free preprocessing."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_calibrated_svm_pipeline() -> Pipeline:
    """Build an unfitted Calibrated RBF-SVM pipeline with leak-free preprocessing."""
    base_svc = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=RANDOM_STATE,
    )
    calibrated_svc = CalibratedClassifierCV(
        estimator=base_svc,
        cv=5,
        method="sigmoid",
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", calibrated_svc),
        ]
    )


def train_and_evaluate() -> dict[str, Any]:
    """Train both models on the identical stratified split, evaluate, and save artifacts."""
    df = load_heart_disease_data()
    X_train, X_test, y_train, y_test = get_train_test_split(df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    lr_pipeline = build_logistic_regression_pipeline()
    lr_pipeline.fit(X_train, y_train)
    joblib.dump(lr_pipeline, LR_MODEL_PATH)

    svm_pipeline = build_calibrated_svm_pipeline()
    svm_pipeline.fit(X_train, y_train)
    joblib.dump(svm_pipeline, SVM_MODEL_PATH)

    lr_metrics = compute_model_metrics(
        "Logistic Regression", lr_pipeline, X_test, y_test
    )
    svm_metrics = compute_model_metrics(
        "Calibrated SVM (RBF)", svm_pipeline, X_test, y_test
    )

    summary: dict[str, Any] = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
        "models": {
            "logistic_regression": lr_metrics,
            "svm_calibrated": svm_metrics,
        },
    }
    save_metrics_summary(summary)
    return summary


if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== HEARTWISE Training & Evaluation Summary ===")
    print(
        f"Train rows: {results['dataset']['train_rows']} | "
        f"Test rows: {results['dataset']['test_rows']}"
    )
    for key, m in results["models"].items():
        print(
            f"\n[{m['model_name']}]\n"
            f"  Accuracy : {m['accuracy']:.4f}\n"
            f"  Precision: {m['precision']:.4f}\n"
            f"  Recall   : {m['recall']:.4f}\n"
            f"  F1 Score : {m['f1_score']:.4f}\n"
            f"  ROC-AUC  : {m['roc_auc']:.4f}"
        )

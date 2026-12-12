"""Schema-driven input validation and safe model inference for HEARTWISE."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from config import (
    ALL_FEATURES,
    EDUCATIONAL_DISCLAIMER,
    FEATURE_SCHEMA,
    LR_MODEL_PATH,
    SVM_MODEL_PATH,
)

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "display_name": "Logistic Regression",
        "path": LR_MODEL_PATH,
    },
    "svm_calibrated": {
        "display_name": "Calibrated SVM (RBF)",
        "path": SVM_MODEL_PATH,
    },
}


def load_model(model_key: str) -> Pipeline:
    """Load a saved full sklearn Pipeline by registry key."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model key '{model_key}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )

    model_path: Path = MODEL_REGISTRY[model_key]["path"]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def validate_patient_input(
    raw_inputs: dict[str, Any],
) -> tuple[dict[str, float], list[str]]:
    """Validate and coerce patient feature inputs against FEATURE_SCHEMA.

    Returns:
        Tuple of (validated_numeric_dict, error_messages).
    """
    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for feature in ALL_FEATURES:
        schema = FEATURE_SCHEMA[feature]
        label = schema["label"]

        if feature not in raw_inputs:
            errors.append(f"Missing required field: {label} ({feature}).")
            continue

        val = raw_inputs[feature]
        if val is None or (isinstance(val, str) and not val.strip()):
            errors.append(f"{label} cannot be empty.")
            continue

        try:
            num_val = float(val)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number (got {val!r}).")
            continue

        if math.isnan(num_val) or math.isinf(num_val):
            errors.append(f"{label} must be a finite number.")
            continue

        if schema["kind"] == "numeric":
            min_v = float(schema["min"])
            max_v = float(schema["max"])
            if num_val < min_v or num_val > max_v:
                unit = schema.get("unit", "")
                unit_str = f" {unit}" if unit else ""
                errors.append(
                    f"{label} must be between {min_v:g} and {max_v:g}{unit_str} "
                    f"(got {num_val:g})."
                )
                continue
            if schema.get("dtype") == "int" and not num_val.is_integer():
                errors.append(f"{label} must be a whole number (got {num_val:g}).")
                continue
        elif schema["kind"] == "categorical":
            valid_codes = set(schema["options"].keys())
            if num_val not in valid_codes:
                errors.append(
                    f"{label} has an invalid category code ({num_val:g}). "
                    f"Allowed codes: {sorted(valid_codes)}."
                )
                continue

        cleaned[feature] = num_val

    return cleaned, errors


def _classify_risk_band(prob: float) -> str:
    """Map predicted probability to an educational risk tier."""
    if prob < 0.35:
        return "Low"
    if prob < 0.65:
        return "Moderate"
    return "Elevated"


def predict_heart_disease_risk(
    raw_inputs: dict[str, Any],
    model_key: str = "logistic_regression",
) -> dict[str, Any]:
    """Validate inputs and run inference with the selected trained pipeline."""
    cleaned, errors = validate_patient_input(raw_inputs)
    if errors:
        raise ValueError("Invalid patient inputs:\n- " + "\n- ".join(errors))

    pipeline = load_model(model_key)
    input_df = pd.DataFrame([cleaned], columns=ALL_FEATURES)

    pred_class = int(pipeline.predict(input_df)[0])
    supports_proba = hasattr(pipeline, "predict_proba")
    probability: float | None = None
    risk_band: str | None = None

    if supports_proba:
        probability = float(pipeline.predict_proba(input_df)[0, 1])
        risk_band = _classify_risk_band(probability)

    return {
        "model_key": model_key,
        "model_name": MODEL_REGISTRY[model_key]["display_name"],
        "prediction": pred_class,
        "label": "Higher Heart Disease Risk" if pred_class == 1 else "Lower Heart Disease Risk",
        "supports_probability": supports_proba,
        "probability": probability,
        "risk_band": risk_band,
        "validated_inputs": cleaned,
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }

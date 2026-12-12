"""End-to-end verification tests for HEARTWISE."""

from __future__ import annotations

import unittest

from config import ALL_FEATURES, LR_MODEL_PATH, METRICS_SUMMARY_PATH, SVM_MODEL_PATH
from src.data_loader import inspect_dataset, load_heart_disease_data, load_raw_dataset
from src.evaluation import load_metrics_summary
from src.prediction import predict_heart_disease_risk, validate_patient_input
from src.preprocessing import get_train_test_split


class TestHeartwisePipeline(unittest.TestCase):
    def test_data_loading_and_inspection(self) -> None:
        df_raw = load_raw_dataset()
        info = inspect_dataset(df_raw)
        self.assertEqual(info["shape"], (303, 14))
        self.assertEqual(info["question_mark_counts"]["ca"], 4)
        self.assertEqual(info["question_mark_counts"]["thal"], 2)
        self.assertEqual(info["duplicate_rows"], 0)

        df_clean = load_heart_disease_data()
        self.assertEqual(df_clean.shape, (303, 14))
        self.assertEqual(set(df_clean["target"].unique()), {0, 1})

    def test_stratified_split(self) -> None:
        df = load_heart_disease_data()
        X_train, X_test, y_train, y_test = get_train_test_split(df)
        self.assertEqual(len(X_train), 242)
        self.assertEqual(len(X_test), 61)
        self.assertEqual(list(X_train.columns), ALL_FEATURES)
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=2)

    def test_saved_models_and_metrics(self) -> None:
        self.assertTrue(LR_MODEL_PATH.exists())
        self.assertTrue(SVM_MODEL_PATH.exists())
        self.assertTrue(METRICS_SUMMARY_PATH.exists())

        summary = load_metrics_summary()
        for key in ("logistic_regression", "svm_calibrated"):
            m = summary["models"][key]
            self.assertGreater(m["accuracy"], 0.70)
            self.assertGreater(m["roc_auc"], 0.80)
            self.assertEqual(len(m["confusion_matrix"]), 2)

    def test_valid_predictions(self) -> None:
        sample = {
            "age": 54,
            "sex": 1.0,
            "cp": 4.0,
            "trestbps": 130.0,
            "chol": 240.0,
            "fbs": 0.0,
            "restecg": 0.0,
            "thalach": 150.0,
            "exang": 0.0,
            "oldpeak": 1.0,
            "slope": 2.0,
            "ca": 0,
            "thal": 3.0,
        }
        for model_key in ("logistic_regression", "svm_calibrated"):
            res = predict_heart_disease_risk(sample, model_key=model_key)
            self.assertIn(res["prediction"], (0, 1))
            self.assertTrue(res["supports_probability"])
            self.assertGreaterEqual(res["probability"], 0.0)
            self.assertLessEqual(res["probability"], 1.0)
            self.assertIn(res["risk_band"], ("Low", "Moderate", "Elevated"))

    def test_invalid_inputs_rejected(self) -> None:
        base = {
            "age": 54,
            "sex": 1.0,
            "cp": 4.0,
            "trestbps": 130.0,
            "chol": 240.0,
            "fbs": 0.0,
            "restecg": 0.0,
            "thalach": 150.0,
            "exang": 0.0,
            "oldpeak": 1.0,
            "slope": 2.0,
            "ca": 0,
            "thal": 3.0,
        }

        # Out-of-range age
        bad_age = {**base, "age": 5}
        _, errs = validate_patient_input(bad_age)
        self.assertTrue(any("Age" in e for e in errs))
        with self.assertRaises(ValueError):
            predict_heart_disease_risk(bad_age)

        # Invalid category code
        bad_cp = {**base, "cp": 99.0}
        _, errs = validate_patient_input(bad_cp)
        self.assertTrue(any("Chest Pain Type" in e for e in errs))

        # Missing field & NaN
        missing = dict(base)
        del missing["chol"]
        missing["oldpeak"] = float("nan")
        _, errs = validate_patient_input(missing)
        self.assertEqual(len(errs), 2)


if __name__ == "__main__":
    unittest.main()

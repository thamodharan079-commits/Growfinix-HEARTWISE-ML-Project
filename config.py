"""Central configuration, schema definitions, paths, and UI constants for HEARTWISE."""

from pathlib import Path

# Project root resolved dynamically so all paths remain relative and portable
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
ASSETS_DIR: Path = BASE_DIR / "assets"
SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"
NOTEBOOKS_DIR: Path = BASE_DIR / "notebooks"

RAW_DATA_PATH: Path = DATA_DIR / "raw_heart_disease.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "heart_disease.csv"

LR_MODEL_PATH: Path = MODELS_DIR / "logistic_regression.pkl"
SVM_MODEL_PATH: Path = MODELS_DIR / "svm_model.pkl"
METRICS_SUMMARY_PATH: Path = MODELS_DIR / "metrics_summary.json"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"

# UCI Machine Learning Repository - Heart Disease (Cleveland)
UCI_CLEVELAND_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
UCI_DATASET_NAME: str = "UCI Heart Disease Dataset (Cleveland)"
UCI_DATASET_ATTRIBUTION: str = (
    "Detrano, R. et al. (1989). International application of a new probability "
    "algorithm for the diagnosis of coronary artery disease. UCI Machine Learning Repository."
)

RAW_COLUMNS: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

TARGET_COL: str = "target"
NUMERIC_FEATURES: list[str] = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_FEATURES: list[str] = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Reproducibility & Split Settings
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

# Feature Schema used for EDA labels, validation bounds, and Streamlit form generation
FEATURE_SCHEMA: dict[str, dict] = {
    "age": {
        "label": "Age",
        "description": "Patient age in years",
        "kind": "numeric",
        "dtype": "int",
        "min": 18,
        "max": 100,
        "default": 54,
        "step": 1,
        "unit": "years",
    },
    "sex": {
        "label": "Biological Sex",
        "description": "Patient biological sex",
        "kind": "categorical",
        "options": {1.0: "Male", 0.0: "Female"},
        "default": 1.0,
    },
    "cp": {
        "label": "Chest Pain Type",
        "description": "Type of chest pain experienced",
        "kind": "categorical",
        "options": {
            1.0: "Typical Angina",
            2.0: "Atypical Angina",
            3.0: "Non-anginal Pain",
            4.0: "Asymptomatic",
        },
        "default": 4.0,
    },
    "trestbps": {
        "label": "Resting Blood Pressure",
        "description": "Resting systolic blood pressure on admission",
        "kind": "numeric",
        "dtype": "float",
        "min": 70.0,
        "max": 240.0,
        "default": 130.0,
        "step": 1.0,
        "unit": "mm Hg",
    },
    "chol": {
        "label": "Serum Cholesterol",
        "description": "Total serum cholesterol level",
        "kind": "numeric",
        "dtype": "float",
        "min": 100.0,
        "max": 600.0,
        "default": 240.0,
        "step": 1.0,
        "unit": "mg/dl",
    },
    "fbs": {
        "label": "Fasting Blood Sugar > 120 mg/dl",
        "description": "Whether fasting blood sugar exceeds 120 mg/dl",
        "kind": "categorical",
        "options": {0.0: "False (<= 120 mg/dl)", 1.0: "True (> 120 mg/dl)"},
        "default": 0.0,
    },
    "restecg": {
        "label": "Resting ECG Results",
        "description": "Resting electrocardiographic measurement",
        "kind": "categorical",
        "options": {
            0.0: "Normal",
            1.0: "ST-T Wave Abnormality",
            2.0: "Left Ventricular Hypertrophy",
        },
        "default": 0.0,
    },
    "thalach": {
        "label": "Max Heart Rate Achieved",
        "description": "Maximum heart rate achieved during exercise test",
        "kind": "numeric",
        "dtype": "float",
        "min": 60.0,
        "max": 220.0,
        "default": 150.0,
        "step": 1.0,
        "unit": "bpm",
    },
    "exang": {
        "label": "Exercise-Induced Angina",
        "description": "Angina triggered by physical exercise",
        "kind": "categorical",
        "options": {0.0: "No", 1.0: "Yes"},
        "default": 0.0,
    },
    "oldpeak": {
        "label": "ST Depression (Oldpeak)",
        "description": "ST depression induced by exercise relative to rest",
        "kind": "numeric",
        "dtype": "float",
        "min": 0.0,
        "max": 7.0,
        "default": 1.0,
        "step": 0.1,
        "unit": "mm",
    },
    "slope": {
        "label": "Peak Exercise ST Slope",
        "description": "Slope of the peak exercise ST segment",
        "kind": "categorical",
        "options": {
            1.0: "Upsloping",
            2.0: "Flat",
            3.0: "Downsloping",
        },
        "default": 2.0,
    },
    "ca": {
        "label": "Major Vessels Colored (Fluoroscopy)",
        "description": "Number of major vessels (0-3) colored by fluoroscopy",
        "kind": "numeric",
        "dtype": "int",
        "min": 0,
        "max": 3,
        "default": 0,
        "step": 1,
        "unit": "vessels",
    },
    "thal": {
        "label": "Thalassemia Stress Test",
        "description": "Thallium stress test blood flow result",
        "kind": "categorical",
        "options": {
            3.0: "Normal",
            6.0: "Fixed Defect",
            7.0: "Reversible Defect",
        },
        "default": 3.0,
    },
}

# Medical-Tech UI Palette
PALETTE: dict[str, str] = {
    "navy": "#0F2942",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "crimson": "#DC2626",
    "amber": "#D97706",
    "emerald": "#059669",
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
}

EDUCATIONAL_DISCLAIMER: str = (
    "HEARTWISE is an educational machine learning demonstration built for the "
    "Growfinix 1-Month Machine Learning Internship. Risk estimates are statistical "
    "outputs trained on historical UCI Cleveland data and NEVER constitute medical "
    "advice or replace professional clinical evaluation."
)

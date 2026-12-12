# HEARTWISE — Heart Disease Risk Prediction System

**HEARTWISE** is a production-structured, educational machine learning system built for the **Growfinix 1-Month Machine Learning Internship**. It demonstrates an end-to-end supervised ML workflow—data acquisition, quality auditing, exploratory data analysis, leak-free `scikit-learn` pipelines, calibrated model comparison, unit testing, and an interactive Streamlit analytics dashboard—on clinical cardiovascular data.

> **Medical Disclaimer:** HEARTWISE is strictly an **educational ML demonstration**. Predicted risk scores are statistical estimates derived from a historical dataset and **never** constitute medical advice, diagnosis, or a substitute for professional clinical evaluation.

---

## Problem Statement & Objectives

Cardiovascular disease remains a leading global health burden, and early risk stratification is an active area of clinical data science. The objective of HEARTWISE is to build a transparent, reproducible, and leak-free binary classification system that:

1. Audits and standardizes real-world clinical data (including `'?'` missing-value placeholders and multiclass target binarization).
2. Prevents data leakage by fitting all imputation, encoding, and scaling steps strictly on the training split inside `sklearn` `Pipeline` objects.
3. Trains and compares two distinct model families—**Logistic Regression** and **Calibrated RBF-SVM**—on the exact same stratified 80/20 split (`random_state=42`).
4. Evaluates models beyond raw accuracy using **Precision, Recall (Sensitivity), F1 Score, Confusion Matrices, and ROC-AUC**.
5. Exposes the workflow through a clean, 5-page **Streamlit** medical-tech dashboard with schema-driven input validation.

---

## Tech Stack

- **Language:** Python 3.12
- **Data & ML:** Pandas, NumPy, Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `LogisticRegression`, `SVC`, `CalibratedClassifierCV`), Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Application:** Streamlit
- **Notebooks & Testing:** Jupyter (`nbformat`, `nbclient`), `unittest`

---

## Dataset Source & Description

- **Source:** [UCI Machine Learning Repository — Heart Disease Dataset (Cleveland subset)](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data)
- **Citation:** Detrano, R. et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.*
- **Dimensions:** `303` rows × `14` columns (`13` clinical/demographic predictors + target).
- **Data Quality Audit:**
  - Missing `'?'` placeholders: `4` in `ca` (major vessels colored by fluoroscopy), `2` in `thal` (thalassemia stress test).
  - Exact duplicate rows: `0`.
  - Records are **not** silently dropped; `'?'` is converted to `NaN` and imputed inside the training-only `sklearn` pipeline.
- **Target Binarization:**
  - Original `num` grades: `0` (164 patients), `1` (55), `2` (36), `3` (35), `4` (13).
  - Binarized `target`: `0` = No Disease (`164`, 54.1%), `1` (`num > 0`) = Disease Present (`139`, 45.9%).

---

## Project Architecture

```text
HEARTWISE/
├── .streamlit/
│   └── config.toml                # Light medical-tech Streamlit theme
├── assets/
│   └── logo.png                   # Minimalist HEARTWISE ECG emblem
├── data/
│   ├── raw_heart_disease.csv      # Raw UCI Cleveland CSV with headers
│   └── heart_disease.csv          # Schema-standardized dataset (binarized target)
├── models/
│   ├── logistic_regression.pkl    # Fitted LR Pipeline (preprocessor + classifier)
│   ├── svm_model.pkl              # Fitted Calibrated RBF-SVM Pipeline
│   └── metrics_summary.json       # Held-out test metrics, CM, and ROC curve data
├── notebooks/
│   └── exploratory_analysis.ipynb # Executed EDA & baseline modeling notebook
├── screenshots/                   # Verification & evaluation visuals
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Download, inspection, schema standardization
│   ├── preprocessing.py           # Stratified split & unfitted ColumnTransformer
│   ├── eda.py                     # Missingness summaries & Plotly EDA figures
│   ├── train.py                   # Train LR & Calibrated SVM, save pipelines & JSON
│   ├── evaluation.py              # Metrics, confusion matrices, ROC & bar charts
│   └── prediction.py              # Schema-driven validation & safe inference
├── tests/
│   └── test_heartwise.py          # End-to-end & invalid-input unit tests
├── app.py                         # 5-page Streamlit dashboard
├── config.py                      # Central paths, schema, bounds, seed, UI palette
├── requirements.txt               # Pinned dependencies
└── README.md
```

---

## Preprocessing & Algorithms

1. **Stratified Split:** `80%` train (`242` rows) / `20%` test (`61` rows) with `random_state=42`.
2. **Leak-Free `ColumnTransformer`:**
   - **Numerical features** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`): `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical features** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` → `StandardScaler()`
3. **Models Trained on Identical Split:**
   - **Logistic Regression:** `LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)`
   - **Calibrated SVM (RBF):** `CalibratedClassifierCV(estimator=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42), cv=5, method="sigmoid")` — Platt scaling provides calibrated `predict_proba()` outputs without touching test data.

---

## Evaluation Results (Held-Out Test Set, N = 61)

| Model | Accuracy | Precision | Recall (Sensitivity) | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **83.61%** | **80.00%** | **85.71%** | **82.76%** | **0.9394** |
| **Calibrated SVM (RBF)** | 78.69% | 77.78% | 75.00% | 76.36% | 0.9156 |

### Why Accuracy Alone Is Insufficient in Healthcare Classification
In clinical risk screening, **False Negatives** (failing to flag a patient who has heart disease) carry far higher risk than **False Positives** (flagging a patient for non-invasive follow-up). Reporting only accuracy obscures this asymmetry; evaluating **Recall**, **Precision**, **F1 Score**, and **ROC-AUC** ensures the model's sensitivity and threshold-independent ranking quality are transparent.

---

## Visuals & Screenshots

| Feature Correlation Matrix | ROC Curve Comparison |
| :---: | :---: |
| ![Correlation Heatmap](screenshots/correlation_heatmap.png) | ![ROC Curves](screenshots/roc_curves.png) |

| Confusion Matrices (Test Set) | Streamlit Dashboard (About Page) |
| :---: | :---: |
| ![Confusion Matrices](screenshots/confusion_matrices.png) | ![HEARTWISE App](screenshots/app_about_page.png) |

---

## Installation & How to Run

```powershell
# 1. Create and activate a Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. (Optional) Re-download data & retrain both models from scratch
python -m src.train

# 4. Run the unit test suite
python -m unittest discover -s tests -v

# 5. Launch the HEARTWISE Streamlit dashboard
streamlit run app.py
```

---

## Limitations & Disclaimer

- **Cohort Size & Era:** The UCI Cleveland dataset contains 303 patients from 1988; it is too small and dated for clinical deployment.
- **Binary Simplification:** Original angiographic severity grades `1`–`4` are collapsed into a single positive class (`1`).
- **Educational Use Only:** Always consult a qualified healthcare professional for cardiovascular assessment or medical decisions.

---

## Internship Information

Developed as a capstone deliverable for the **Growfinix 1-Month Machine Learning Internship**.

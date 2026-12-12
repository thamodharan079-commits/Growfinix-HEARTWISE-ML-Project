"""Dataset acquisition, schema standardization, and data quality inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import (
    ALL_FEATURES,
    DATA_DIR,
    PROCESSED_DATA_PATH,
    RAW_COLUMNS,
    RAW_DATA_PATH,
    TARGET_COL,
    UCI_CLEVELAND_URL,
)


def download_uci_dataset(force: bool = False, timeout: int = 30) -> Path:
    """Download the UCI Cleveland Heart Disease dataset and save with column headers.

    Args:
        force: If True, re-download even when the raw CSV already exists.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the saved raw CSV file.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists() and not force:
        return RAW_DATA_PATH

    try:
        response = requests.get(UCI_CLEVELAND_URL, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to download UCI Heart Disease dataset from {UCI_CLEVELAND_URL}: {exc}"
        ) from exc

    lines = [line.strip() for line in response.text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Downloaded UCI dataset response is empty.")

    header = ",".join(RAW_COLUMNS)
    RAW_DATA_PATH.write_text(header + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return RAW_DATA_PATH


def load_raw_dataset(download_if_missing: bool = True) -> pd.DataFrame:
    """Load the raw UCI Cleveland CSV preserving '?' placeholders for inspection."""
    if not RAW_DATA_PATH.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Raw dataset not found at {RAW_DATA_PATH}")
        download_uci_dataset()

    return pd.read_csv(RAW_DATA_PATH, dtype=str)


def inspect_dataset(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Compute dimensions, dtypes, '?' placeholders, NaNs, duplicates, and target counts."""
    question_marks = {
        col: int((df_raw[col].astype(str).str.strip() == "?").sum())
        for col in df_raw.columns
    }
    nan_counts = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}
    total_missing = {
        col: question_marks[col] + nan_counts[col] for col in df_raw.columns
    }

    target_dist: dict[str, int] = {}
    if "num" in df_raw.columns:
        target_dist = {
            str(k): int(v)
            for k, v in df_raw["num"].value_counts(dropna=False).sort_index().items()
        }

    return {
        "shape": df_raw.shape,
        "columns": list(df_raw.columns),
        "dtypes": {col: str(dtype) for col, dtype in df_raw.dtypes.items()},
        "head": df_raw.head(5),
        "question_mark_counts": question_marks,
        "nan_counts": nan_counts,
        "total_missing_per_col": total_missing,
        "total_missing": int(sum(total_missing.values())),
        "duplicate_rows": int(df_raw.duplicated().sum()),
        "raw_target_distribution": target_dist,
    }


def prepare_clean_schema_dataset(
    df_raw: pd.DataFrame | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Standardize dtypes, convert '?' to NaN, and binarize the target column.

    Note: Missing values are intentionally preserved as NaN here so that
    imputation is fitted strictly on the training split inside sklearn Pipelines.
    """
    if df_raw is None:
        df_raw = load_raw_dataset()

    df = df_raw.copy()
    df = df.replace("?", np.nan)

    for col in ALL_FEATURES + ["num"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "num" in df.columns:
        df[TARGET_COL] = (df["num"] > 0).astype(int)
        df = df.drop(columns=["num"])

    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_DATA_PATH, index=False)

    return df


def load_heart_disease_data() -> pd.DataFrame:
    """Load the schema-standardized dataset, creating it from raw if needed."""
    if PROCESSED_DATA_PATH.exists():
        return pd.read_csv(PROCESSED_DATA_PATH)
    return prepare_clean_schema_dataset(save=True)

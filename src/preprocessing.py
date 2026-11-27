"""Preprocessing pipeline, train/test splitting, and input validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    load_cleaned_dataset,
)

NUMERIC_FEATURES: List[str] = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY_FEATURES: List[str] = ["sex", "fbs", "exang"]
CATEGORICAL_FEATURES: List[str] = ["cp", "restecg", "slope", "thal"]

CATEGORICAL_VALUES: List[List[float]] = [
    [1.0, 2.0, 3.0, 4.0],  # cp
    [0.0, 1.0, 2.0],       # restecg
    [1.0, 2.0, 3.0],       # slope
    [3.0, 6.0, 7.0],       # thal
]

ENCODED_FEATURE_LABELS: Dict[str, str] = {
    "age": "Age (years)",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dl)",
    "thalach": "Max Heart Rate (bpm)",
    "oldpeak": "ST Depression (Oldpeak)",
    "ca": "Major Vessels Colored (ca)",
    "sex": "Sex (1 = Male, 0 = Female)",
    "fbs": "Fasting Blood Sugar > 120 mg/dl",
    "exang": "Exercise-Induced Angina",
    "cp_1.0": "Chest Pain: Typical Angina",
    "cp_2.0": "Chest Pain: Atypical Angina",
    "cp_3.0": "Chest Pain: Non-anginal Pain",
    "cp_4.0": "Chest Pain: Asymptomatic",
    "restecg_0.0": "Resting ECG: Normal",
    "restecg_1.0": "Resting ECG: ST-T Abnormality",
    "restecg_2.0": "Resting ECG: LV Hypertrophy",
    "slope_1.0": "ST Slope: Upsloping",
    "slope_2.0": "ST Slope: Flat",
    "slope_3.0": "ST Slope: Downsloping",
    "thal_3.0": "Thalassemia: Normal",
    "thal_6.0": "Thalassemia: Fixed Defect",
    "thal_7.0": "Thalassemia: Reversible Defect",
}


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate the 13 clinical features (X) and binary target (y)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype("int64").copy()
    return X, y


def create_stratified_splits(
    df: pd.DataFrame | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
    save_splits: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified 80:20 train-test splitting and optionally persist split CSVs."""
    if df is None:
        df = load_cleaned_dataset()

    X, y = split_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    if save_splits:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_df = X_train.copy()
        train_df[TARGET_COLUMN] = y_train
        test_df = X_test.copy()
        test_df[TARGET_COLUMN] = y_test
        train_df.to_csv(PROCESSED_DATA_DIR / "train_split.csv", index=False)
        test_df.to_csv(PROCESSED_DATA_DIR / "test_split.csv", index=False)

    return X_train, X_test, y_train, y_test


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numerical, binary, and categorical features."""
    numeric_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=CATEGORICAL_VALUES,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_readable_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return human-readable feature names corresponding to transformed columns."""
    raw_names = list(preprocessor.get_feature_names_out())
    return [ENCODED_FEATURE_LABELS.get(name, name) for name in raw_names]


def validate_patient_input(raw_inputs: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    """Validate user inputs against Cleveland dataset schema and bounds.

    Returns a single-row DataFrame matching training feature columns and dtypes,
    along with a list of validation error messages (empty if valid).
    """
    errors: List[str] = []
    cleaned: Dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        meta = FEATURE_METADATA[col]
        if col not in raw_inputs or raw_inputs[col] is None:
            errors.append(f"Missing required field: {meta['label']} ({col}).")
            continue

        try:
            val = float(raw_inputs[col])
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for {meta['label']} ({col}).")
            continue

        if np.isnan(val) or np.isinf(val):
            errors.append(f"Invalid non-finite value for {meta['label']} ({col}).")
            continue

        if meta["kind"] == "numerical":
            if val < meta["min"] or val > meta["max"]:
                errors.append(
                    f"{meta['label']} must be between {meta['min']} and {meta['max']} {meta['unit']}."
                )
        elif "choices" in meta:
            valid_choices = set(meta["choices"].keys())
            if val not in valid_choices:
                errors.append(
                    f"{meta['label']} ({col}) must be one of {sorted(valid_choices)}."
                )

        cleaned[col] = val

    if errors:
        return pd.DataFrame(), errors

    df_input = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS).astype("float64")
    return df_input, []

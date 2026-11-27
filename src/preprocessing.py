"""Preprocessing pipeline, stratified train/test splitting, and clinical input validation."""

from __future__ import annotations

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

NUMERIC_FEATURES: List[str] = ["age_years", "height", "weight", "ap_hi", "ap_lo"]
BINARY_FEATURES: List[str] = ["gender", "smoke", "alco", "active"]
CATEGORICAL_FEATURES: List[str] = ["cholesterol", "gluc"]

CATEGORICAL_VALUES: List[List[float]] = [
    [1.0, 2.0, 3.0],  # cholesterol
    [1.0, 2.0, 3.0],  # gluc
]

ENCODED_FEATURE_LABELS: Dict[str, str] = {
    "age_years": "Age (years)",
    "height": "Height (cm)",
    "weight": "Weight (kg)",
    "ap_hi": "Systolic BP (mm Hg)",
    "ap_lo": "Diastolic BP (mm Hg)",
    "gender": "Gender (Male = 1, Female = 0)",
    "smoke": "Smoking Status (Yes = 1)",
    "alco": "Alcohol Intake (Yes = 1)",
    "active": "Physical Activity (Active = 1)",
    "cholesterol_1.0": "Cholesterol: Normal",
    "cholesterol_2.0": "Cholesterol: Above Normal",
    "cholesterol_3.0": "Cholesterol: Well Above Normal",
    "gluc_1.0": "Glucose: Normal",
    "gluc_2.0": "Glucose: Above Normal",
    "gluc_3.0": "Glucose: Well Above Normal",
}


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate the 11 clinical features (X) and binary cardiovascular target (y)."""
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
            (
                "encoder",
                OneHotEncoder(
                    categories=[[1.0, 2.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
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
    cleaned_names: List[str] = []
    for name in raw_names:
        # OneHotEncoder with drop='if_binary' may output e.g. gender_2.0 or smoke_1.0
        base = name.split("_")[0] if "_" in name and name not in ENCODED_FEATURE_LABELS else name
        if name in ENCODED_FEATURE_LABELS:
            cleaned_names.append(ENCODED_FEATURE_LABELS[name])
        elif base in ENCODED_FEATURE_LABELS:
            cleaned_names.append(ENCODED_FEATURE_LABELS[base])
        else:
            cleaned_names.append(name)
    return cleaned_names


def validate_patient_input(raw_inputs: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    """Validate user inputs against Kaggle Cardiovascular schema and clinical bounds."""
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

    if not errors and cleaned["ap_lo"] >= cleaned["ap_hi"]:
        errors.append("Diastolic Blood Pressure (ap_lo) must be strictly lower than Systolic Blood Pressure (ap_hi).")

    if errors:
        return pd.DataFrame(), errors

    df_input = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS).astype("float64")
    return df_input, []

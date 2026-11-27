"""Data loading, schema metadata, and raw inspection for the Kaggle Cardiovascular Disease dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import urllib.request

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_FILE = RAW_DATA_DIR / "cardio_train.csv"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "cardio_cleaned.csv"

KAGGLE_CARDIO_MIRROR_URL = (
    "https://raw.githubusercontent.com/caravanuden/cardio/master/cardio_train.csv"
)

RAW_COLUMNS = [
    "id",
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "cardio",
]

FEATURE_COLUMNS = [
    "age_years",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
]

RAW_TARGET_COLUMN = "cardio"
TARGET_COLUMN = "target"

FEATURE_METADATA: Dict[str, Dict[str, Any]] = {
    "age_years": {
        "label": "Age",
        "unit": "years",
        "kind": "numerical",
        "description": "Patient age converted from days (age / 365.25) to years.",
        "min": 18.0,
        "max": 100.0,
        "default": 53.0,
        "step": 1.0,
    },
    "gender": {
        "label": "Gender",
        "unit": "binary",
        "kind": "binary",
        "description": "Biological sex (1 = Female, 2 = Male in Kaggle Cardiovascular schema).",
        "choices": {1.0: "Female (1)", 2.0: "Male (2)"},
        "default": 1.0,
    },
    "height": {
        "label": "Height",
        "unit": "cm",
        "kind": "numerical",
        "description": "Patient standing height in centimeters (valid range: 120–220 cm).",
        "min": 120.0,
        "max": 220.0,
        "default": 165.0,
        "step": 1.0,
    },
    "weight": {
        "label": "Weight",
        "unit": "kg",
        "kind": "numerical",
        "description": "Patient body weight in kilograms (valid range: 30–200 kg).",
        "min": 30.0,
        "max": 200.0,
        "default": 72.0,
        "step": 0.5,
    },
    "ap_hi": {
        "label": "Systolic Blood Pressure",
        "unit": "mm Hg",
        "kind": "numerical",
        "description": "Systolic blood pressure measurement at medical examination (60–250 mm Hg).",
        "min": 60.0,
        "max": 250.0,
        "default": 120.0,
        "step": 1.0,
    },
    "ap_lo": {
        "label": "Diastolic Blood Pressure",
        "unit": "mm Hg",
        "kind": "numerical",
        "description": "Diastolic blood pressure measurement (30–180 mm Hg; must be < systolic BP).",
        "min": 30.0,
        "max": 180.0,
        "default": 80.0,
        "step": 1.0,
    },
    "cholesterol": {
        "label": "Cholesterol Level",
        "unit": "category",
        "kind": "categorical",
        "description": "Serum cholesterol tier (1 = Normal, 2 = Above Normal, 3 = Well Above Normal).",
        "choices": {
            1.0: "Normal (1)",
            2.0: "Above Normal (2)",
            3.0: "Well Above Normal (3)",
        },
        "default": 1.0,
    },
    "gluc": {
        "label": "Glucose Level",
        "unit": "category",
        "kind": "categorical",
        "description": "Blood glucose tier (1 = Normal, 2 = Above Normal, 3 = Well Above Normal).",
        "choices": {
            1.0: "Normal (1)",
            2.0: "Above Normal (2)",
            3.0: "Well Above Normal (3)",
        },
        "default": 1.0,
    },
    "smoke": {
        "label": "Smoking Status",
        "unit": "binary",
        "kind": "binary",
        "description": "Whether the patient smokes tobacco (0 = No, 1 = Yes).",
        "choices": {0.0: "Non-Smoker (0)", 1.0: "Smoker (1)"},
        "default": 0.0,
    },
    "alco": {
        "label": "Alcohol Intake",
        "unit": "binary",
        "kind": "binary",
        "description": "Whether the patient consumes alcohol regularly (0 = No, 1 = Yes).",
        "choices": {0.0: "No (0)", 1.0: "Yes (1)"},
        "default": 0.0,
    },
    "active": {
        "label": "Physical Activity",
        "unit": "binary",
        "kind": "binary",
        "description": "Whether the patient engages in regular physical activity (0 = No, 1 = Yes).",
        "choices": {1.0: "Active (1)", 0.0: "Inactive (0)"},
        "default": 1.0,
    },
}


def ensure_raw_dataset(raw_path: Path = RAW_DATA_FILE) -> Path:
    """Ensure the Kaggle Cardiovascular Disease dataset exists locally; download if missing."""
    raw_path = Path(raw_path)
    if raw_path.exists() and raw_path.stat().st_size > 0:
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(KAGGLE_CARDIO_MIRROR_URL, raw_path)
    return raw_path


def load_raw_dataset(raw_path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the untouched Kaggle cardio_train.csv file."""
    path = ensure_raw_dataset(raw_path)
    return pd.read_csv(path, sep=";")


def inspect_raw_dataset(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Summarize raw dimensions, dtypes, missing values, duplicates, and BP/body outliers."""
    missing_counts = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}
    raw_target_counts = df_raw[RAW_TARGET_COLUMN].value_counts().sort_index().to_dict()
    duplicate_count = int(df_raw.drop(columns=["id"]).duplicated().sum())
    bp_outliers = int(
        (
            (df_raw["ap_hi"] < 60)
            | (df_raw["ap_hi"] > 250)
            | (df_raw["ap_lo"] < 30)
            | (df_raw["ap_lo"] > 180)
            | (df_raw["ap_lo"] >= df_raw["ap_hi"])
        ).sum()
    )
    body_outliers = int(
        (
            (df_raw["height"] < 120)
            | (df_raw["height"] > 220)
            | (df_raw["weight"] < 30)
            | (df_raw["weight"] > 200)
        ).sum()
    )
    return {
        "rows": int(df_raw.shape[0]),
        "columns": int(df_raw.shape[1]),
        "column_names": list(df_raw.columns),
        "raw_dtypes": {col: str(dtype) for col, dtype in df_raw.dtypes.items()},
        "missing_values": missing_counts,
        "total_missing_values": int(sum(missing_counts.values())),
        "duplicate_rows_excl_id": duplicate_count,
        "bp_outliers": bp_outliers,
        "body_outliers": body_outliers,
        "raw_target_counts": {int(k): int(v) for k, v in raw_target_counts.items()},
    }


def prepare_cleaned_dataset(
    raw_path: Path = RAW_DATA_FILE,
    save_path: Path = CLEANED_DATA_FILE,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert age from days to years, drop duplicates & implausible clinical outliers, and save CSV."""
    df_raw = load_raw_dataset(raw_path)
    inspection = inspect_raw_dataset(df_raw)

    df = df_raw.drop(columns=["id"]).drop_duplicates().copy()
    df = df[
        df["ap_hi"].between(60, 250)
        & df["ap_lo"].between(30, 180)
        & (df["ap_hi"] > df["ap_lo"])
        & df["height"].between(120, 220)
        & df["weight"].between(30, 200)
    ].copy()

    df["age_years"] = (df["age"] / 365.25).round(1)
    df[TARGET_COLUMN] = df[RAW_TARGET_COLUMN].astype("int64")

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    ordered_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    df = df[ordered_cols].reset_index(drop=True)

    inspection["cleaned_rows"] = int(df.shape[0])
    inspection["cleaned_columns"] = int(df.shape[1])
    inspection["removed_outliers_and_dups"] = int(inspection["rows"] - df.shape[0])
    inspection["cleaned_target_counts"] = {
        int(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()
    }

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df, inspection


def load_cleaned_dataset(cleaned_path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    """Load the cleaned Kaggle Cardiovascular dataset, generating it from raw if needed."""
    cleaned_path = Path(cleaned_path)
    if not cleaned_path.exists():
        df, _ = prepare_cleaned_dataset(save_path=cleaned_path)
        return df
    return pd.read_csv(cleaned_path)

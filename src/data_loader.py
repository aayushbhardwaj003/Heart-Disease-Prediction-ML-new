"""Data loading, schema metadata, and raw inspection for the UCI Cleveland dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import urllib.request

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_FILE = RAW_DATA_DIR / "processed.cleveland.data"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "cleveland_cleaned.csv"

UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

RAW_COLUMNS = [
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

FEATURE_COLUMNS = RAW_COLUMNS[:-1]
RAW_TARGET_COLUMN = "num"
TARGET_COLUMN = "target"

FEATURE_METADATA: Dict[str, Dict[str, Any]] = {
    "age": {
        "label": "Age",
        "unit": "years",
        "kind": "numerical",
        "description": "Patient age in years.",
        "min": 18.0,
        "max": 100.0,
        "default": 54.0,
        "step": 1.0,
    },
    "sex": {
        "label": "Sex",
        "unit": "binary",
        "kind": "binary",
        "description": "Biological sex (1 = Male, 0 = Female).",
        "choices": {1.0: "Male (1)", 0.0: "Female (0)"},
        "default": 1.0,
    },
    "cp": {
        "label": "Chest Pain Type",
        "unit": "category",
        "kind": "categorical",
        "description": "Type of chest pain experienced (1–4).",
        "choices": {
            1.0: "Typical Angina (1)",
            2.0: "Atypical Angina (2)",
            3.0: "Non-anginal Pain (3)",
            4.0: "Asymptomatic (4)",
        },
        "default": 4.0,
    },
    "trestbps": {
        "label": "Resting Blood Pressure",
        "unit": "mm Hg",
        "kind": "numerical",
        "description": "Resting blood pressure on admission to the hospital (mm Hg).",
        "min": 70.0,
        "max": 240.0,
        "default": 130.0,
        "step": 1.0,
    },
    "chol": {
        "label": "Serum Cholesterol",
        "unit": "mg/dl",
        "kind": "numerical",
        "description": "Serum cholesterol concentration in mg/dl.",
        "min": 100.0,
        "max": 600.0,
        "default": 240.0,
        "step": 1.0,
    },
    "fbs": {
        "label": "Fasting Blood Sugar > 120 mg/dl",
        "unit": "binary",
        "kind": "binary",
        "description": "Fasting blood sugar > 120 mg/dl (1 = True, 0 = False).",
        "choices": {0.0: "False <= 120 mg/dl (0)", 1.0: "True > 120 mg/dl (1)"},
        "default": 0.0,
    },
    "restecg": {
        "label": "Resting ECG Results",
        "unit": "category",
        "kind": "categorical",
        "description": "Resting electrocardiographic results (0–2).",
        "choices": {
            0.0: "Normal (0)",
            1.0: "ST-T Wave Abnormality (1)",
            2.0: "Left Ventricular Hypertrophy (2)",
        },
        "default": 0.0,
    },
    "thalach": {
        "label": "Maximum Heart Rate Achieved",
        "unit": "bpm",
        "kind": "numerical",
        "description": "Maximum heart rate achieved during exercise testing (bpm).",
        "min": 60.0,
        "max": 220.0,
        "default": 150.0,
        "step": 1.0,
    },
    "exang": {
        "label": "Exercise-Induced Angina",
        "unit": "binary",
        "kind": "binary",
        "description": "Angina induced by exercise (1 = Yes, 0 = No).",
        "choices": {0.0: "No (0)", 1.0: "Yes (1)"},
        "default": 0.0,
    },
    "oldpeak": {
        "label": "ST Depression (Oldpeak)",
        "unit": "mm",
        "kind": "numerical",
        "description": "ST depression induced by exercise relative to rest.",
        "min": 0.0,
        "max": 7.0,
        "default": 1.0,
        "step": 0.1,
    },
    "slope": {
        "label": "ST Segment Slope",
        "unit": "category",
        "kind": "categorical",
        "description": "Slope of the peak exercise ST segment (1–3).",
        "choices": {
            1.0: "Upsloping (1)",
            2.0: "Flat (2)",
            3.0: "Downsloping (3)",
        },
        "default": 2.0,
    },
    "ca": {
        "label": "Major Vessels Colored (CA)",
        "unit": "vessels (0–3)",
        "kind": "numerical",
        "description": "Number of major vessels (0–3) colored by fluoroscopy.",
        "min": 0.0,
        "max": 3.0,
        "default": 0.0,
        "step": 1.0,
    },
    "thal": {
        "label": "Thalassemia",
        "unit": "category",
        "kind": "categorical",
        "description": "Thallium stress test result (3 = Normal, 6 = Fixed Defect, 7 = Reversible Defect).",
        "choices": {
            3.0: "Normal (3)",
            6.0: "Fixed Defect (6)",
            7.0: "Reversible Defect (7)",
        },
        "default": 3.0,
    },
}


def ensure_raw_dataset(raw_path: Path = RAW_DATA_FILE) -> Path:
    """Ensure the official UCI Cleveland dataset exists locally; download if missing."""
    raw_path = Path(raw_path)
    if raw_path.exists() and raw_path.stat().st_size > 0:
        return raw_path
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(UCI_CLEVELAND_URL, raw_path)
    return raw_path


def load_raw_dataset(raw_path: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load the untouched UCI Cleveland file preserving '?' tokens for inspection."""
    path = ensure_raw_dataset(raw_path)
    df_raw = pd.read_csv(
        path,
        names=RAW_COLUMNS,
        na_values=[],
        keep_default_na=False,
    )
    return df_raw


def inspect_raw_dataset(df_raw: pd.DataFrame) -> Dict[str, Any]:
    """Summarize dimensions, dtypes, '?' missing values, and multi-class target counts."""
    question_mark_counts = {
        col: int((df_raw[col].astype(str).str.strip() == "?").sum())
        for col in df_raw.columns
    }
    raw_target_counts = (
        pd.to_numeric(df_raw[RAW_TARGET_COLUMN], errors="coerce")
        .value_counts()
        .sort_index()
        .to_dict()
    )
    return {
        "rows": int(df_raw.shape[0]),
        "columns": int(df_raw.shape[1]),
        "column_names": list(df_raw.columns),
        "raw_dtypes": {col: str(dtype) for col, dtype in df_raw.dtypes.items()},
        "missing_question_marks": question_mark_counts,
        "total_missing_values": int(sum(question_mark_counts.values())),
        "raw_target_counts": {int(k): int(v) for k, v in raw_target_counts.items()},
    }


def prepare_cleaned_dataset(
    raw_path: Path = RAW_DATA_FILE,
    save_path: Path = CLEANED_DATA_FILE,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Replace '?' with NaN, cast features to float64, binarize target, and save cleaned CSV.

    Note: Missing values are intentionally retained as NaN here so imputation is
    performed strictly inside the training pipeline to prevent data leakage.
    """
    df_raw = load_raw_dataset(raw_path)
    inspection = inspect_raw_dataset(df_raw)

    df = df_raw.replace("?", np.nan).copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    df[RAW_TARGET_COLUMN] = pd.to_numeric(df[RAW_TARGET_COLUMN], errors="raise").astype("int64")
    df[TARGET_COLUMN] = (df[RAW_TARGET_COLUMN] > 0).astype("int64")

    ordered_cols = FEATURE_COLUMNS + [RAW_TARGET_COLUMN, TARGET_COLUMN]
    df = df[ordered_cols]

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df, inspection


def load_cleaned_dataset(cleaned_path: Path = CLEANED_DATA_FILE) -> pd.DataFrame:
    """Load the cleaned UCI Cleveland dataset, generating it from raw if needed."""
    cleaned_path = Path(cleaned_path)
    if not cleaned_path.exists():
        df, _ = prepare_cleaned_dataset(save_path=cleaned_path)
        return df
    return pd.read_csv(cleaned_path)

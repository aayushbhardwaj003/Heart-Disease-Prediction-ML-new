"""Inference and patient-level explanation helpers using the saved best pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_loader import PROCESSED_DATA_DIR, TARGET_COLUMN
from src.explainability import explain_single_patient
from src.model_training import MODELS_DIR
from src.preprocessing import validate_patient_input

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"


def load_best_pipeline(model_path: Path = BEST_MODEL_PATH) -> Pipeline:
    """Load the persisted best-performing ML pipeline from disk."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run the training pipeline first."
        )
    return joblib.load(model_path)


def _build_plain_language_summary(
    pred_class: int,
    prob_disease: float,
    contrib_df: pd.DataFrame,
) -> str:
    """Generate a concise, non-diagnostic plain-language explanation of the prediction."""
    top_pos = contrib_df[contrib_df["SHAP_Contribution"] > 0].head(3)
    top_neg = contrib_df[contrib_df["SHAP_Contribution"] < 0].head(3)

    pos_text = (
        ", ".join(f"{r['Clinical_Indicator']} ({r['Patient_Value']})" for _, r in top_pos.iterrows())
        if not top_pos.empty
        else "none strongly elevated"
    )
    neg_text = (
        ", ".join(f"{r['Clinical_Indicator']} ({r['Patient_Value']})" for _, r in top_neg.iterrows())
        if not top_neg.empty
        else "none strongly protective"
    )

    if pred_class == 1:
        return (
            f"The model estimates a **{prob_disease * 100:.1f}%** probability of heart disease indicators "
            f"(above the 50% decision threshold). Key indicators pushing the score upward include: "
            f"**{pos_text}**. Indicators pulling the score downward include: **{neg_text}**."
        )
    return (
        f"The model estimates a **{(1.0 - prob_disease) * 100:.1f}%** probability of no heart disease "
        f"(disease probability: **{prob_disease * 100:.1f}%**, below the 50% threshold). "
        f"Indicators supporting a lower-risk profile include: **{neg_text}**. "
        f"Indicators contributing positively toward risk include: **{pos_text}**."
    )


def predict_patient_risk(
    raw_inputs: Dict[str, Any],
    pipeline: Pipeline | None = None,
    X_train: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Validate 11 clinical inputs, run inference via the saved pipeline, and explain."""
    df_input, errors = validate_patient_input(raw_inputs)
    if errors:
        return {"valid": False, "errors": errors}

    if pipeline is None:
        pipeline = load_best_pipeline()

    if X_train is None:
        train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
        X_train = train_df.drop(columns=[TARGET_COLUMN])

    proba = pipeline.predict_proba(df_input)[0]
    prob_no_disease = float(proba[0])
    prob_disease = float(proba[1])
    pred_class = int(pipeline.predict(df_input)[0])

    label = (
        "Heart Disease Indicators Detected"
        if pred_class == 1
        else "No Heart Disease Detected"
    )

    if prob_disease >= 0.70:
        risk_tier = "High Model Risk Score"
    elif prob_disease >= 0.45:
        risk_tier = "Moderate / Borderline Model Risk Score"
    else:
        risk_tier = "Low Model Risk Score"

    contrib_df, explainer_type, base_value = explain_single_patient(
        pipeline, X_train, df_input
    )
    explanation_text = _build_plain_language_summary(pred_class, prob_disease, contrib_df)

    return {
        "valid": True,
        "errors": [],
        "predicted_class": pred_class,
        "prediction_label": label,
        "risk_tier": risk_tier,
        "prob_no_disease": prob_no_disease,
        "prob_disease": prob_disease,
        "confidence": max(prob_no_disease, prob_disease),
        "contributions": contrib_df,
        "explainer_type": explainer_type,
        "base_value": base_value,
        "explanation_text": explanation_text,
        "validated_input": df_input,
    }

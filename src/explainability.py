"""Explainable AI: Random Forest importance, permutation importance, and SHAP."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.data_loader import FEATURE_COLUMNS, FEATURE_METADATA, PROCESSED_DATA_DIR, TARGET_COLUMN
from src.model_evaluation import PLOTS_DIR
from src.model_training import MODELS_DIR, RESULTS_DIR
from src.preprocessing import ENCODED_FEATURE_LABELS


def _map_encoded_to_base_feature(encoded_name: str) -> str:
    """Map an encoded column name back to its base clinical feature."""
    if encoded_name in FEATURE_COLUMNS:
        return encoded_name
    for col in sorted(FEATURE_COLUMNS, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(col + "_"):
            return col
    return encoded_name


def _readable_encoded_name(encoded_name: str) -> str:
    if encoded_name in ENCODED_FEATURE_LABELS:
        return ENCODED_FEATURE_LABELS[encoded_name]
    base = _map_encoded_to_base_feature(encoded_name)
    return ENCODED_FEATURE_LABELS.get(base, encoded_name)


def _extract_positive_class_shap(raw_shap: Any) -> Tuple[np.ndarray, float]:
    """Normalize SHAP output across tree/linear/kernel explainers to (n_samples, n_features)."""
    vals = raw_shap.values if hasattr(raw_shap, "values") else raw_shap
    base = getattr(raw_shap, "base_values", 0.0)

    if isinstance(vals, list):
        arr = np.asarray(vals[1] if len(vals) > 1 else vals[0], dtype=float)
    else:
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    if isinstance(base, (list, np.ndarray)):
        base_arr = np.asarray(base, dtype=float).ravel()
        base_val = float(base_arr[1] if len(base_arr) == 2 else base_arr[0])
    else:
        base_val = float(base)

    return arr, base_val


def _build_shap_explainer(classifier: Any, X_background: np.ndarray) -> Tuple[Any, str]:
    """Create the appropriate SHAP explainer for the given fitted classifier."""
    cls_name = type(classifier).__name__
    if cls_name in {"RandomForestClassifier", "DecisionTreeClassifier", "XGBClassifier"}:
        return shap.TreeExplainer(classifier), "TreeExplainer"
    if cls_name == "LogisticRegression":
        return shap.LinearExplainer(classifier, X_background), "LinearExplainer"

    bg = shap.kmeans(X_background, min(25, len(X_background)))
    return shap.KernelExplainer(lambda x: classifier.predict_proba(x)[:, 1], bg), "KernelExplainer"


_EXPLAINER_CACHE: Dict[int, Tuple[Any, str, List[str]]] = {}


def _get_or_build_explainer(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
) -> Tuple[Any, str, List[str]]:
    """Cache the fitted SHAP explainer per pipeline instance."""
    key = id(pipeline)
    if key in _EXPLAINER_CACHE:
        return _EXPLAINER_CACHE[key]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    X_bg_df = X_train.sample(n=min(1000, len(X_train)), random_state=42)
    X_train_trans = np.asarray(preprocessor.transform(X_bg_df), dtype=float)
    encoded_names = list(preprocessor.get_feature_names_out())
    explainer, explainer_type = _build_shap_explainer(classifier, X_train_trans)
    _EXPLAINER_CACHE[key] = (explainer, explainer_type, encoded_names)
    return explainer, explainer_type, encoded_names


def compute_random_forest_importance(
    rf_pipeline: Pipeline | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Random Forest Gini importance at both encoded and 11-feature levels."""
    if rf_pipeline is None:
        rf_pipeline = joblib.load(MODELS_DIR / "random_forest.pkl")

    preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_clf = rf_pipeline.named_steps["classifier"]
    encoded_names = list(preprocessor.get_feature_names_out())
    importances = np.asarray(rf_clf.feature_importances_, dtype=float)

    encoded_df = pd.DataFrame(
        {
            "Encoded_Feature": encoded_names,
            "Label": [_readable_encoded_name(n) for n in encoded_names],
            "Base_Feature": [_map_encoded_to_base_feature(n) for n in encoded_names],
            "Importance": importances,
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    clinical_df = (
        encoded_df.groupby("Base_Feature", as_index=False)["Importance"]
        .sum()
        .rename(columns={"Base_Feature": "Feature"})
    )
    clinical_df["Label"] = clinical_df["Feature"].map(
        lambda c: FEATURE_METADATA[c]["label"] if c in FEATURE_METADATA else c
    )
    clinical_df = clinical_df.sort_values("Importance", ascending=False).reset_index(drop=True)
    return encoded_df, clinical_df


def compute_permutation_importance_df(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    n_repeats: int = 12,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute ROC-AUC permutation importance across the 11 original clinical features."""
    if len(X_eval) > 3000:
        sample_idx = X_eval.sample(n=3000, random_state=random_state).index
        X_eval = X_eval.loc[sample_idx]
        y_eval = y_eval.loc[sample_idx]

    perm = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="roc_auc",
        n_jobs=-1,
    )
    df_perm = pd.DataFrame(
        {
            "Feature": list(X_eval.columns),
            "Label": [FEATURE_METADATA[c]["label"] for c in X_eval.columns],
            "Importance_Mean": perm.importances_mean,
            "Importance_Std": perm.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False).reset_index(drop=True)
    return df_perm


def compute_global_shap(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    max_eval_samples: int = 1200,
) -> Dict[str, Any]:
    """Compute global SHAP values for the positive class on a representative test sample."""
    if len(X_eval) > max_eval_samples:
        X_eval = X_eval.sample(n=max_eval_samples, random_state=42)

    preprocessor = pipeline.named_steps["preprocessor"]
    X_eval_trans = np.asarray(preprocessor.transform(X_eval), dtype=float)
    explainer, explainer_type, encoded_names = _get_or_build_explainer(pipeline, X_train)

    if explainer_type == "KernelExplainer":
        raw_shap = explainer.shap_values(X_eval_trans, nsamples=80, silent=True)
        base_value = float(np.asarray(explainer.expected_value).ravel()[0])
        shap_matrix, _ = _extract_positive_class_shap(raw_shap)
    else:
        raw_shap = explainer(X_eval_trans)
        shap_matrix, base_value = _extract_positive_class_shap(raw_shap)

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    encoded_shap_df = pd.DataFrame(
        {
            "Encoded_Feature": encoded_names,
            "Label": [_readable_encoded_name(n) for n in encoded_names],
            "Base_Feature": [_map_encoded_to_base_feature(n) for n in encoded_names],
            "Mean_Abs_SHAP": mean_abs,
        }
    ).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    clinical_shap = np.zeros((shap_matrix.shape[0], len(FEATURE_COLUMNS)), dtype=float)
    col_to_idx = {col: idx for idx, col in enumerate(FEATURE_COLUMNS)}
    for j, enc_name in enumerate(encoded_names):
        base_col = _map_encoded_to_base_feature(enc_name)
        if base_col in col_to_idx:
            clinical_shap[:, col_to_idx[base_col]] += shap_matrix[:, j]

    clinical_shap_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Label": [FEATURE_METADATA[c]["label"] for c in FEATURE_COLUMNS],
            "Mean_Abs_SHAP": np.mean(np.abs(clinical_shap), axis=0),
        }
    ).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    return {
        "explainer_type": explainer_type,
        "base_value": base_value,
        "encoded_names": encoded_names,
        "readable_encoded_names": [_readable_encoded_name(n) for n in encoded_names],
        "shap_matrix": shap_matrix,
        "X_eval_trans": X_eval_trans,
        "encoded_shap_df": encoded_shap_df,
        "clinical_shap_df": clinical_shap_df,
        "clinical_shap_matrix": clinical_shap,
    }


def explain_single_patient(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    patient_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, str, float]:
    """Compute per-feature SHAP contributions and a plain-language explanation for 1 patient."""
    preprocessor = pipeline.named_steps["preprocessor"]
    patient_trans = np.asarray(preprocessor.transform(patient_df), dtype=float)
    explainer, explainer_type, encoded_names = _get_or_build_explainer(pipeline, X_train)

    if explainer_type == "KernelExplainer":
        raw_shap = explainer.shap_values(patient_trans, nsamples=80, silent=True)
        base_value = float(np.asarray(explainer.expected_value).ravel()[0])
        shap_row, _ = _extract_positive_class_shap(raw_shap)
    else:
        raw_shap = explainer(patient_trans)
        shap_row, base_value = _extract_positive_class_shap(raw_shap)

    shap_vec = shap_row[0]
    contrib_by_feature: Dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for j, enc_name in enumerate(encoded_names):
        base_col = _map_encoded_to_base_feature(enc_name)
        if base_col in contrib_by_feature:
            contrib_by_feature[base_col] += float(shap_vec[j])

    rows: List[Dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        val = float(patient_df.iloc[0][col])
        meta = FEATURE_METADATA[col]
        if "choices" in meta and val in meta["choices"]:
            display_val = meta["choices"][val]
        else:
            display_val = f"{val:g} {meta['unit']}".strip()
        shap_c = contrib_by_feature[col]
        rows.append(
            {
                "Feature": col,
                "Clinical_Indicator": meta["label"],
                "Patient_Value": display_val,
                "SHAP_Contribution": shap_c,
                "Abs_Contribution": abs(shap_c),
                "Direction": "Increases Risk Score" if shap_c >= 0 else "Decreases Risk Score",
            }
        )

    contrib_df = pd.DataFrame(rows).sort_values("Abs_Contribution", ascending=False).reset_index(drop=True)
    return contrib_df, explainer_type, base_value


def generate_explainability_artifacts(best_pipeline: Pipeline | None = None) -> Dict[str, Any]:
    """Generate explainability CSVs and plots from the trained models and test data."""
    if best_pipeline is None:
        best_pipeline = joblib.load(MODELS_DIR / "best_model.pkl")

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv")
    X_train = train_df.drop(columns=[TARGET_COLUMN])
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].astype("int64")

    _, rf_clinical_df = compute_random_forest_importance()
    perm_df = compute_permutation_importance_df(best_pipeline, X_test, y_test)
    shap_res = compute_global_shap(best_pipeline, X_train, X_test)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    rf_clinical_df.to_csv(RESULTS_DIR / "rf_feature_importance.csv", index=False)
    perm_df.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    shap_res["clinical_shap_df"].to_csv(RESULTS_DIR / "shap_clinical_importance.csv", index=False)
    shap_res["encoded_shap_df"].to_csv(RESULTS_DIR / "shap_encoded_importance.csv", index=False)

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    rf_sorted = rf_clinical_df.sort_values("Importance", ascending=True)
    ax.barh(rf_sorted["Label"], rf_sorted["Importance"], color="#1D4ED8")
    ax.set_title("Random Forest Feature Importance (11 Clinical & Lifestyle Indicators)")
    ax.set_xlabel("Relative Gini Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "rf_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    perm_sorted = perm_df.sort_values("Importance_Mean", ascending=True)
    ax.barh(
        perm_sorted["Label"],
        perm_sorted["Importance_Mean"],
        xerr=perm_sorted["Importance_Std"],
        color="#0EA5E9",
        ecolor="#1E3A8A",
        capsize=3,
    )
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Permutation Feature Importance on Test Sample (ROC-AUC Drop)")
    ax.set_xlabel("Mean ROC-AUC Decrease When Shuffled")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(10, 6.5))
    shap.summary_plot(
        shap_res["shap_matrix"],
        shap_res["X_eval_trans"],
        feature_names=shap_res["readable_encoded_names"],
        max_display=15,
        show=False,
    )
    plt.title(f"SHAP Summary Plot ({shap_res['explainer_type']} — Test Sample)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_meta = {
        "explainer_type": shap_res["explainer_type"],
        "base_value": shap_res["base_value"],
        "top_rf_features": rf_clinical_df.head(5)["Label"].tolist(),
        "top_permutation_features": perm_df.head(5)["Label"].tolist(),
        "top_shap_features": shap_res["clinical_shap_df"].head(5)["Label"].tolist(),
    }
    with open(RESULTS_DIR / "explainability_meta.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2)

    return summary_meta

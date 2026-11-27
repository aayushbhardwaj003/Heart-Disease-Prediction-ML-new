"""Model evaluation on untouched test set, leaderboard generation, and plots."""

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
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.data_loader import PROCESSED_DATA_DIR, TARGET_COLUMN
from src.model_training import MODEL_SPECS, MODELS_DIR, RESULTS_DIR

PLOTS_DIR = RESULTS_DIR / "evaluation_plots"


def load_saved_models() -> Dict[str, Pipeline]:
    """Load all five persisted ML pipelines from disk."""
    models: Dict[str, Pipeline] = {}
    for name, spec in MODEL_SPECS.items():
        path = MODELS_DIR / spec["filename"]
        if path.exists():
            models[name] = joblib.load(path)
    return models


def compute_specificity(cm: np.ndarray) -> float:
    """Compute specificity = TN / (TN + FP) from a 2x2 confusion matrix."""
    tn, fp, _, _ = cm.ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 240) -> Tuple[List[float], List[float]]:
    """Downsample dense curve coordinates for fast interactive Plotly rendering."""
    if len(x) <= max_points:
        return x.tolist(), y.tolist()
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return x[idx].tolist(), y[idx].tolist()


def evaluate_models_on_test(
    models: Dict[str, Pipeline] | None = None,
    cv_df: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate all trained pipelines on the untouched 20% test split."""
    if models is None:
        models = load_saved_models()
    if cv_df is None and (RESULTS_DIR / "cv_results.csv").exists():
        cv_df = pd.read_csv(RESULTS_DIR / "cv_results.csv")

    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv")
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].astype("int64")

    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {
        "test_size": int(len(y_test)),
        "confusion_matrices": {},
        "classification_reports": {},
        "roc_curves": {},
        "pr_curves": {},
    }

    for name, pipe in models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        spec = compute_specificity(cm)
        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))

        rows.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision": prec,
                "Recall (Sensitivity)": rec,
                "F1-Score": f1,
                "Specificity": spec,
                "ROC-AUC": roc_auc,
                "PR-AUC": pr_auc,
            }
        )

        details["confusion_matrices"][name] = cm.tolist()
        details["classification_reports"][name] = classification_report(
            y_test,
            y_pred,
            target_names=["No CVD (0)", "Cardiovascular Disease (1)"],
            output_dict=True,
            zero_division=0,
        )

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
        details["roc_curves"][name] = {
            "fpr": fpr_ds,
            "tpr": tpr_ds,
            "auc": roc_auc,
        }

        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)
        rec_ds, prec_ds = _downsample_curve(pr_rec, pr_prec)
        details["pr_curves"][name] = {
            "precision": prec_ds,
            "recall": rec_ds,
            "ap": pr_auc,
        }

    comparison_df = pd.DataFrame(rows)
    if cv_df is not None:
        comparison_df = comparison_df.merge(
            cv_df[
                [
                    "Model",
                    "CV_Accuracy_Mean",
                    "CV_Precision_Mean",
                    "CV_Recall_Mean",
                    "CV_F1_Mean",
                    "CV_Specificity_Mean",
                    "CV_ROC_AUC_Mean",
                    "CV_Composite_Score",
                ]
            ],
            on="Model",
            how="left",
        )
        comparison_df = comparison_df.sort_values(
            by=["CV_Composite_Score", "ROC-AUC"], ascending=False
        ).reset_index(drop=True)
    else:
        comparison_df = comparison_df.sort_values(
            by=["ROC-AUC", "F1-Score"], ascending=False
        ).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    with open(RESULTS_DIR / "evaluation_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)

    generate_evaluation_plots(comparison_df, details)
    return comparison_df, details


def generate_evaluation_plots(
    comparison_df: pd.DataFrame,
    details: Dict[str, Any],
) -> None:
    """Save publication-ready evaluation plots to results/evaluation_plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    n_test = details.get("test_size", 0)

    # 1. Confusion Matrices Grid
    model_names = list(details["confusion_matrices"].keys())
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, name in zip(axes.flat, model_names):
        cm = np.array(details["confusion_matrices"][name])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
        )
        ax.set_title(f"{name}")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    for ax in axes.flat[len(model_names) :]:
        ax.axis("off")
    plt.suptitle(f"Confusion Matrices (Untouched Test Set, n={n_test:,})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    colors = ["#1D4ED8", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444"]
    for idx, name in enumerate(model_names):
        roc_info = details["roc_curves"][name]
        ax.plot(
            roc_info["fpr"],
            roc_info["tpr"],
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{name} (AUC = {roc_info['auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Baseline")
    ax.set_title("ROC Curves — All 5 Models (Test Set)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for idx, name in enumerate(model_names):
        pr_info = details["pr_curves"][name]
        ax.plot(
            pr_info["recall"],
            pr_info["precision"],
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{name} (AP = {pr_info['ap']:.3f})",
        )
    ax.set_title("Precision-Recall Curves — All 5 Models (Test Set)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "precision_recall_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Model Comparison Chart (Test Metrics)
    metrics_to_plot = ["Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "Specificity", "ROC-AUC"]
    melted = comparison_df.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax, palette="Blues_d")
    ax.set_ylim(0, 1.08)
    ax.set_title("Test Set Performance Comparison Across All Five Algorithms")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison_test.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Cross-Validation Performance Comparison
    if "CV_ROC_AUC_Mean" in comparison_df.columns:
        cv_cols = ["CV_Accuracy_Mean", "CV_Recall_Mean", "CV_F1_Mean", "CV_Specificity_Mean", "CV_ROC_AUC_Mean"]
        cv_melted = comparison_df.melt(id_vars="Model", value_vars=cv_cols, var_name="CV Metric", value_name="Mean Score")
        cv_melted["CV Metric"] = cv_melted["CV Metric"].str.replace("CV_", "").str.replace("_Mean", "")
        fig, ax = plt.subplots(figsize=(11, 5.5))
        sns.barplot(data=cv_melted, x="CV Metric", y="Mean Score", hue="Model", ax=ax, palette="crest")
        ax.set_ylim(0, 1.08)
        ax.set_title("5-Fold Stratified Cross-Validation Comparison (Training Partition)")
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "cv_comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

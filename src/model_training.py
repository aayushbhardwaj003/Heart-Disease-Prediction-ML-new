"""Model training, hyperparameter tuning, 5-fold stratified CV, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_loader import PROJECT_ROOT, prepare_cleaned_dataset
from src.preprocessing import build_preprocessor, create_stratified_splits

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "Logistic Regression": {
        "filename": "logistic_regression.pkl",
        "scale_numeric": True,
        "estimator": LogisticRegression(max_iter=1500, random_state=42),
        "param_grid": {
            "classifier__C": [0.05, 0.1, 0.5, 1.0, 3.0, 10.0],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
    },
    "Random Forest": {
        "filename": "random_forest.pkl",
        "scale_numeric": True,
        "estimator": RandomForestClassifier(random_state=42),
        "param_grid": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [4, 6, 8, None],
            "classifier__min_samples_leaf": [2, 4, 6],
            "classifier__max_features": ["sqrt", 0.5],
        },
    },
    "XGBoost": {
        "filename": "xgboost.pkl",
        "scale_numeric": True,
        "estimator": XGBClassifier(
            random_state=42,
            eval_metric="logloss",
            n_jobs=1,
        ),
        "param_grid": {
            "classifier__n_estimators": [80, 140],
            "classifier__max_depth": [2, 3, 4],
            "classifier__learning_rate": [0.03, 0.08, 0.15],
            "classifier__subsample": [0.8, 1.0],
            "classifier__reg_lambda": [1.0, 5.0],
        },
    },
    "K-Nearest Neighbors": {
        "filename": "knn.pkl",
        "scale_numeric": True,
        "estimator": KNeighborsClassifier(),
        "param_grid": {
            "classifier__n_neighbors": [3, 5, 7, 9, 11, 15],
            "classifier__weights": ["uniform", "distance"],
            "classifier__p": [1, 2],
        },
    },
    "Decision Tree": {
        "filename": "decision_tree.pkl",
        "scale_numeric": True,
        "estimator": DecisionTreeClassifier(random_state=42),
        "param_grid": {
            "classifier__max_depth": [3, 4, 5, 6],
            "classifier__min_samples_split": [4, 8, 12],
            "classifier__min_samples_leaf": [2, 4, 6],
            "classifier__criterion": ["gini", "entropy"],
        },
    },
}


def _specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))


def train_all_models(
    random_state: int = 42,
) -> Tuple[Dict[str, Pipeline], pd.DataFrame, str, Dict[str, Any]]:
    """Train and tune all five ML pipelines using identical splits and 5-fold stratified CV.

    Returns:
        trained_models: dict mapping model name -> fitted sklearn Pipeline
        cv_df: DataFrame with 5-fold CV mean and std metrics for every model
        best_model_name: model selected solely via CV results (F1, Recall, ROC-AUC)
        metadata: dictionary with best hyperparameters and selection score details
    """
    df, inspection = prepare_cleaned_dataset()
    X_train, X_test, y_train, y_test = create_stratified_splits(
        df=df, test_size=0.20, random_state=random_state, save_splits=True
    )

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "specificity": make_scorer(_specificity_score),
        "roc_auc": "roc_auc",
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    trained_models: Dict[str, Pipeline] = {}
    cv_rows: List[Dict[str, Any]] = []
    best_params_map: Dict[str, Dict[str, Any]] = {}

    for model_name, spec in MODEL_SPECS.items():
        preprocessor = build_preprocessor(scale_numeric=spec["scale_numeric"])
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", spec["estimator"]),
            ]
        )

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            cv=cv_strategy,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_pipe: Pipeline = grid.best_estimator_

        cv_scores = cross_validate(
            best_pipe,
            X_train,
            y_train,
            cv=cv_strategy,
            scoring=scoring,
            n_jobs=-1,
        )

        cv_f1 = float(np.mean(cv_scores["test_f1"]))
        cv_recall = float(np.mean(cv_scores["test_recall"]))
        cv_roc_auc = float(np.mean(cv_scores["test_roc_auc"]))
        composite_cv_score = float((cv_f1 + cv_recall + cv_roc_auc) / 3.0)

        cv_rows.append(
            {
                "Model": model_name,
                "CV_Accuracy_Mean": float(np.mean(cv_scores["test_accuracy"])),
                "CV_Accuracy_Std": float(np.std(cv_scores["test_accuracy"])),
                "CV_Precision_Mean": float(np.mean(cv_scores["test_precision"])),
                "CV_Recall_Mean": cv_recall,
                "CV_Recall_Std": float(np.std(cv_scores["test_recall"])),
                "CV_F1_Mean": cv_f1,
                "CV_F1_Std": float(np.std(cv_scores["test_f1"])),
                "CV_Specificity_Mean": float(np.mean(cv_scores["test_specificity"])),
                "CV_ROC_AUC_Mean": cv_roc_auc,
                "CV_ROC_AUC_Std": float(np.std(cv_scores["test_roc_auc"])),
                "CV_Composite_Score": composite_cv_score,
            }
        )

        clean_params = {
            k.replace("classifier__", ""): (
                v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
            )
            for k, v in grid.best_params_.items()
        }
        best_params_map[model_name] = clean_params

        model_path = MODELS_DIR / spec["filename"]
        joblib.dump(best_pipe, model_path)
        trained_models[model_name] = best_pipe

    cv_df = (
        pd.DataFrame(cv_rows)
        .sort_values(by=["CV_Composite_Score", "CV_ROC_AUC_Mean"], ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(cv_df.loc[0, "Model"])

    joblib.dump(trained_models[best_model_name], MODELS_DIR / "best_model.pkl")
    cv_df.to_csv(RESULTS_DIR / "cv_results.csv", index=False)

    metadata = {
        "dataset_inspection": inspection,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_positive_count": int(y_train.sum()),
        "test_positive_count": int(y_test.sum()),
        "cv_folds": 5,
        "selection_criterion": "Mean of 5-fold CV (F1-Score, Recall, ROC-AUC) on training partition",
        "best_model_name": best_model_name,
        "best_hyperparameters": best_params_map,
        "model_files": {name: spec["filename"] for name, spec in MODEL_SPECS.items()},
    }
    with open(RESULTS_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return trained_models, cv_df, best_model_name, metadata

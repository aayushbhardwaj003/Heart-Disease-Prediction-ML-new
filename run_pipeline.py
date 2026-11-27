"""End-to-end training, evaluation, and explainability pipeline runner."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability import generate_explainability_artifacts
from src.model_evaluation import evaluate_models_on_test
from src.model_training import train_all_models


def main() -> None:
    print("=" * 70)
    print("CardioGuard AI — Training, Evaluation & Explainability Pipeline")
    print("=" * 70)

    trained_models, cv_df, best_model_name, metadata = train_all_models(random_state=42)
    print(f"\n[1/3] 5-Fold Stratified Cross-Validation Results (Training Set, n={metadata['train_samples']:,}):")
    print(cv_df.to_string(index=False))
    print(f"\nSelected Best Model (via CV F1, Recall & ROC-AUC): {best_model_name}")
    print("Best Hyperparameters:", metadata["best_hyperparameters"][best_model_name])

    comparison_df, _ = evaluate_models_on_test(models=trained_models, cv_df=cv_df)
    print(f"\n[2/3] Untouched Test Set Evaluation Leaderboard (n={metadata['test_samples']:,}):")
    cols = ["Model", "Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "Specificity", "ROC-AUC"]
    print(comparison_df[cols].to_string(index=False))

    explain_meta = generate_explainability_artifacts(best_pipeline=trained_models[best_model_name])
    print("\n[3/3] Explainability Artifacts Generated:")
    print("  SHAP Explainer:", explain_meta["explainer_type"])
    print("  Top 5 SHAP Features:", explain_meta["top_shap_features"])
    print("  Top 5 Permutation Features:", explain_meta["top_permutation_features"])
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()

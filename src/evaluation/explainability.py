"""Model Explainability Utilities (TASK 06).

Provides global and local explanations for the selected churn prediction
pipeline:
- SHAP values (uses ``shap`` when installed, or exact analytical Linear SHAP
  in log-odds space for linear models: phi_j(x) = coef_j * (x_j - E[x_j]))
- Permutation feature importance (model-agnostic, ROC-AUC drop on held-out data)
- Local per-customer top contributing factors

Note: Feature importance and SHAP contributions describe how the model uses
statistical associations to form predictions—they are NOT proof of causation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import CONFIG
from src.preprocessing.preprocessor import get_transformed_feature_names
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_shap_contributions(
    fitted_pipeline: Pipeline,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> tuple[np.ndarray, list[str], str]:
    """Compute SHAP values in log-odds space for transformed features.

    Uses the ``shap`` library when available and compatible; otherwise computes
    exact analytical Linear SHAP values for linear models.

    Returns:
        Tuple of ``(shap_values [n_samples, n_features], feature_names, method_name)``.
    """
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)

    X_bg_t = np.asarray(preprocessor.transform(X_background), dtype=float)
    X_ex_t = np.asarray(preprocessor.transform(X_explain), dtype=float)

    try:
        import shap  # type: ignore

        if hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, X_bg_t)
            shap_vals = np.asarray(explainer.shap_values(X_ex_t), dtype=float)
            method = "shap.LinearExplainer"
        else:
            explainer = shap.TreeExplainer(model)
            raw_vals = explainer.shap_values(X_ex_t)
            shap_vals = np.asarray(raw_vals[1] if isinstance(raw_vals, list) else raw_vals, dtype=float)
            method = "shap.TreeExplainer"
        logger.info("Computed SHAP values using %s", method)
        return shap_vals, feature_names, method
    except ImportError:
        if hasattr(model, "coef_"):
            # Exact analytical Linear SHAP in log-odds space under feature independence:
            # phi_j(x) = beta_j * (x_j - E_bg[x_j])
            coefs = np.asarray(model.coef_, dtype=float).ravel()
            bg_means = X_bg_t.mean(axis=0)
            shap_vals = (X_ex_t - bg_means) * coefs
            method = "Analytical Linear SHAP (exact log-odds attribution)"
            logger.info("Computed exact analytical Linear SHAP values (shap package not installed)")
            return shap_vals, feature_names, method
        raise RuntimeError(
            "The 'shap' package is required for non-linear models. Install with 'pip install shap'."
        )


def summarize_global_shap(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_n: int = 12,
) -> pd.DataFrame:
    """Aggregate mean absolute SHAP values and signed mean effects."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    std_shap = shap_values.std(axis=0)

    summary = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.round(mean_abs, 4),
            "mean_shap": np.round(mean_signed, 4),
            "std_shap": np.round(std_shap, 4),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    return summary.head(top_n).reset_index(drop=True)


def compute_permutation_importance_table(
    fitted_pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    n_repeats: int = 10,
    random_state: int = CONFIG.random_seed,
) -> pd.DataFrame:
    """Compute ROC-AUC permutation importance on raw input features."""
    result = permutation_importance(
        estimator=fitted_pipeline,
        X=X_eval,
        y=y_eval,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    table = pd.DataFrame(
        {
            "raw_feature": list(X_eval.columns),
            "roc_auc_drop_mean": np.round(result.importances_mean, 4),
            "roc_auc_drop_std": np.round(result.importances_std, 4),
        }
    ).sort_values("roc_auc_drop_mean", ascending=False)
    return table.reset_index(drop=True)


def explain_single_customer(
    shap_row: np.ndarray,
    feature_names: list[str],
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return top positive/negative SHAP drivers for a single customer."""
    pairs = [
        {
            "feature": name,
            "shap_value": round(float(val), 4),
            "direction": "increases_churn_risk" if val > 0 else "reduces_churn_risk",
        }
        for name, val in zip(feature_names, shap_row)
    ]
    pairs.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
    return pairs[:top_n]

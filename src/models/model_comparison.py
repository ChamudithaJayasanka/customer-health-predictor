"""Model Comparison & Cross-Validated Hyperparameter Tuning (TASK 05).

Trains and compares three candidate models wrapped around the Task 04
Scikit-learn preprocessing pipeline:
1. Logistic Regression
2. Random Forest
3. XGBoost

Wrapping preprocessing inside each CV Pipeline guarantees zero data leakage
across cross-validation folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import CONFIG
from src.evaluation.metrics import compute_classification_metrics
from src.preprocessing.preprocessor import (
    build_preprocessing_pipeline,
    get_transformed_feature_names,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_candidate_models(
    y_train: pd.Series,
    random_state: int = CONFIG.random_seed,
) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Return candidate end-to-end pipelines and hyperparameter grids.

    Class imbalance ratios are computed strictly from ``y_train``.
    """
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = round(n_neg / n_pos, 2)

    candidates: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {
        "Logistic Regression": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessing_pipeline()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=1000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model__C": [0.05, 0.2, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessing_pipeline()),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "model__max_depth": [6, 10, None],
                "model__min_samples_leaf": [2, 5],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "XGBoost": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessing_pipeline()),
                    (
                        "model",
                        XGBClassifier(
                            eval_metric="logloss",
                            subsample=0.8,
                            colsample_bytree=0.8,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.03, 0.1],
                "model__scale_pos_weight": [1.0, scale_pos_weight],
            },
        ),
    }
    return candidates


def extract_feature_importance(
    fitted_pipeline: Pipeline,
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Extract top feature importances or absolute logistic coefficients."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(preprocessor)

    if hasattr(model, "coef_"):
        raw_values = np.asarray(model.coef_).ravel()
        rows = [
            {
                "feature": name,
                "importance": round(float(abs(val)), 4),
                "signed_coefficient": round(float(val), 4),
                "direction": "increases_churn_risk" if val > 0 else "reduces_churn_risk",
            }
            for name, val in zip(feature_names, raw_values)
        ]
    elif hasattr(model, "feature_importances_"):
        raw_values = np.asarray(model.feature_importances_).ravel()
        rows = [
            {
                "feature": name,
                "importance": round(float(val), 4),
            }
            for name, val in zip(feature_names, raw_values)
        ]
    else:
        return []

    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:top_n]


def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv_folds: int = 5,
    random_state: int = CONFIG.random_seed,
) -> dict[str, dict[str, Any]]:
    """Tune all candidate models via StratifiedKFold CV and evaluate on validation data."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    candidates = build_candidate_models(y_train=y_train, random_state=random_state)
    results: dict[str, dict[str, Any]] = {}

    for name, (pipeline, param_grid) in candidates.items():
        logger.info("Tuning %s with %d-fold Stratified CV (ROC-AUC)...", name, cv_folds)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        best_estimator: Pipeline = search.best_estimator_
        val_probs = best_estimator.predict_proba(X_val)[:, 1]
        val_metrics = compute_classification_metrics(y_val.to_numpy(), val_probs)
        top_features = extract_feature_importance(best_estimator, top_n=12)

        results[name] = {
            "estimator": best_estimator,
            "best_params": search.best_params_,
            "cv_roc_auc_mean": round(float(search.best_score_), 4),
            "validation_metrics": val_metrics,
            "top_features": top_features,
        }

        logger.info(
            "%s | CV ROC-AUC=%.4f | Val ROC-AUC=%.4f | Val F1=%.4f | Val Recall=%.4f | Val Precision=%.4f",
            name,
            results[name]["cv_roc_auc_mean"],
            val_metrics["roc_auc"],
            val_metrics["f1_score"],
            val_metrics["recall"],
            val_metrics["precision"],
        )

    return results

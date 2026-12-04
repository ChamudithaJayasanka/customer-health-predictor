"""Model Selection Utilities (TASK 05).

Selects the winning churn prediction model strictly based on validation set
performance (primary metric: ROC-AUC; tie-breaker: F1-score), ensuring the
held-out test set is never used during model selection.
"""

from __future__ import annotations

from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


def select_best_model(
    comparison_results: dict[str, dict[str, Any]],
    primary_metric: str = "roc_auc",
    tie_breaker_metric: str = "f1_score",
) -> tuple[str, dict[str, Any]]:
    """Choose the best candidate model using validation metrics only.

    Args:
        comparison_results: Mapping from model name to evaluation dictionary
            containing a ``validation_metrics`` key and fitted ``estimator``.
        primary_metric: Primary validation metric to maximize (default ``roc_auc``).
        tie_breaker_metric: Secondary validation metric used on ties.

    Returns:
        Tuple of ``(best_model_name, best_model_result)``.
    """
    if not comparison_results:
        raise ValueError("comparison_results cannot be empty.")

    best_name, best_result = max(
        comparison_results.items(),
        key=lambda item: (
            item[1]["validation_metrics"][primary_metric],
            item[1]["validation_metrics"][tie_breaker_metric],
        ),
    )

    logger.info(
        "Selected best model based on validation %s: %s (val_%s=%.4f, val_%s=%.4f)",
        primary_metric,
        best_name,
        primary_metric,
        best_result["validation_metrics"][primary_metric],
        tie_breaker_metric,
        best_result["validation_metrics"][tie_breaker_metric],
    )
    return best_name, best_result

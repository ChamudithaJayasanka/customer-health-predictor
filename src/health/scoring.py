"""Customer health score calculation and risk-tier classification."""

from __future__ import annotations

import numpy as np

from src.config import CONFIG, HealthThresholds


def churn_probability_to_health_score(churn_probability: float) -> float:
    """Convert a churn probability in [0, 1] to a 0-100 health score."""
    if not 0.0 <= churn_probability <= 1.0:
        raise ValueError(f"churn_probability must be in [0, 1], got {churn_probability}")
    return round((1.0 - float(churn_probability)) * 100.0, 2)


def classify_health_status(
    health_score: float,
    thresholds: HealthThresholds = CONFIG.health_thresholds,
) -> str:
    """Map a 0-100 health score to Healthy, At Risk, or Critical."""
    if not 0.0 <= health_score <= 100.0:
        raise ValueError(f"health_score must be in [0, 100], got {health_score}")

    if health_score >= thresholds.healthy_min:
        return thresholds.label_healthy
    if health_score >= thresholds.at_risk_min:
        return thresholds.label_at_risk
    return thresholds.label_critical


def score_probabilities_array(
    churn_probabilities: np.ndarray,
    thresholds: HealthThresholds = CONFIG.health_thresholds,
) -> tuple[np.ndarray, list[str]]:
    """Vectorized health score calculation and tier classification."""
    probs = np.asarray(churn_probabilities, dtype=float)
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("All churn probabilities must lie within [0, 1].")

    scores = np.round((1.0 - probs) * 100.0, 2)
    statuses = [classify_health_status(float(s), thresholds=thresholds) for s in scores]
    return scores, statuses

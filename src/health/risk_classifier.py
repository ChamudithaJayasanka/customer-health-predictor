"""Configurable Customer Risk Classifier (TASK 07).

Maps 0-100 customer health scores into three actionable risk categories:
- Healthy  : [healthy_min, 100.0]   (default 70-100)
- At Risk  : [at_risk_min, healthy_min) (default 40-69)
- Critical : [0.0, at_risk_min)     (default 0-39)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from src.config import CONFIG


@dataclass(frozen=True)
class RiskThresholds:
    """Configurable score cutoffs for customer health risk tiers."""

    healthy_min: float = CONFIG.health_thresholds.healthy_min
    at_risk_min: float = CONFIG.health_thresholds.at_risk_min
    label_healthy: str = CONFIG.health_thresholds.label_healthy
    label_at_risk: str = CONFIG.health_thresholds.label_at_risk
    label_critical: str = CONFIG.health_thresholds.label_critical

    def __post_init__(self) -> None:
        if not (math.isfinite(self.at_risk_min) and math.isfinite(self.healthy_min)):
            raise ValueError("Risk thresholds must be finite numbers.")
        if not (0.0 < self.at_risk_min < self.healthy_min <= 100.0):
            raise ValueError(
                f"Thresholds must satisfy 0 < at_risk_min ({self.at_risk_min}) "
                f"< healthy_min ({self.healthy_min}) <= 100."
            )


DEFAULT_RISK_THRESHOLDS = RiskThresholds()


def classify_risk(
    health_score: float,
    thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
) -> str:
    """Classify a single 0-100 health score into Healthy, At Risk, or Critical.

    Raises:
        ValueError: If ``health_score`` is NaN, infinite, or outside [0, 100].
    """
    score = float(health_score)
    if not math.isfinite(score) or score < 0.0 or score > 100.0:
        raise ValueError(f"health_score must be a finite number in [0, 100], got {health_score}.")

    if score >= thresholds.healthy_min:
        return thresholds.label_healthy
    if score >= thresholds.at_risk_min:
        return thresholds.label_at_risk
    return thresholds.label_critical


def classify_risk_series(
    health_scores: Iterable[float],
    thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
) -> pd.Series:
    """Classify a sequence of 0-100 health scores into risk category labels."""
    return pd.Series(
        [classify_risk(score, thresholds=thresholds) for score in health_scores],
        name="risk_category",
    )

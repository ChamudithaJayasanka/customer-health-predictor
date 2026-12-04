"""Customer health scoring and risk classification package."""

from src.health.health_score import (
    DEFAULT_HEALTH_BENCHMARKS,
    DEFAULT_HEALTH_WEIGHTS,
    HealthBenchmarks,
    HealthScoreResult,
    HealthScoreWeights,
    calculate_customer_health,
    score_customers_dataframe,
)
from src.health.risk_classifier import (
    DEFAULT_RISK_THRESHOLDS,
    RiskThresholds,
    classify_risk,
    classify_risk_series,
)
from src.health.scoring import (
    churn_probability_to_health_score,
    classify_health_status,
    score_probabilities_array,
)

__all__ = [
    "DEFAULT_HEALTH_BENCHMARKS",
    "DEFAULT_HEALTH_WEIGHTS",
    "DEFAULT_RISK_THRESHOLDS",
    "HealthBenchmarks",
    "HealthScoreResult",
    "HealthScoreWeights",
    "RiskThresholds",
    "calculate_customer_health",
    "churn_probability_to_health_score",
    "classify_health_status",
    "classify_risk",
    "classify_risk_series",
    "score_customers_dataframe",
    "score_probabilities_array",
]

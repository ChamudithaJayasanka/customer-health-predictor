"""Independent Customer Health Scoring Engine (TASK 07).

Calculates a transparent, multi-factor 0-100 customer health score that is
distinct from the raw ML churn probability while incorporating it as one
weighted component alongside observable product engagement, usage momentum,
support friction, and billing health.

Scoring Formula (each component normalized to [0, 100]):
    1. retention_confidence = 100 * (1 - churn_probability)
    2. login_activity       = 100 * min(monthly_logins / max_monthly_logins, 1.0)
    3. active_days_score    = 100 * (active_days / 30.0)
    4. feature_adoption     = 100 * feature_adoption
    5. usage_trend          = 100 * clip((usage_change_pct + 50) / 100, 0, 1)
    6. support_health       = 100 * max(1 - support_tickets_30d / max_tickets, 0)
    7. billing_health       = 100 * max(1 - payment_failures_90d / max_failures, 0)

    health_score = sum(weight_i * component_i), bounded in [0.0, 100.0].

Limitations:
    - Weights and reference caps are domain-configured heuristics rather than
      empirically optimized survival weights; organizations should calibrate
      them against historical retention and expansion outcomes.
    - Linearly additive weighting means strong engagement can partially offset
      severe billing friction unless paired with targeted retention rules.
    - Reflects a point-in-time snapshot rather than multi-quarter trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from src.health.risk_classifier import (
    DEFAULT_RISK_THRESHOLDS,
    RiskThresholds,
    classify_risk,
)


@dataclass(frozen=True)
class HealthScoreWeights:
    """Configurable component weights (must be >= 0 and sum to 1.0)."""

    churn_probability: float = 0.30
    login_activity: float = 0.15
    active_days: float = 0.15
    feature_adoption: float = 0.15
    usage_trend: float = 0.10
    support_activity: float = 0.075
    payment_failures: float = 0.075

    def __post_init__(self) -> None:
        values = (
            self.churn_probability,
            self.login_activity,
            self.active_days,
            self.feature_adoption,
            self.usage_trend,
            self.support_activity,
            self.payment_failures,
        )
        if any((not math.isfinite(w)) or w < 0.0 for w in values):
            raise ValueError("All health score weights must be finite non-negative numbers.")
        total = sum(values)
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"Health score weights must sum to 1.0, got {total:.6f}.")


@dataclass(frozen=True)
class HealthBenchmarks:
    """Reference caps used to normalize raw SaaS activity counts to 0-100."""

    max_monthly_logins: float = 60.0
    max_active_days: float = 30.0
    usage_trend_min_pct: float = -50.0
    usage_trend_max_pct: float = 50.0
    max_support_tickets: float = 6.0
    max_payment_failures: float = 3.0


@dataclass(frozen=True)
class HealthScoreResult:
    """Transparent per-customer health score output with sub-score breakdown."""

    health_score: float
    risk_category: str
    component_scores: dict[str, float]


DEFAULT_HEALTH_WEIGHTS = HealthScoreWeights()
DEFAULT_HEALTH_BENCHMARKS = HealthBenchmarks()


def _validate_numeric(name: str, value: float, min_val: float | None = None, max_val: float | None = None) -> float:
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"'{name}' must be a finite number, got {value}.")
    if min_val is not None and num < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}, got {num}.")
    if max_val is not None and num > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}, got {num}.")
    return num


def calculate_customer_health(
    churn_probability: float,
    monthly_logins: float,
    active_days: float,
    feature_adoption: float,
    usage_change_pct: float,
    support_tickets_30d: float,
    payment_failures_90d: float,
    weights: HealthScoreWeights = DEFAULT_HEALTH_WEIGHTS,
    benchmarks: HealthBenchmarks = DEFAULT_HEALTH_BENCHMARKS,
    thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
) -> HealthScoreResult:
    """Compute a 0-100 customer health score, component sub-scores, and risk tier."""
    p_churn = _validate_numeric("churn_probability", churn_probability, 0.0, 1.0)
    logins = _validate_numeric("monthly_logins", monthly_logins, 0.0)
    days = _validate_numeric("active_days", active_days, 0.0, benchmarks.max_active_days)
    adoption = _validate_numeric("feature_adoption", feature_adoption, 0.0, 1.0)
    usage_pct = _validate_numeric("usage_change_pct", usage_change_pct, -100.0)
    tickets = _validate_numeric("support_tickets_30d", support_tickets_30d, 0.0)
    failures = _validate_numeric("payment_failures_90d", payment_failures_90d, 0.0)

    # Compute normalized 0-100 sub-scores
    retention_score = (1.0 - p_churn) * 100.0
    login_score = min(logins / benchmarks.max_monthly_logins, 1.0) * 100.0
    active_days_score = min(days / benchmarks.max_active_days, 1.0) * 100.0
    adoption_score = adoption * 100.0

    trend_span = benchmarks.usage_trend_max_pct - benchmarks.usage_trend_min_pct
    trend_norm = (usage_pct - benchmarks.usage_trend_min_pct) / trend_span
    usage_trend_score = float(np.clip(trend_norm, 0.0, 1.0)) * 100.0

    support_score = max(1.0 - (tickets / benchmarks.max_support_tickets), 0.0) * 100.0
    billing_score = max(1.0 - (failures / benchmarks.max_payment_failures), 0.0) * 100.0

    weighted_score = (
        weights.churn_probability * retention_score
        + weights.login_activity * login_score
        + weights.active_days * active_days_score
        + weights.feature_adoption * adoption_score
        + weights.usage_trend * usage_trend_score
        + weights.support_activity * support_score
        + weights.payment_failures * billing_score
    )
    final_score = round(float(np.clip(weighted_score, 0.0, 100.0)), 2)
    risk_category = classify_risk(final_score, thresholds=thresholds)

    components = {
        "retention_confidence": round(retention_score, 2),
        "login_activity": round(login_score, 2),
        "active_days": round(active_days_score, 2),
        "feature_adoption": round(adoption_score, 2),
        "usage_trend": round(usage_trend_score, 2),
        "support_health": round(support_score, 2),
        "billing_health": round(billing_score, 2),
    }

    return HealthScoreResult(
        health_score=final_score,
        risk_category=risk_category,
        component_scores=components,
    )


def score_customers_dataframe(
    df: pd.DataFrame,
    churn_probabilities: Iterable[float],
    weights: HealthScoreWeights = DEFAULT_HEALTH_WEIGHTS,
    benchmarks: HealthBenchmarks = DEFAULT_HEALTH_BENCHMARKS,
    thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
    include_components: bool = False,
) -> pd.DataFrame:
    """Append ``churn_probability``, ``health_score``, and ``risk_category`` to a DataFrame."""
    probs = list(churn_probabilities)
    if len(probs) != len(df):
        raise ValueError(
            f"Length mismatch: df has {len(df)} rows, churn_probabilities has {len(probs)} items."
        )

    required = [
        "monthly_logins",
        "active_days",
        "feature_adoption",
        "usage_change_pct",
        "support_tickets_30d",
        "payment_failures_90d",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for health scoring: {missing}")

    results = [
        calculate_customer_health(
            churn_probability=prob,
            monthly_logins=row["monthly_logins"],
            active_days=row["active_days"],
            feature_adoption=row["feature_adoption"],
            usage_change_pct=row["usage_change_pct"],
            support_tickets_30d=row["support_tickets_30d"],
            payment_failures_90d=row["payment_failures_90d"],
            weights=weights,
            benchmarks=benchmarks,
            thresholds=thresholds,
        )
        for (_, row), prob in zip(df.iterrows(), probs)
    ]

    out = df.copy()
    out["churn_probability"] = [round(float(p), 4) for p in probs]
    out["health_score"] = [r.health_score for r in results]
    out["risk_category"] = [r.risk_category for r in results]

    if include_components:
        comp_df = pd.DataFrame([r.component_scores for r in results], index=out.index)
        comp_df = comp_df.add_prefix("score_")
        out = pd.concat([out, comp_df], axis=1)

    return out

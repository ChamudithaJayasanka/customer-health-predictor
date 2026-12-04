"""Unit tests for the Customer Health Scoring Engine & Risk Classifier (TASK 07)."""

from __future__ import annotations

import math

import pytest

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.health.health_score import (
    HealthScoreWeights,
    calculate_customer_health,
    score_customers_dataframe,
)
from src.health.risk_classifier import RiskThresholds, classify_risk, classify_risk_series
from src.models.registry import load_artifact
from src.models.train import MODEL_ARTIFACT_FILENAME


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "Critical"),
        (39.0, "Critical"),
        (39.99, "Critical"),
        (40.0, "At Risk"),
        (55.5, "At Risk"),
        (69.0, "At Risk"),
        (69.99, "At Risk"),
        (70.0, "Healthy"),
        (85.0, "Healthy"),
        (100.0, "Healthy"),
    ],
)
def test_risk_classifier_boundary_values(score: float, expected: str) -> None:
    """Default thresholds classify exact boundary values correctly."""
    assert classify_risk(score) == expected


@pytest.mark.parametrize("bad_score", [-0.01, -10.0, 100.01, 150.0, float("nan"), float("inf")])
def test_risk_classifier_rejects_invalid_scores(bad_score: float) -> None:
    """Out-of-range and non-finite scores raise ValueError."""
    with pytest.raises(ValueError):
        classify_risk(bad_score)


def test_custom_risk_thresholds() -> None:
    """Custom risk thresholds override defaults cleanly and reject invalid cutoffs."""
    custom = RiskThresholds(healthy_min=80.0, at_risk_min=50.0)
    assert classify_risk(80.0, thresholds=custom) == "Healthy"
    assert classify_risk(75.0, thresholds=custom) == "At Risk"
    assert classify_risk(49.9, thresholds=custom) == "Critical"

    series = classify_risk_series([20.0, 60.0, 90.0], thresholds=custom)
    assert list(series) == ["Critical", "At Risk", "Healthy"]

    with pytest.raises(ValueError):
        RiskThresholds(healthy_min=40.0, at_risk_min=70.0)


def test_health_score_extremes_and_distinction_from_churn_prob() -> None:
    """Perfect customer scores 100, worst scores 0, and score differs from (1 - p)*100."""
    perfect = calculate_customer_health(
        churn_probability=0.0,
        monthly_logins=60,
        active_days=30,
        feature_adoption=1.0,
        usage_change_pct=50.0,
        support_tickets_30d=0,
        payment_failures_90d=0,
    )
    assert perfect.health_score == 100.0
    assert perfect.risk_category == "Healthy"

    worst = calculate_customer_health(
        churn_probability=1.0,
        monthly_logins=0,
        active_days=0,
        feature_adoption=0.0,
        usage_change_pct=-100.0,
        support_tickets_30d=10,
        payment_failures_90d=5,
    )
    assert worst.health_score == 0.0
    assert worst.risk_category == "Critical"

    # Same churn_probability=0.50 (naive score=50), but strong usage yields higher health score
    mixed = calculate_customer_health(
        churn_probability=0.50,
        monthly_logins=60,
        active_days=28,
        feature_adoption=0.90,
        usage_change_pct=30.0,
        support_tickets_30d=0,
        payment_failures_90d=0,
    )
    assert mixed.health_score != 50.0
    assert mixed.health_score > 70.0
    assert mixed.risk_category == "Healthy"


def test_configurable_weights_validation() -> None:
    """Weights must be non-negative and sum to 1.0."""
    custom_weights = HealthScoreWeights(
        churn_probability=0.50,
        login_activity=0.10,
        active_days=0.10,
        feature_adoption=0.10,
        usage_trend=0.10,
        support_activity=0.05,
        payment_failures=0.05,
    )
    res = calculate_customer_health(
        churn_probability=0.20,
        monthly_logins=30,
        active_days=15,
        feature_adoption=0.50,
        usage_change_pct=0.0,
        support_tickets_30d=0,
        payment_failures_90d=0,
        weights=custom_weights,
    )
    assert 0.0 <= res.health_score <= 100.0

    with pytest.raises(ValueError):
        HealthScoreWeights(churn_probability=0.90)  # sum > 1.0

    with pytest.raises(ValueError):
        HealthScoreWeights(churn_probability=-0.10, login_activity=0.55)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"churn_probability": -0.1},
        {"churn_probability": 1.2},
        {"churn_probability": math.nan},
        {"monthly_logins": -5},
        {"active_days": -1},
        {"active_days": 31},
        {"feature_adoption": -0.05},
        {"feature_adoption": 1.05},
        {"usage_change_pct": -150.0},
        {"support_tickets_30d": -2},
        {"payment_failures_90d": -1},
    ],
)
def test_invalid_customer_inputs_raise_value_error(kwargs: dict) -> None:
    """Invalid feature values are rejected cleanly with ValueError."""
    base = {
        "churn_probability": 0.2,
        "monthly_logins": 20,
        "active_days": 15,
        "feature_adoption": 0.6,
        "usage_change_pct": 5.0,
        "support_tickets_30d": 1,
        "payment_failures_90d": 0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        calculate_customer_health(**base)


def test_batch_dataframe_scoring_with_trained_model() -> None:
    """Batch scoring integrates cleanly with persisted churn_model.joblib."""
    model = load_artifact(MODEL_ARTIFACT_FILENAME)
    df = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True).head(25)
    probs = model.predict_proba(df.drop(columns=["churn"]))[:, 1]

    scored = score_customers_dataframe(df, probs, include_components=True)
    assert len(scored) == 25
    assert {"churn_probability", "health_score", "risk_category"}.issubset(scored.columns)
    assert scored["health_score"].between(0.0, 100.0).all()
    assert set(scored["risk_category"].unique()).issubset({"Healthy", "At Risk", "Critical"})
    assert "score_retention_confidence" in scored.columns

"""Unit tests for the Customer Retention Recommendation Engine (TASK 08)."""

from __future__ import annotations

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.health.health_score import score_customers_dataframe
from src.models.registry import load_artifact
from src.models.train import MODEL_ARTIFACT_FILENAME
from src.recommendations.action_catalog import PRIORITY_RANK
from src.recommendations.recommendation_service import RecommendationService
from src.recommendations.rule_engine import RecommendationRulesConfig


def _healthy_customer() -> dict:
    return {
        "customer_id": "CUST_HEALTHY",
        "monthly_logins": 45,
        "active_days": 22,
        "days_since_last_login": 1,
        "feature_adoption": 0.78,
        "support_tickets_30d": 0,
        "payment_failures_90d": 0,
        "usage_change_pct": 12.0,
        "health_score": 88.0,
        "churn_probability": 0.05,
        "risk_category": "Healthy",
    }


def test_healthy_customer_gets_baseline_monitoring_action() -> None:
    """Healthy customer with no triggered risk rules receives Low-priority baseline action."""
    service = RecommendationService()
    report = service.recommend_for_customer(_healthy_customer())

    assert report.triggered_signals == ()
    assert len(report.recommendations) == 1
    assert report.recommendations[0].action_id == "HEALTHY_MONITOR_EXPAND"
    assert report.recommendations[0].priority == "Low"


def test_individual_rules_trigger_expected_actions() -> None:
    """Each single risk condition triggers its exact expected playbook."""
    service = RecommendationService()

    cases = [
        ({"monthly_logins": 6, "active_days": 4}, "RE_ENGAGEMENT_CAMPAIGN", "low_login_frequency"),
        ({"feature_adoption": 0.25}, "ONBOARDING_PRODUCT_TRAINING", "low_feature_adoption"),
        ({"support_tickets_30d": 4}, "CUSTOMER_SUCCESS_FOLLOW_UP", "frequent_support_tickets"),
        ({"payment_failures_90d": 1}, "BILLING_ASSISTANCE", "payment_failures"),
        ({"usage_change_pct": -25.0}, "ENGAGEMENT_REVIEW", "declining_usage"),
    ]

    for overrides, expected_action_id, expected_signal in cases:
        record = _healthy_customer()
        record.update(overrides)
        report = service.recommend_for_customer(record)
        assert expected_signal in report.triggered_signals
        action_ids = [r.action_id for r in report.recommendations]
        assert expected_action_id in action_ids
        # Every recommendation carries a non-empty rationale and risk signal
        for rec in report.recommendations:
            assert rec.rationale
            assert rec.risk_signal


def test_multiple_risk_factors_trigger_priority_intervention_and_no_duplicates() -> None:
    """Multiple simultaneous risk signals trigger Priority CS Intervention without duplicates."""
    service = RecommendationService()
    at_risk = _healthy_customer()
    at_risk.update(
        {
            "customer_id": "CUST_MULTI_RISK",
            "monthly_logins": 4,
            "active_days": 2,
            "days_since_last_login": 20,
            "feature_adoption": 0.18,
            "support_tickets_30d": 5,
            "payment_failures_90d": 2,
            "usage_change_pct": -45.0,
            "health_score": 21.5,
            "churn_probability": 0.82,
            "risk_category": "Critical",
        }
    )

    report = service.recommend_for_customer(at_risk)
    action_ids = [r.action_id for r in report.recommendations]

    # No duplicates
    assert len(action_ids) == len(set(action_ids))
    # All 6 risk playbooks triggered
    assert "PRIORITY_CSM_INTERVENTION" in action_ids
    assert "RE_ENGAGEMENT_CAMPAIGN" in action_ids
    assert "ONBOARDING_PRODUCT_TRAINING" in action_ids
    assert "CUSTOMER_SUCCESS_FOLLOW_UP" in action_ids
    assert "BILLING_ASSISTANCE" in action_ids
    assert "ENGAGEMENT_REVIEW" in action_ids

    # Sorted by priority (Critical -> High -> Medium -> Low)
    ranks = [PRIORITY_RANK[r.priority] for r in report.recommendations]
    assert ranks == sorted(ranks)
    assert report.recommendations[0].priority == "Critical"

    # Structured dict serialization works cleanly
    payload = report.to_dict()
    assert payload["customer_id"] == "CUST_MULTI_RISK"
    assert len(payload["recommendations"]) == 6


def test_configurable_rules_thresholds() -> None:
    """Custom RecommendationRulesConfig changes trigger sensitivity as expected."""
    strict_rules = RecommendationRulesConfig(
        low_feature_adoption_threshold=0.85,
        frequent_tickets_threshold=1,
    )
    service = RecommendationService(rules_config=strict_rules)
    record = _healthy_customer()
    record["support_tickets_30d"] = 1
    report = service.recommend_for_customer(record)

    action_ids = {r.action_id for r in report.recommendations}
    assert "ONBOARDING_PRODUCT_TRAINING" in action_ids
    assert "CUSTOMER_SUCCESS_FOLLOW_UP" in action_ids
    assert "PRIORITY_CSM_INTERVENTION" in action_ids


def test_batch_dataframe_enrichment_with_scored_customers() -> None:
    """RecommendationService enriches scored DataFrames end-to-end."""
    model = load_artifact(MODEL_ARTIFACT_FILENAME)
    raw_df = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True).head(20)
    probs = model.predict_proba(raw_df.drop(columns=["churn"]))[:, 1]
    scored = score_customers_dataframe(raw_df, probs)

    service = RecommendationService()
    enriched = service.attach_recommendations_to_dataframe(scored)

    assert len(enriched) == 20
    expected_cols = {
        "triggered_signals",
        "recommendation_count",
        "top_priority",
        "recommended_actions",
        "recommendation_details",
    }
    assert expected_cols.issubset(enriched.columns)
    assert (enriched["recommendation_count"] >= 1).all()

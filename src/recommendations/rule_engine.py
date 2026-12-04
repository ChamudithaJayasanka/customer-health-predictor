"""Configurable Rule Engine for SaaS Customer Retention Actions (TASK 08).

Evaluates transparent business rules over customer behavioral, support,
billing, and risk metrics to produce deduplicated, prioritized recommendations
with explicit risk signals and human-readable rationales.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from src.recommendations.action_catalog import (
    DEFAULT_ACTION_CATALOG,
    PRIORITY_RANK,
    ActionTemplate,
    RecommendationItem,
)


@dataclass(frozen=True)
class RecommendationRulesConfig:
    """Configurable business thresholds governing retention rule triggers."""

    low_logins_threshold: float = 15.0
    low_active_days_threshold: float = 7.0
    inactivity_days_threshold: float = 14.0
    low_feature_adoption_threshold: float = 0.40
    frequent_tickets_threshold: int = 3
    severe_tickets_threshold: int = 5
    payment_failures_threshold: int = 1
    severe_payment_failures_threshold: int = 2
    declining_usage_pct_threshold: float = -15.0
    severe_declining_usage_pct_threshold: float = -35.0
    multi_risk_min_signals: int = 2


DEFAULT_RULES_CONFIG = RecommendationRulesConfig()


def _build_item(
    catalog: Mapping[str, ActionTemplate],
    action_id: str,
    priority: str,
    risk_signal: str,
    rationale: str,
) -> RecommendationItem:
    template = catalog[action_id]
    return RecommendationItem(
        action_id=template.action_id,
        title=template.title,
        category=template.category,
        priority=priority,
        risk_signal=risk_signal,
        rationale=rationale,
        owner_team=template.owner_team,
    )


def _deduplicate_and_sort(items: list[RecommendationItem]) -> list[RecommendationItem]:
    """Remove duplicate action_ids (keeping highest priority) and sort by priority."""
    best_by_id: dict[str, RecommendationItem] = {}
    for item in items:
        existing = best_by_id.get(item.action_id)
        if existing is None or PRIORITY_RANK[item.priority] < PRIORITY_RANK[existing.priority]:
            best_by_id[item.action_id] = item
    return sorted(best_by_id.values(), key=lambda x: (PRIORITY_RANK[x.priority], x.action_id))


def evaluate_retention_rules(
    customer: Mapping[str, Any],
    rules: RecommendationRulesConfig = DEFAULT_RULES_CONFIG,
    catalog: Mapping[str, ActionTemplate] = DEFAULT_ACTION_CATALOG,
) -> tuple[list[str], list[RecommendationItem]]:
    """Evaluate all configured retention rules for a single customer record.

    Args:
        customer: Mapping containing customer metrics (e.g., ``monthly_logins``,
            ``active_days``, ``feature_adoption``, ``support_tickets_30d``,
            ``payment_failures_90d``, ``usage_change_pct``, ``days_since_last_login``).
        rules: Configurable business rule thresholds.
        catalog: Action playbook catalog.

    Returns:
        Tuple of ``(triggered_signals, deduplicated_sorted_recommendations)``.
    """
    triggered_signals: list[str] = []
    recommendations: list[RecommendationItem] = []

    monthly_logins = float(customer.get("monthly_logins", 0.0))
    active_days = float(customer.get("active_days", 0.0))
    days_since_login = float(customer.get("days_since_last_login", 0.0))
    feature_adoption = float(customer.get("feature_adoption", 1.0))
    support_tickets = int(customer.get("support_tickets_30d", 0))
    payment_failures = int(customer.get("payment_failures_90d", 0))
    usage_change_pct = float(customer.get("usage_change_pct", 0.0))
    risk_category = str(customer.get("risk_category", ""))

    # Rule 1: Low login frequency / inactivity -> Personalized re-engagement campaign
    if (
        monthly_logins < rules.low_logins_threshold
        or active_days <= rules.low_active_days_threshold
        or days_since_login >= rules.inactivity_days_threshold
    ):
        signal = "low_login_frequency"
        triggered_signals.append(signal)
        priority = "High" if (active_days == 0 or days_since_login >= 30) else "Medium"
        rationale = (
            f"Low product activity detected: {monthly_logins:.0f} monthly logins, "
            f"{active_days:.0f} active days, and {days_since_login:.0f} days since last login."
        )
        recommendations.append(
            _build_item(catalog, "RE_ENGAGEMENT_CAMPAIGN", priority, signal, rationale)
        )

    # Rule 2: Low feature adoption -> Onboarding and product training
    if feature_adoption < rules.low_feature_adoption_threshold:
        signal = "low_feature_adoption"
        triggered_signals.append(signal)
        priority = "High" if feature_adoption < 0.20 else "Medium"
        rationale = (
            f"Feature adoption is {feature_adoption:.2f}, below the "
            f"{rules.low_feature_adoption_threshold:.2f} target threshold."
        )
        recommendations.append(
            _build_item(catalog, "ONBOARDING_PRODUCT_TRAINING", priority, signal, rationale)
        )

    # Rule 3: Frequent support tickets -> Customer success follow-up
    if support_tickets >= rules.frequent_tickets_threshold:
        signal = "frequent_support_tickets"
        triggered_signals.append(signal)
        priority = "Critical" if support_tickets >= rules.severe_tickets_threshold else "High"
        rationale = (
            f"Account opened {support_tickets} support tickets in the last 30 days "
            f"(threshold: >= {rules.frequent_tickets_threshold})."
        )
        recommendations.append(
            _build_item(catalog, "CUSTOMER_SUCCESS_FOLLOW_UP", priority, signal, rationale)
        )

    # Rule 4: Payment failures -> Billing assistance
    if payment_failures >= rules.payment_failures_threshold:
        signal = "payment_failures"
        triggered_signals.append(signal)
        priority = "Critical" if payment_failures >= rules.severe_payment_failures_threshold else "High"
        rationale = (
            f"Account recorded {payment_failures} payment failure(s) in the last 90 days "
            f"(threshold: >= {rules.payment_failures_threshold})."
        )
        recommendations.append(
            _build_item(catalog, "BILLING_ASSISTANCE", priority, signal, rationale)
        )

    # Rule 5: Declining usage -> Engagement review
    if usage_change_pct <= rules.declining_usage_pct_threshold:
        signal = "declining_usage"
        triggered_signals.append(signal)
        priority = "High" if usage_change_pct <= rules.severe_declining_usage_pct_threshold else "Medium"
        rationale = (
            f"Usage contracted by {usage_change_pct:.1f}% month-over-month "
            f"(threshold: <= {rules.declining_usage_pct_threshold:.1f}%)."
        )
        recommendations.append(
            _build_item(catalog, "ENGAGEMENT_REVIEW", priority, signal, rationale)
        )

    # Rule 6: Multiple risk factors (or Critical health tier) -> Priority CS intervention
    if len(triggered_signals) >= rules.multi_risk_min_signals or risk_category == "Critical":
        signal = "multiple_risk_factors"
        triggered_signals.append(signal)
        factors_list = ", ".join(s for s in triggered_signals if s != signal) or "critical_health_score"
        rationale = (
            f"Multiple concurrent risk indicators triggered ({factors_list}); "
            "immediate coordinated Customer Success intervention recommended."
        )
        recommendations.append(
            _build_item(catalog, "PRIORITY_CSM_INTERVENTION", "Critical", signal, rationale)
        )

    # Default healthy action when no risk rules fired
    if not recommendations:
        recommendations.append(
            _build_item(
                catalog,
                "HEALTHY_MONITOR_EXPAND",
                "Low",
                "no_active_risk_signals",
                "No behavioral, support, or billing risk thresholds were breached.",
            )
        )

    return triggered_signals, _deduplicate_and_sort(recommendations)

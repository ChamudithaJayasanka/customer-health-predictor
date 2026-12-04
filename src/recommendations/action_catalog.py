"""Retention Action Catalog & Structured Recommendation Schemas (TASK 08).

Defines transparent, reusable retention playbooks and structured output
dataclasses for customer-level and batch recommendations.

Note: Recommendations are heuristic retention actions triggered by observed
usage and billing risk signals. They are operational guidance and should not
be treated as proven causal interventions without real-world A/B testing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PRIORITY_RANK: dict[str, int] = {
    "Critical": 1,
    "High": 2,
    "Medium": 3,
    "Low": 4,
}


@dataclass(frozen=True)
class ActionTemplate:
    """Standard retention playbook entry in the action catalog."""

    action_id: str
    title: str
    category: str
    description: str
    default_priority: str
    owner_team: str


@dataclass(frozen=True)
class RecommendationItem:
    """A single structured retention recommendation for a customer."""

    action_id: str
    title: str
    category: str
    priority: str
    risk_signal: str
    rationale: str
    owner_team: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CustomerRecommendationReport:
    """Structured retention recommendation output for one customer account."""

    customer_id: str
    risk_category: str
    health_score: float | None
    churn_probability: float | None
    triggered_signals: tuple[str, ...]
    recommendations: tuple[RecommendationItem, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full customer recommendation report to a dictionary."""
        return {
            "customer_id": self.customer_id,
            "risk_category": self.risk_category,
            "health_score": self.health_score,
            "churn_probability": self.churn_probability,
            "triggered_signals": list(self.triggered_signals),
            "recommendations": [r.to_dict() for r in self.recommendations],
        }

    def summary_actions(self) -> str:
        """Compact semicolon-separated summary of recommended action titles."""
        return "; ".join(f"[{r.priority}] {r.title}" for r in self.recommendations)


DEFAULT_ACTION_CATALOG: dict[str, ActionTemplate] = {
    "RE_ENGAGEMENT_CAMPAIGN": ActionTemplate(
        action_id="RE_ENGAGEMENT_CAMPAIGN",
        title="Personalized Re-Engagement Campaign",
        category="Re-Engagement",
        description=(
            "Launch a targeted re-engagement sequence highlighting unused workflows "
            "and recent product improvements to bring inactive users back."
        ),
        default_priority="Medium",
        owner_team="Lifecycle Marketing",
    ),
    "ONBOARDING_PRODUCT_TRAINING": ActionTemplate(
        action_id="ONBOARDING_PRODUCT_TRAINING",
        title="Onboarding & Product Training",
        category="Enablement",
        description=(
            "Schedule a guided onboarding refresh or role-based product training "
            "session to expand adoption of core features."
        ),
        default_priority="Medium",
        owner_team="Customer Education",
    ),
    "CUSTOMER_SUCCESS_FOLLOW_UP": ActionTemplate(
        action_id="CUSTOMER_SUCCESS_FOLLOW_UP",
        title="Customer Success Follow-Up",
        category="Support Escalation",
        description=(
            "Conduct a proactive Customer Success follow-up to review recent "
            "support tickets, resolve recurring blockers, and restore confidence."
        ),
        default_priority="High",
        owner_team="Customer Success",
    ),
    "BILLING_ASSISTANCE": ActionTemplate(
        action_id="BILLING_ASSISTANCE",
        title="Billing Assistance & Payment Recovery",
        category="Billing",
        description=(
            "Reach out with proactive billing assistance, payment method update "
            "links, or flexible invoicing options to prevent involuntary churn."
        ),
        default_priority="High",
        owner_team="Billing & Finance Ops",
    ),
    "ENGAGEMENT_REVIEW": ActionTemplate(
        action_id="ENGAGEMENT_REVIEW",
        title="Account Engagement Review",
        category="Account Health",
        description=(
            "Run a structured engagement review with account stakeholders to "
            "diagnose declining usage trends and realign product goals."
        ),
        default_priority="Medium",
        owner_team="Customer Success",
    ),
    "PRIORITY_CSM_INTERVENTION": ActionTemplate(
        action_id="PRIORITY_CSM_INTERVENTION",
        title="Priority Customer Success Intervention",
        category="Executive Escalation",
        description=(
            "Escalate to a senior Customer Success Manager for an immediate "
            "multi-signal recovery plan and executive check-in."
        ),
        default_priority="Critical",
        owner_team="Senior Customer Success",
    ),
    "HEALTHY_MONITOR_EXPAND": ActionTemplate(
        action_id="HEALTHY_MONITOR_EXPAND",
        title="Routine Monitoring & Expansion Check-In",
        category="Growth",
        description=(
            "Maintain standard quarterly business reviews and evaluate seat "
            "expansion, tier upgrade, or advocacy opportunities."
        ),
        default_priority="Low",
        owner_team="Account Management",
    ),
}

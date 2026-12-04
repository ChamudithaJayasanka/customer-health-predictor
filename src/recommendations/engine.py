"""Customer retention recommendation interface (placeholder)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetentionAction:
    """Structured retention recommendation for a customer account."""

    priority: str
    category: str
    action: str


def recommend_actions(health_status: str) -> list[RetentionAction]:
    """Return baseline placeholder retention actions for a health tier.

    Full rule-based / feature-attribution recommendations will be expanded in
    a later phase.
    """
    if health_status == "Critical":
        return [
            RetentionAction(
                priority="High",
                category="Executive Outreach",
                action="Assign CSM for immediate outreach and account recovery plan.",
            )
        ]
    if health_status == "At Risk":
        return [
            RetentionAction(
                priority="Medium",
                category="Engagement",
                action="Schedule product check-in and share targeted feature enablement resources.",
            )
        ]
    return [
        RetentionAction(
            priority="Low",
            category="Expansion",
            action="Monitor health metrics and evaluate upsell or advocacy opportunities.",
        )
    ]

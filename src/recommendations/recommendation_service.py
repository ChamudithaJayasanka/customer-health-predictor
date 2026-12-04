"""High-Level Customer Retention Recommendation Service (TASK 08).

Orchestrates rule evaluation for single customer accounts and batch DataFrames,
returning structured ``CustomerRecommendationReport`` objects or enriched
DataFrames ready for downstream analytics and dashboards.
"""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from src.recommendations.action_catalog import (
    DEFAULT_ACTION_CATALOG,
    ActionTemplate,
    CustomerRecommendationReport,
)
from src.recommendations.rule_engine import (
    DEFAULT_RULES_CONFIG,
    RecommendationRulesConfig,
    evaluate_retention_rules,
)


class RecommendationService:
    """Configurable service generating structured retention recommendations."""

    def __init__(
        self,
        rules_config: RecommendationRulesConfig = DEFAULT_RULES_CONFIG,
        catalog: Mapping[str, ActionTemplate] = DEFAULT_ACTION_CATALOG,
    ) -> None:
        self.rules_config = rules_config
        self.catalog = catalog

    def recommend_for_customer(
        self,
        customer: Mapping[str, Any],
    ) -> CustomerRecommendationReport:
        """Generate a structured recommendation report for a single customer."""
        signals, items = evaluate_retention_rules(
            customer=customer,
            rules=self.rules_config,
            catalog=self.catalog,
        )

        health_val = customer.get("health_score")
        prob_val = customer.get("churn_probability")

        return CustomerRecommendationReport(
            customer_id=str(customer.get("customer_id", "UNKNOWN")),
            risk_category=str(customer.get("risk_category", "Unclassified")),
            health_score=round(float(health_val), 2) if health_val is not None and pd.notna(health_val) else None,
            churn_probability=round(float(prob_val), 4) if prob_val is not None and pd.notna(prob_val) else None,
            triggered_signals=tuple(signals),
            recommendations=tuple(items),
        )

    def recommend_for_dataframe(
        self,
        df: pd.DataFrame,
    ) -> list[CustomerRecommendationReport]:
        """Generate structured recommendation reports for every row in a DataFrame."""
        return [self.recommend_for_customer(row) for row in df.to_dict(orient="records")]

    def attach_recommendations_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` enriched with structured recommendation columns."""
        reports = self.recommend_for_dataframe(df)
        out = df.copy()
        out["triggered_signals"] = [", ".join(r.triggered_signals) or "none" for r in reports]
        out["recommendation_count"] = [len(r.recommendations) for r in reports]
        out["top_priority"] = [r.recommendations[0].priority for r in reports]
        out["recommended_actions"] = [r.summary_actions() for r in reports]
        out["recommendation_details"] = [[item.to_dict() for item in r.recommendations] for r in reports]
        return out

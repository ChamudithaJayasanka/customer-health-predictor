"""Retention recommendation engine package."""

from src.recommendations.action_catalog import (
    DEFAULT_ACTION_CATALOG,
    PRIORITY_RANK,
    ActionTemplate,
    CustomerRecommendationReport,
    RecommendationItem,
)
from src.recommendations.engine import RetentionAction, recommend_actions
from src.recommendations.recommendation_service import RecommendationService
from src.recommendations.rule_engine import (
    DEFAULT_RULES_CONFIG,
    RecommendationRulesConfig,
    evaluate_retention_rules,
)

__all__ = [
    "ActionTemplate",
    "CustomerRecommendationReport",
    "DEFAULT_ACTION_CATALOG",
    "DEFAULT_RULES_CONFIG",
    "PRIORITY_RANK",
    "RecommendationItem",
    "RecommendationRulesConfig",
    "RecommendationService",
    "RetentionAction",
    "evaluate_retention_rules",
    "recommend_actions",
]

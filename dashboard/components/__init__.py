"""Reusable UI components for the Streamlit dashboard."""

from dashboard.components.charts import (
    plot_churn_vs_health_scatter,
    plot_confusion_matrix_heatmap,
    plot_customer_health_components,
    plot_feature_importance_bars,
    plot_health_by_plan,
    plot_health_score_histogram,
    plot_model_comparison_bars,
    plot_priority_breakdown,
    plot_risk_distribution,
)
from dashboard.components.kpi_cards import render_overview_kpis
from dashboard.components.styles import (
    PLAN_COLORS,
    PRIORITY_COLORS,
    RISK_COLORS,
    badge_html,
    inject_custom_css,
    render_page_header,
)

__all__ = [
    "PLAN_COLORS",
    "PRIORITY_COLORS",
    "RISK_COLORS",
    "badge_html",
    "inject_custom_css",
    "plot_churn_vs_health_scatter",
    "plot_confusion_matrix_heatmap",
    "plot_customer_health_components",
    "plot_feature_importance_bars",
    "plot_health_by_plan",
    "plot_health_score_histogram",
    "plot_model_comparison_bars",
    "plot_priority_breakdown",
    "plot_risk_distribution",
    "render_overview_kpis",
    "render_page_header",
]

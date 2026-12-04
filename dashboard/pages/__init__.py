"""Modular page renderers for the Streamlit SaaS Customer Health dashboard."""

from dashboard.pages.action_evaluation import render_action_evaluation_page
from dashboard.pages.churn_predictions import render_predictions_page
from dashboard.pages.customer_health import render_customer_health_page
from dashboard.pages.model_performance import render_model_performance_page
from dashboard.pages.overview import render_overview_page
from dashboard.pages.recommendations import flatten_recommendations, render_recommendations_page
from dashboard.pages.upload_data import render_upload_page

__all__ = [
    "flatten_recommendations",
    "render_action_evaluation_page",
    "render_customer_health_page",
    "render_model_performance_page",
    "render_overview_page",
    "render_predictions_page",
    "render_recommendations_page",
    "render_upload_page",
]

"""Unit tests for the Streamlit SaaS Customer Health Dashboard (TASK 10)."""

from __future__ import annotations

import plotly.graph_objects as go
import pytest

import app as dashboard_app
from dashboard.components import (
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
from dashboard.pages import (
    flatten_recommendations,
    render_action_evaluation_page,
    render_customer_health_page,
    render_model_performance_page,
    render_overview_page,
    render_predictions_page,
    render_recommendations_page,
    render_upload_page,
)
from src.config import CONFIG
from src.prediction.prediction_service import OUTPUT_RESULT_COLUMNS, PredictionService
from src.utils.io import load_json


@pytest.fixture(scope="module")
def scored_sample_df():
    """Score data/sample/sample_customers.csv using PredictionService."""
    service = PredictionService()
    return service.predict_csv(
        CONFIG.paths.sample_data_dir / "sample_customers.csv",
        include_input_features=True,
        include_details=True,
    )


def test_dashboard_plotly_charts_build_cleanly(scored_sample_df) -> None:
    """All reusable Plotly figure builders return valid Figure objects."""
    figs = [
        plot_risk_distribution(scored_sample_df),
        plot_health_score_histogram(scored_sample_df),
        plot_churn_vs_health_scatter(scored_sample_df),
        plot_health_by_plan(scored_sample_df),
        plot_customer_health_components(scored_sample_df.iloc[0]["health_components"]),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)

    rec_df = flatten_recommendations(scored_sample_df)
    assert not rec_df.empty
    assert isinstance(plot_priority_breakdown(rec_df), go.Figure)


def test_model_performance_charts_from_saved_metrics() -> None:
    """Model performance charts render cleanly from reports/model_metrics.json."""
    metrics = load_json(CONFIG.paths.reports_dir / "model_metrics.json")
    selected = metrics["selected_model"]
    cm = metrics["held_out_test_metrics"]["confusion_matrix"]["matrix"]

    assert isinstance(plot_confusion_matrix_heatmap(cm), go.Figure)
    assert isinstance(plot_model_comparison_bars(metrics["models"]), go.Figure)
    assert isinstance(plot_feature_importance_bars(metrics["models"][selected]["top_features"]), go.Figure)


def test_dashboard_navigation_and_page_renderers_available(scored_sample_df) -> None:
    """App defines all 7 required sections and connects cleanly to PredictionService."""
    assert dashboard_app.NAV_SECTIONS == [
        "Overview",
        "Upload Customer Data",
        "Churn Predictions",
        "Customer Health",
        "Retention Recommendations",
        "Model Performance",
        "Action Evaluation",
    ]
    for fn in (
        render_overview_page,
        render_upload_page,
        render_predictions_page,
        render_customer_health_page,
        render_recommendations_page,
        render_model_performance_page,
        render_action_evaluation_page,
    ):
        assert callable(fn)

    assert set(OUTPUT_RESULT_COLUMNS).issubset(scored_sample_df.columns)

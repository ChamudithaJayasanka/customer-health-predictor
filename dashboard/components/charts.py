"""Reusable Plotly visualizations for the SaaS Customer Health dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.components.styles import PLAN_COLORS, PRIORITY_COLORS, RISK_COLORS

RISK_ORDER = ["Healthy", "At Risk", "Critical"]


def plot_risk_distribution(results_df: pd.DataFrame) -> go.Figure:
    """Donut chart of Healthy / At Risk / Critical customer counts."""
    counts = (
        results_df["risk_category"]
        .value_counts()
        .reindex(RISK_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["risk_category", "customers"]

    fig = px.pie(
        counts,
        names="risk_category",
        values="customers",
        hole=0.52,
        color="risk_category",
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_category": RISK_ORDER},
    )
    fig.update_traces(textposition="inside", textinfo="percent+label", hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>")
    fig.update_layout(
        title="Customer Risk Tier Distribution",
        margin=dict(t=45, b=15, l=15, r=15),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        height=360,
    )
    return fig


def plot_health_score_histogram(results_df: pd.DataFrame) -> go.Figure:
    """Histogram of 0-100 health scores with Critical/At Risk threshold markers."""
    fig = px.histogram(
        results_df,
        x="health_score",
        color="risk_category",
        nbins=25,
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_category": RISK_ORDER},
        labels={"health_score": "Customer Health Score (0–100)", "count": "Customers"},
    )
    fig.add_vline(x=40, line_dash="dash", line_color="#D64550", annotation_text="Critical (<40)", annotation_position="top left")
    fig.add_vline(x=70, line_dash="dash", line_color="#0F9D8A", annotation_text="Healthy (70+)", annotation_position="top right")
    fig.update_layout(
        title="Health Score Distribution",
        barmode="stack",
        margin=dict(t=45, b=35, l=35, r=20),
        legend_title_text="Risk Tier",
        height=360,
    )
    return fig


def plot_churn_vs_health_scatter(results_df: pd.DataFrame) -> go.Figure:
    """Scatter plot comparing ML churn probability against multi-factor health score."""
    hover_cols = [c for c in ["customer_id", "plan_type", "monthly_revenue", "risk_factors"] if c in results_df.columns]
    fig = px.scatter(
        results_df,
        x="churn_probability",
        y="health_score",
        color="risk_category",
        color_discrete_map=RISK_COLORS,
        category_orders={"risk_category": RISK_ORDER},
        hover_data=hover_cols,
        opacity=0.78,
        labels={
            "churn_probability": "Predicted Churn Probability",
            "health_score": "Customer Health Score (0–100)",
        },
    )
    fig.add_hline(y=70, line_dash="dot", line_color="#0F9D8A")
    fig.add_hline(y=40, line_dash="dot", line_color="#D64550")
    fig.update_layout(
        title="Predicted Churn Probability vs. Customer Health Score",
        margin=dict(t=45, b=35, l=35, r=20),
        legend_title_text="Risk Tier",
        height=400,
    )
    return fig


def plot_health_by_plan(results_df: pd.DataFrame) -> go.Figure:
    """Boxplot of health scores across subscription plan tiers."""
    plan_order = [p for p in ["Starter", "Pro", "Enterprise"] if p in results_df["plan_type"].unique()]
    fig = px.box(
        results_df,
        x="plan_type",
        y="health_score",
        color="plan_type",
        color_discrete_map=PLAN_COLORS,
        category_orders={"plan_type": plan_order},
        labels={"plan_type": "Subscription Plan", "health_score": "Health Score (0–100)"},
    )
    fig.update_layout(
        title="Customer Health Score by Subscription Plan",
        showlegend=False,
        margin=dict(t=45, b=35, l=35, r=20),
        height=400,
    )
    return fig


def plot_customer_health_components(component_scores: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of the 7 normalized 0-100 health sub-scores for one customer."""
    df_comp = pd.DataFrame(
        {
            "Component": [k.replace("_", " ").title() for k in component_scores.keys()],
            "Score": list(component_scores.values()),
        }
    )
    colors = ["#0F9D8A" if s >= 70 else ("#E09F3E" if s >= 40 else "#D64550") for s in df_comp["Score"]]
    fig = go.Figure(
        go.Bar(
            x=df_comp["Score"],
            y=df_comp["Component"],
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}" for s in df_comp["Score"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Health Score Component Breakdown (0–100)",
        xaxis=dict(range=[0, 112], title="Sub-Score"),
        yaxis=dict(autorange="reversed"),
        margin=dict(t=45, b=30, l=20, r=30),
        height=340,
    )
    return fig


def plot_confusion_matrix_heatmap(cm_matrix: list[list[int]], title: str = "Held-Out Test Confusion Matrix") -> go.Figure:
    """Interactive Plotly confusion matrix heatmap."""
    z = np.array(cm_matrix)
    fig = px.imshow(
        z,
        text_auto=True,
        color_continuous_scale="Blues",
        x=["Predicted Retained (0)", "Predicted Churned (1)"],
        y=["Actual Retained (0)", "Actual Churned (1)"],
        aspect="auto",
    )
    fig.update_layout(
        title=title,
        coloraxis_showscale=False,
        margin=dict(t=45, b=30, l=30, r=20),
        height=350,
    )
    return fig


def plot_model_comparison_bars(models_dict: dict[str, dict[str, Any]]) -> go.Figure:
    """Grouped bar chart comparing validation ROC-AUC, Precision, Recall, and F1 across models."""
    rows = []
    for name, info in models_dict.items():
        vm = info["validation_metrics"]
        for metric_label, key in [
            ("Val ROC-AUC", "roc_auc"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-Score", "f1_score"),
        ]:
            rows.append({"Model": name, "Metric": metric_label, "Score": vm[key]})

    df_plot = pd.DataFrame(rows)
    fig = px.bar(
        df_plot,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=["#0F9D8A", "#2563EB", "#E76F51"],
    )
    fig.update_layout(
        title="Validation Metric Comparison Across Candidate Models",
        yaxis=dict(range=[0, 1.08]),
        margin=dict(t=45, b=30, l=30, r=20),
        height=380,
    )
    return fig


def plot_feature_importance_bars(top_features: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of top model feature importances / coefficients."""
    df_imp = pd.DataFrame(top_features[:10]).iloc[::-1]
    if "direction" in df_imp.columns:
        colors = ["#D64550" if d == "increases_churn_risk" else "#0F9D8A" for d in df_imp["direction"]]
    else:
        colors = "#2563EB"

    fig = go.Figure(
        go.Bar(
            x=df_imp["importance"],
            y=df_imp["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in df_imp["importance"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Top 10 Model Feature Importances (Red = Increases Risk, Teal = Reduces Risk)",
        xaxis_title="Importance Magnitude",
        margin=dict(t=45, b=30, l=20, r=40),
        height=380,
    )
    return fig


def plot_priority_breakdown(rec_items_df: pd.DataFrame) -> go.Figure:
    """Bar chart of recommended actions grouped by priority level."""
    order = ["Critical", "High", "Medium", "Low"]
    counts = (
        rec_items_df["priority"]
        .value_counts()
        .reindex(order, fill_value=0)
        .reset_index()
    )
    counts.columns = ["priority", "count"]
    fig = px.bar(
        counts,
        x="priority",
        y="count",
        color="priority",
        color_discrete_map=PRIORITY_COLORS,
        category_orders={"priority": order},
        text_auto=True,
        labels={"priority": "Priority Level", "count": "Action Count"},
    )
    fig.update_layout(
        title="Recommended Retention Actions by Priority",
        showlegend=False,
        margin=dict(t=45, b=30, l=30, r=20),
        height=340,
    )
    return fig

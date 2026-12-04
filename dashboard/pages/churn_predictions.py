"""3. Churn Predictions page — Filterable predictions table and CSV export."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import RISK_COLORS, render_page_header
from src.prediction.prediction_service import OUTPUT_RESULT_COLUMNS


def render_predictions_page(results_df: pd.DataFrame) -> None:
    """Display filterable churn probabilities, risk tiers, and CSV export."""
    render_page_header(
        "Churn Predictions",
        "Filter predicted churn probabilities and risk categories across accounts, then export results to CSV.",
    )

    # Sidebar / inline filter bar
    f1, f2, f3 = st.columns([1.2, 1.2, 1.4])
    with f1:
        risk_options = ["Healthy", "At Risk", "Critical"]
        selected_risks = st.multiselect("Risk Category", options=risk_options, default=risk_options)
    with f2:
        plan_options = sorted(results_df["plan_type"].dropna().unique().tolist()) if "plan_type" in results_df.columns else []
        selected_plans = st.multiselect("Plan Type", options=plan_options, default=plan_options)
    with f3:
        min_prob = st.slider("Minimum Churn Probability", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    filtered = results_df[
        results_df["risk_category"].isin(selected_risks)
        & (results_df["churn_probability"] >= min_prob)
    ]
    if selected_plans and "plan_type" in filtered.columns:
        filtered = filtered[filtered["plan_type"].isin(selected_plans)]

    st.caption(f"Showing **{len(filtered):,}** of **{len(results_df):,}** customers matching filters.")

    if filtered.empty:
        st.info("No customers match the current filter selection.")
        return

    fig = px.histogram(
        filtered,
        x="churn_probability",
        color="risk_category",
        nbins=25,
        color_discrete_map=RISK_COLORS,
        labels={"churn_probability": "Predicted Churn Probability", "count": "Customers"},
        title="Predicted Churn Probability Distribution (Filtered)",
    )
    fig.update_layout(margin=dict(t=45, b=30, l=30, r=20), height=320)
    st.plotly_chart(fig, use_container_width=True)

    display_cols = list(OUTPUT_RESULT_COLUMNS)
    if "plan_type" in filtered.columns:
        display_cols.insert(1, "plan_type")
    if "monthly_revenue" in filtered.columns:
        display_cols.insert(2, "monthly_revenue")

    st.dataframe(
        filtered.sort_values("churn_probability", ascending=False)[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn Probability", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "health_score": st.column_config.NumberColumn("Health Score", format="%.1f"),
            "monthly_revenue": st.column_config.NumberColumn("MRR ($)", format="$%.2f"),
        },
    )

    export_df = filtered[list(OUTPUT_RESULT_COLUMNS)]
    st.download_button(
        label=f"Download Filtered Predictions ({len(export_df):,} rows CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_churn_predictions.csv",
        mime="text/csv",
        type="primary",
    )

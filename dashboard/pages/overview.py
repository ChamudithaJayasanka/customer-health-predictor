"""1. Overview page — Executive SaaS Customer Health summary."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    plot_health_score_histogram,
    plot_risk_distribution,
    render_overview_kpis,
    render_page_header,
)
from src.prediction.prediction_service import OUTPUT_RESULT_COLUMNS


def render_overview_page(results_df: pd.DataFrame, dataset_label: str) -> None:
    """Render Overview KPIs, risk/health charts, and top critical accounts."""
    render_page_header(
        "Executive Overview",
        f"Portfolio health summary for active dataset: {dataset_label} ({len(results_df):,} customers).",
    )

    render_overview_kpis(results_df)
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_risk_distribution(results_df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_health_score_histogram(results_df), use_container_width=True)

    st.subheader("Top Priority Watchlist (Highest Churn Risk)")
    watchlist = (
        results_df.sort_values(by=["churn_probability", "health_score"], ascending=[False, True])
        .head(10)[list(OUTPUT_RESULT_COLUMNS)]
    )
    st.dataframe(
        watchlist,
        use_container_width=True,
        hide_index=True,
        column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn Probability", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "health_score": st.column_config.NumberColumn("Health Score", format="%.1f"),
        },
    )

    export_df = results_df[list(OUTPUT_RESULT_COLUMNS)]
    st.download_button(
        label="Download All Predictions (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="customer_health_predictions.csv",
        mime="text/csv",
    )

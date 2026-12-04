"""Reusable KPI metric cards for the Overview and summary views."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_overview_kpis(results_df: pd.DataFrame) -> None:
    """Render the 6 core SaaS Customer Health KPIs in a responsive 6-column row."""
    total = len(results_df)
    healthy = int((results_df["risk_category"] == "Healthy").sum())
    at_risk = int((results_df["risk_category"] == "At Risk").sum())
    critical = int((results_df["risk_category"] == "Critical").sum())
    avg_health = float(results_df["health_score"].mean()) if total > 0 else 0.0
    avg_churn_prob = float(results_df["churn_probability"].mean()) * 100.0 if total > 0 else 0.0

    healthy_pct = (healthy / total * 100.0) if total else 0.0
    at_risk_pct = (at_risk / total * 100.0) if total else 0.0
    critical_pct = (critical / total * 100.0) if total else 0.0

    cols = st.columns(6)
    cols[0].metric("Total Customers", f"{total:,}")
    cols[1].metric("Healthy", f"{healthy:,}", f"{healthy_pct:.1f}%")
    cols[2].metric("At Risk", f"{at_risk:,}", f"{at_risk_pct:.1f}%", delta_color="off")
    cols[3].metric("Critical", f"{critical:,}", f"{critical_pct:.1f}%", delta_color="inverse")
    cols[4].metric("Avg Health Score", f"{avg_health:.1f} / 100")
    cols[5].metric("Avg Churn Prob", f"{avg_churn_prob:.1f}%")

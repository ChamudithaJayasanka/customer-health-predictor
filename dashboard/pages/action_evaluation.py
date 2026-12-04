"""7. Action Evaluation page — Playbook coverage, team workload, and scenario planner."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import render_page_header
from dashboard.pages.recommendations import flatten_recommendations


def render_action_evaluation_page(results_df: pd.DataFrame) -> None:
    """Evaluate retention playbook coverage, MRR at risk, and hypothetical save-rate scenarios."""
    render_page_header(
        "Action Evaluation & Retention Impact Planner",
        "Assess team workload, MRR exposure across risk tiers, and hypothetical retention-save scenarios.",
    )

    has_mrr = "monthly_revenue" in results_df.columns
    at_risk_df = results_df[results_df["risk_category"].isin(["At Risk", "Critical"])]
    critical_df = results_df[results_df["risk_category"] == "Critical"]

    total_mrr = float(results_df["monthly_revenue"].sum()) if has_mrr else 0.0
    mrr_at_risk = float(at_risk_df["monthly_revenue"].sum()) if has_mrr else 0.0
    expected_mrr_loss = (
        float((results_df["monthly_revenue"] * results_df["churn_probability"]).sum())
        if has_mrr
        else 0.0
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Portfolio MRR", f"${total_mrr:,.0f}")
    k2.metric("At-Risk + Critical MRR", f"${mrr_at_risk:,.0f}")
    k3.metric("Expected Monthly Churn MRR", f"${expected_mrr_loss:,.0f}")
    k4.metric("Critical Accounts", f"{len(critical_df):,}")

    st.markdown("---")
    rec_df = flatten_recommendations(results_df)
    if rec_df.empty:
        st.info("No recommendation data available to evaluate.")
        return

    # Team workload & coverage
    team_summary = (
        rec_df[rec_df["priority"] != "Low"]
        .groupby("owner_team")
        .agg(
            actions=("action_id", "count"),
            unique_accounts=("customer_id", "nunique"),
            mrr_addressed=("monthly_revenue", "sum"),
        )
        .sort_values("actions", ascending=False)
        .reset_index()
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_team = px.bar(
            team_summary,
            x="owner_team",
            y="actions",
            color="owner_team",
            text_auto=True,
            title="Active Retention Action Workload by Team (Excl. Low Priority)",
            labels={"owner_team": "Owner Team", "actions": "Action Count"},
        )
        fig_team.update_layout(showlegend=False, margin=dict(t=45, b=35, l=30, r=20), height=350)
        st.plotly_chart(fig_team, use_container_width=True)

    with c2:
        st.subheader("Hypothetical Retention Scenario Simulator")
        st.caption(
            "Explore potential monthly and annual revenue impact under assumed intervention save rates. "
            "Assumed save rates are planning estimates, not proven causal lift."
        )
        crit_save = st.slider("Assumed Save Rate on Critical Accounts (%)", 0, 60, 20, step=5)
        at_risk_save = st.slider("Assumed Save Rate on At-Risk Accounts (%)", 0, 60, 15, step=5)

        crit_expected_loss = (
            float((critical_df["monthly_revenue"] * critical_df["churn_probability"]).sum())
            if has_mrr
            else 0.0
        )
        ar_only = results_df[results_df["risk_category"] == "At Risk"]
        ar_expected_loss = (
            float((ar_only["monthly_revenue"] * ar_only["churn_probability"]).sum())
            if has_mrr
            else 0.0
        )

        est_mrr_saved = crit_expected_loss * (crit_save / 100.0) + ar_expected_loss * (at_risk_save / 100.0)
        est_arr_saved = est_mrr_saved * 12.0

        s1, s2 = st.columns(2)
        s1.metric("Estimated Monthly MRR Preserved", f"${est_mrr_saved:,.0f}")
        s2.metric("Estimated Annualized ARR Preserved", f"${est_arr_saved:,.0f}")

    st.subheader("Playbook Coverage Breakdown")
    st.dataframe(
        team_summary,
        use_container_width=True,
        hide_index=True,
        column_config={"mrr_addressed": st.column_config.NumberColumn("MRR Addressed ($)", format="$%,.2f")},
    )

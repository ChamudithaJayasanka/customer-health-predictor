"""5. Retention Recommendations page — Prioritized actions & rationales."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    PRIORITY_COLORS,
    badge_html,
    plot_priority_breakdown,
    render_page_header,
)


def flatten_recommendations(results_df: pd.DataFrame) -> pd.DataFrame:
    """Flatten structured recommendation_details column into an action-level DataFrame."""
    rows = []
    for _, row in results_df.iterrows():
        details = row.get("recommendation_details")
        if not isinstance(details, list):
            continue
        for item in details:
            rows.append(
                {
                    "customer_id": row["customer_id"],
                    "risk_category": row["risk_category"],
                    "health_score": row["health_score"],
                    "churn_probability": row["churn_probability"],
                    "monthly_revenue": row.get("monthly_revenue", 0.0),
                    "priority": item["priority"],
                    "action_id": item["action_id"],
                    "title": item["title"],
                    "category": item["category"],
                    "owner_team": item["owner_team"],
                    "risk_signal": item["risk_signal"],
                    "rationale": item["rationale"],
                }
            )
    return pd.DataFrame(rows)


def render_recommendations_page(results_df: pd.DataFrame) -> None:
    """Show prioritized retention actions, playbooks, and customer explanations."""
    render_page_header(
        "Retention Recommendations",
        "Actionable, rule-based retention playbooks with priority levels, owners, and transparent rationales.",
    )

    rec_df = flatten_recommendations(results_df)
    if rec_df.empty:
        st.info("No structured recommendation details available for the current dataset.")
        return

    c1, c2 = st.columns([1.1, 1.3])
    with c1:
        st.plotly_chart(plot_priority_breakdown(rec_df), use_container_width=True)
    with c2:
        playbook_summary = (
            rec_df.groupby(["title", "owner_team"])
            .agg(
                customers=("customer_id", "nunique"),
                mrr_covered=("monthly_revenue", "sum"),
            )
            .sort_values("customers", ascending=False)
            .reset_index()
        )
        st.subheader("Playbook Volume Summary")
        st.dataframe(
            playbook_summary,
            use_container_width=True,
            hide_index=True,
            column_config={"mrr_covered": st.column_config.NumberColumn("MRR Covered ($)", format="$%,.2f")},
        )

    st.markdown("---")
    f1, f2 = st.columns(2)
    with f1:
        priorities = ["Critical", "High", "Medium", "Low"]
        selected_priorities = st.multiselect("Filter by Priority", options=priorities, default=["Critical", "High"])
    with f2:
        action_titles = sorted(rec_df["title"].unique().tolist())
        selected_actions = st.multiselect("Filter by Playbook", options=action_titles, default=action_titles)

    filtered = rec_df[
        rec_df["priority"].isin(selected_priorities) & rec_df["title"].isin(selected_actions)
    ].sort_values(["churn_probability", "health_score"], ascending=[False, True])

    st.caption(f"Showing **{len(filtered):,}** recommended actions across **{filtered['customer_id'].nunique():,}** accounts (displaying top 25 cards).")

    for _, item in filtered.head(25).iterrows():
        p_color = PRIORITY_COLORS.get(item["priority"], "#475569")
        st.markdown(
            f"""
            <div class="rec-card" style="border-left-color:{p_color};">
                {badge_html(item['priority'], p_color)}
                &nbsp;<strong>{item['title']}</strong>
                &nbsp;·&nbsp; Account: <code>{item['customer_id']}</code>
                (Health: <strong>{item['health_score']:.1f}</strong>, Churn Prob: <strong>{item['churn_probability']*100:.1f}%</strong>)<br/>
                <span style="font-size:0.85rem;color:#475569;">
                    Signal: <code>{item['risk_signal']}</code> · Team: {item['owner_team']}
                </span><br/>
                <span style="font-size:0.88rem;color:#1E293B;">{item['rationale']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "Operational note: Rule-based recommendations prioritize Customer Success outreach based on observed risk signals; real-world churn reduction should be validated through controlled experiments."
    )

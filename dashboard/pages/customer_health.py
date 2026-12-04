"""4. Customer Health page — Portfolio health analytics & individual customer inspector."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components import (
    PRIORITY_COLORS,
    RISK_COLORS,
    badge_html,
    plot_churn_vs_health_scatter,
    plot_customer_health_components,
    plot_health_by_plan,
    render_page_header,
)


def render_customer_health_page(results_df: pd.DataFrame) -> None:
    """Render portfolio health visualizations and single-customer drill-down."""
    render_page_header(
        "Customer Health & Account Inspector",
        "Compare multi-factor customer health scores against ML churn probabilities and inspect individual account drivers.",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_churn_vs_health_scatter(results_df), use_container_width=True)
    with c2:
        if "plan_type" in results_df.columns:
            st.plotly_chart(plot_health_by_plan(results_df), use_container_width=True)

    st.markdown("---")
    st.subheader("Individual Customer Inspector")

    sorted_ids = (
        results_df.sort_values("health_score", ascending=True)["customer_id"].tolist()
    )
    selected_id = st.selectbox(
        "Select a Customer ID to inspect (sorted lowest to highest health score)",
        options=sorted_ids,
    )

    row = results_df[results_df["customer_id"] == selected_id].iloc[0]
    risk_cat = str(row["risk_category"])
    risk_color = RISK_COLORS.get(risk_cat, "#475569")

    st.markdown(
        f"**Account:** `{selected_id}` &nbsp; {badge_html(risk_cat, risk_color)}",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Health Score", f"{row['health_score']:.1f} / 100")
    m2.metric("Churn Probability", f"{row['churn_probability'] * 100:.1f}%")
    if "plan_type" in row:
        m3.metric("Plan Type", str(row["plan_type"]))
    if "monthly_revenue" in row:
        m4.metric("Monthly Revenue", f"${row['monthly_revenue']:,.2f}")

    left, right = st.columns([1.2, 1.0])
    with left:
        if "health_components" in row and isinstance(row["health_components"], dict):
            st.plotly_chart(
                plot_customer_health_components(row["health_components"]),
                use_container_width=True,
            )

        usage_cols = [
            "tenure_months",
            "monthly_logins",
            "active_days",
            "feature_adoption",
            "avg_session_minutes",
            "support_tickets_30d",
            "payment_failures_90d",
            "days_since_last_login",
            "usage_change_pct",
        ]
        present_usage = {col: row[col] for col in usage_cols if col in row}
        if present_usage:
            st.caption("Observed Account Telemetry")
            st.dataframe(
                pd.DataFrame([present_usage]).T.rename(columns={0: "Value"}),
                use_container_width=True,
            )

    with right:
        st.markdown("**Triggered Risk Factors**")
        st.info(str(row["risk_factors"]))

        st.markdown("**Recommended Retention Actions**")
        details = row.get("recommendation_details")
        if isinstance(details, list) and details:
            for item in details:
                p_color = PRIORITY_COLORS.get(item["priority"], "#475569")
                st.markdown(
                    f"""
                    <div class="rec-card" style="border-left-color:{p_color};">
                        {badge_html(item['priority'], p_color)}
                        &nbsp;<strong>{item['title']}</strong><br/>
                        <span style="font-size:0.85rem;color:#475569;">
                            Signal: <code>{item['risk_signal']}</code> · Owner: {item['owner_team']}
                        </span><br/>
                        <span style="font-size:0.88rem;color:#1E293B;">{item['rationale']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.write(row["recommended_actions"])

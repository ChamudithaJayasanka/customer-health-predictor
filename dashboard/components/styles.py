"""Shared color palette and CSS styling for the SaaS analytics dashboard."""

from __future__ import annotations

import streamlit as st

RISK_COLORS: dict[str, str] = {
    "Healthy": "#0F9D8A",
    "At Risk": "#E09F3E",
    "Critical": "#D64550",
}

PRIORITY_COLORS: dict[str, str] = {
    "Critical": "#D64550",
    "High": "#E76F51",
    "Medium": "#E09F3E",
    "Low": "#0F9D8A",
}

PLAN_COLORS: dict[str, str] = {
    "Starter": "#64748B",
    "Pro": "#2563EB",
    "Enterprise": "#0F9D8A",
}


def inject_custom_css() -> None:
    """Apply clean, modern SaaS typography, card elevation, and badge styles."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
        }
        .section-header {
            font-size: 1.6rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .section-subtitle {
            font-size: 0.95rem;
            color: #475569;
            margin-bottom: 1.25rem;
        }
        .risk-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #FFFFFF;
        }
        .rec-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F9D8A;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page header and subtitle."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def badge_html(label: str, color: str) -> str:
    """Return an accessible HTML pill badge."""
    return f'<span class="risk-badge" style="background-color:{color};">{label}</span>'

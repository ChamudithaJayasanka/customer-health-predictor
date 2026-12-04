"""Streamlit Entry Point — Customer Health Predictor for SaaS (TASK 10).

Connects the interactive SaaS analytics UI to the modular prediction pipeline
(``src.prediction.PredictionService``) without duplicating any ML or business logic.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dashboard.components import inject_custom_css
from dashboard.pages import (
    render_action_evaluation_page,
    render_customer_health_page,
    render_model_performance_page,
    render_overview_page,
    render_predictions_page,
    render_recommendations_page,
    render_upload_page,
)
from src.config import CONFIG, ensure_project_directories
from src.prediction.prediction_service import PredictionService

NAV_SECTIONS = [
    "Overview",
    "Upload Customer Data",
    "Churn Predictions",
    "Customer Health",
    "Retention Recommendations",
    "Model Performance",
    "Action Evaluation",
]


@st.cache_resource
def get_prediction_service() -> PredictionService:
    """Load and cache the end-to-end PredictionService once per server session."""
    return PredictionService()


@st.cache_data
def load_default_scored_dataset() -> tuple:
    """Score the default sample dataset (100 customers, no churn column) for initial view."""
    service = get_prediction_service()
    sample_path = CONFIG.paths.sample_data_dir / "sample_customers.csv"
    if sample_path.exists():
        scored = service.predict_csv(
            sample_path, include_input_features=True, include_details=True
        )
        return scored, "sample_customers.csv (100 rows)"
    scored = service.predict_csv(
        CONFIG.paths.synthetic_dataset_file,
        include_input_features=True,
        include_details=True,
    )
    return scored, "synthetic_customers.csv (5,000 rows)"


def main() -> None:
    """Configure Streamlit page, sidebar navigation, and active section rendering."""
    ensure_project_directories()

    st.set_page_config(
        page_title=CONFIG.app_name,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        service = get_prediction_service()
    except FileNotFoundError as exc:
        st.error(
            f"Model artifact not found: `{exc}`.\n\n"
            "Run `python -m src.models.train` to generate `artifacts/churn_model.joblib` before starting the dashboard."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Failed to initialize PredictionService: {exc}")
        st.stop()

    # Initialize session state with the default sample predictions
    if "results_df" not in st.session_state:
        try:
            default_df, default_label = load_default_scored_dataset()
            st.session_state["results_df"] = default_df
            st.session_state["dataset_label"] = default_label
        except Exception as exc:
            st.error(f"Could not load default sample dataset: {exc}")
            st.info("Use **Upload Customer Data** in the sidebar to upload a valid SaaS customer CSV.")
            st.stop()

    # Sidebar navigation
    st.sidebar.title("Customer Health")
    st.sidebar.caption(f"SaaS Churn & Retention Suite · v{CONFIG.version}")
    selected_section = st.sidebar.radio("Navigation", NAV_SECTIONS, label_visibility="collapsed")

    st.sidebar.markdown("---")
    st.sidebar.caption(f"**Active Dataset:**  \n{st.session_state['dataset_label']}")
    st.sidebar.caption("Tip: Use **Upload Customer Data** to score your own SaaS CSV.")

    results_df = st.session_state["results_df"]
    dataset_label = st.session_state["dataset_label"]

    if selected_section == "Overview":
        render_overview_page(results_df, dataset_label)
    elif selected_section == "Upload Customer Data":
        render_upload_page(service)
    elif selected_section == "Churn Predictions":
        render_predictions_page(results_df)
    elif selected_section == "Customer Health":
        render_customer_health_page(results_df)
    elif selected_section == "Retention Recommendations":
        render_recommendations_page(results_df)
    elif selected_section == "Model Performance":
        render_model_performance_page()
    elif selected_section == "Action Evaluation":
        render_action_evaluation_page(results_df)


if __name__ == "__main__":
    main()

"""2. Upload Customer Data page — CSV ingestion, schema validation, and scoring."""

from __future__ import annotations

import streamlit as st

from dashboard.components import render_page_header
from src.config import CONFIG
from src.prediction.prediction_service import PredictionService
from src.prediction.upload_validator import load_and_validate_upload


def render_upload_page(service: PredictionService) -> None:
    """Allow users to upload and validate customer CSVs or load sample datasets."""
    render_page_header(
        "Upload Customer Data",
        "Upload a SaaS customer usage CSV (no churn column required). Schema and value checks run automatically before prediction.",
    )

    with st.expander("Required CSV Schema & Sample Template", expanded=False):
        st.code(", ".join(CONFIG.schema.required_input_columns), language="text")
        st.caption(
            "Note: Do not include a 'churn' column for live scoring (if present, it is automatically ignored to prevent leakage)."
        )
        template_path = CONFIG.paths.sample_data_dir / "test_upload_customers.csv"
        if template_path.exists():
            st.download_button(
                label="Download Ready-to-Upload Sample CSV (25 rows)",
                data=template_path.read_bytes(),
                file_name="test_upload_customers.csv",
                mime="text/csv",
            )

    col_up, col_sample = st.columns([2, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Upload customer usage CSV",
            type=["csv"],
            help="CSV must contain customer_id and all 11 predictive SaaS usage features.",
        )

    with col_sample:
        st.markdown("**Quick Demo Datasets**")
        sample_path = CONFIG.paths.sample_data_dir / "sample_customers.csv"
        if st.button("Load Sample CSV (100 customers)", use_container_width=True):
            if sample_path.exists():
                scored = service.predict_csv(
                    sample_path, include_input_features=True, include_details=True
                )
                st.session_state["results_df"] = scored
                st.session_state["dataset_label"] = "sample_customers.csv (100 rows)"
                st.success("Loaded and scored 100 sample customers!")
            else:
                st.error(f"Sample dataset not found at {sample_path}.")

        if st.button("Load Full Synthetic Dataset (5,000)", use_container_width=True):
            full_path = CONFIG.paths.synthetic_dataset_file
            if full_path.exists():
                scored = service.predict_csv(
                    full_path, include_input_features=True, include_details=True
                )
                st.session_state["results_df"] = scored
                st.session_state["dataset_label"] = "synthetic_customers.csv (5,000 rows)"
                st.success("Loaded and scored 5,000 synthetic customers!")
            else:
                st.error(f"Dataset not found at {full_path}.")

    if uploaded_file is not None:
        st.markdown("---")
        st.subheader("Validation & Preview")
        try:
            validation = load_and_validate_upload(uploaded_file)
            st.success(f"Validation passed: {len(validation.cleaned_df):,} customer records ready for prediction.")
            for warn in validation.warnings:
                st.warning(warn)

            st.dataframe(validation.cleaned_df.head(10), use_container_width=True, hide_index=True)

            if st.button("Run Churn & Health Predictions", type="primary"):
                with st.spinner("Scoring customer accounts..."):
                    scored = service.predict_dataframe(
                        validation.cleaned_df,
                        include_input_features=True,
                        include_details=True,
                    )
                    st.session_state["results_df"] = scored
                    st.session_state["dataset_label"] = f"{uploaded_file.name} ({len(scored):,} rows)"
                st.success(
                    f"Completed predictions for {len(scored):,} customers! Navigate to Overview, Churn Predictions, or Retention Recommendations to explore."
                )
        except Exception as exc:
            st.error(f"Upload validation failed:\n\n{exc}")

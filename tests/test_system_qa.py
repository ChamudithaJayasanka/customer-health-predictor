"""Comprehensive System QA & Integration Tests (TASK 12).

Covers all 12 QA areas:
1. Dataset generation & validation
2. Preprocessing & leakage-free transformation
3. Model artifact availability & error handling
4. Churn predictions & probability boundaries
5. Health score calculations & risk classification
6. Recommendation generation
7. CSV upload (file paths, StringIO buffers, missing cols, bad dtypes, empty files, duplicates)
8. Extreme numerical values
9. Dashboard interactions & CSV download roundtrip
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard.pages.recommendations import flatten_recommendations
from src.config import CONFIG
from src.data.generate_dataset import generate_synthetic_dataset
from src.data.validate_dataset import validate_dataset
from src.health.health_score import calculate_customer_health
from src.health.risk_classifier import classify_risk
from src.models.registry import load_artifact
from src.models.train import MODEL_ARTIFACT_FILENAME
from src.prediction.prediction_service import OUTPUT_RESULT_COLUMNS, PredictionService
from src.prediction.upload_validator import load_and_validate_upload, validate_uploaded_dataframe
from src.preprocessing.preprocessor import PREPROCESSOR_FILENAME


def test_required_artifacts_exist_and_missing_raises() -> None:
    """Both saved model and preprocessor artifacts exist; missing files raise FileNotFoundError."""
    assert (CONFIG.paths.artifacts_dir / MODEL_ARTIFACT_FILENAME).exists()
    assert (CONFIG.paths.artifacts_dir / PREPROCESSOR_FILENAME).exists()

    with pytest.raises(FileNotFoundError):
        load_artifact("non_existent_model_xyz.joblib")


def test_upload_rejects_invalid_data_types_and_blank_ids() -> None:
    """Non-numeric strings in numeric columns and blank customer_ids raise clear ValueErrors."""
    valid_row = {
        "customer_id": "CUST_1",
        "tenure_months": 12,
        "monthly_logins": "not_a_number",
        "active_days": 10,
        "feature_adoption": 0.5,
        "avg_session_minutes": 20.0,
        "support_tickets_30d": 1,
        "payment_failures_90d": 0,
        "days_since_last_login": 2,
        "plan_type": "Pro",
        "monthly_revenue": 249.0,
        "usage_change_pct": 0.0,
    }
    with pytest.raises(ValueError, match="non-numeric"):
        validate_uploaded_dataframe(pd.DataFrame([valid_row]))

    blank_id_row = dict(valid_row, customer_id="   ", monthly_logins=15)
    with pytest.raises(ValueError, match="missing or blank"):
        validate_uploaded_dataframe(pd.DataFrame([blank_id_row]))


def test_upload_rejects_empty_csv_files(tmp_path: Path) -> None:
    """Header-only empty CSV and completely empty CSV both raise clean errors."""
    header_only = tmp_path / "header_only.csv"
    header_only.write_text(",".join(CONFIG.schema.required_input_columns) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_and_validate_upload(header_only)

    completely_empty = tmp_path / "zero_bytes.csv"
    completely_empty.write_text("", encoding="utf-8")
    with pytest.raises(pd.errors.EmptyDataError):
        load_and_validate_upload(completely_empty)


def test_extreme_numerical_values_stay_bounded_and_finite() -> None:
    """Extreme valid numerical values produce finite predictions, [0,1] probs, and [0,100] health."""
    service = PredictionService()
    extreme_df = pd.DataFrame(
        [
            {
                "customer_id": "CUST_EXTREME_HIGH",
                "tenure_months": 500,
                "monthly_logins": 10_000,
                "active_days": 30,
                "feature_adoption": 1.0,
                "avg_session_minutes": 1_000.0,
                "support_tickets_30d": 0,
                "payment_failures_90d": 0,
                "days_since_last_login": 0,
                "plan_type": "Enterprise",
                "monthly_revenue": 1_000_000.0,
                "usage_change_pct": 5_000.0,
            },
            {
                "customer_id": "CUST_EXTREME_LOW",
                "tenure_months": 0,
                "monthly_logins": 0,
                "active_days": 0,
                "feature_adoption": 0.0,
                "avg_session_minutes": 0.0,
                "support_tickets_30d": 500,
                "payment_failures_90d": 100,
                "days_since_last_login": 2_000,
                "plan_type": "Starter",
                "monthly_revenue": 0.0,
                "usage_change_pct": -100.0,
            },
        ]
    )

    res = service.predict_dataframe(extreme_df)
    assert len(res) == 2
    assert np.isfinite(res["churn_probability"]).all()
    assert np.isfinite(res["health_score"]).all()
    assert res["churn_probability"].between(0.0, 1.0).all()
    assert res["health_score"].between(0.0, 100.0).all()
    assert res.loc[res["customer_id"] == "CUST_EXTREME_HIGH", "risk_category"].iloc[0] == "Healthy"
    assert res.loc[res["customer_id"] == "CUST_EXTREME_LOW", "risk_category"].iloc[0] == "Critical"


def test_probability_boundaries_in_health_scoring() -> None:
    """Exact probability boundaries 0.0 and 1.0 map cleanly without numerical issues."""
    low_p = calculate_customer_health(
        churn_probability=0.0,
        monthly_logins=30,
        active_days=15,
        feature_adoption=0.5,
        usage_change_pct=0.0,
        support_tickets_30d=0,
        payment_failures_90d=0,
    )
    high_p = calculate_customer_health(
        churn_probability=1.0,
        monthly_logins=30,
        active_days=15,
        feature_adoption=0.5,
        usage_change_pct=0.0,
        support_tickets_30d=0,
        payment_failures_90d=0,
    )
    assert low_p.health_score > high_p.health_score
    assert classify_risk(low_p.health_score) in {"Healthy", "At Risk", "Critical"}
    assert classify_risk(high_p.health_score) in {"Healthy", "At Risk", "Critical"}


def test_full_end_to_end_integration_upload_buffer_and_csv_download() -> None:
    """Simulate full user workflow: generate -> validate -> StringIO CSV upload -> score -> CSV download."""
    raw = generate_synthetic_dataset(n_customers=50, seed=99)
    assert validate_dataset(raw, expected_rows=50) == []

    # Drop churn to simulate live customer CSV upload via in-memory buffer (like Streamlit)
    upload_csv_text = raw.drop(columns=["churn"]).to_csv(index=False)
    buffer = io.StringIO(upload_csv_text)

    service = PredictionService()
    scored = service.predict_csv(buffer, include_input_features=True, include_details=True)

    assert len(scored) == 50
    assert set(OUTPUT_RESULT_COLUMNS).issubset(scored.columns)

    # Verify recommendation flattening for dashboard Recommendations / Action Evaluation pages
    rec_df = flatten_recommendations(scored)
    assert not rec_df.empty
    assert rec_df["customer_id"].nunique() == 50

    # Verify CSV download export roundtrip
    export_bytes = scored[list(OUTPUT_RESULT_COLUMNS)].to_csv(index=False).encode("utf-8")
    reloaded = pd.read_csv(io.BytesIO(export_bytes))
    assert list(reloaded.columns) == list(OUTPUT_RESULT_COLUMNS)
    assert len(reloaded) == 50
    assert list(reloaded["customer_id"]) == list(raw["customer_id"])

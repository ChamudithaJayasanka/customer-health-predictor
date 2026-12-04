"""End-to-End Customer Prediction Pipeline Tests (TASK 09)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.prediction.prediction_service import OUTPUT_RESULT_COLUMNS, PredictionService
from src.prediction.upload_validator import validate_uploaded_dataframe


@pytest.fixture(scope="module")
def prediction_service() -> PredictionService:
    """Shared PredictionService backed by artifacts/churn_model.joblib."""
    return PredictionService()


@pytest.fixture(scope="module")
def sample_upload_no_churn() -> pd.DataFrame:
    """30-row customer DataFrame without a churn target column."""
    raw = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True)
    return raw.drop(columns=["churn"]).head(30).reset_index(drop=True)


def test_end_to_end_csv_without_churn_column(
    tmp_path: Path,
    prediction_service: PredictionService,
    sample_upload_no_churn: pd.DataFrame,
) -> None:
    """Full CSV upload -> validate -> predict -> health -> recommend workflow works without churn."""
    csv_path = tmp_path / "upload_no_churn.csv"
    sample_upload_no_churn.to_csv(csv_path, index=False)

    results = prediction_service.predict_csv(csv_path)

    assert list(results.columns) == list(OUTPUT_RESULT_COLUMNS)
    assert len(results) == len(sample_upload_no_churn)
    assert list(results["customer_id"]) == list(sample_upload_no_churn["customer_id"])
    assert results["churn_probability"].between(0.0, 1.0).all()
    assert results["health_score"].between(0.0, 100.0).all()
    assert set(results["risk_category"].unique()).issubset({"Healthy", "At Risk", "Critical"})
    assert results["recommended_actions"].str.len().gt(0).all()
    assert results["risk_factors"].str.len().gt(0).all()


def test_handles_missing_values_and_unseen_plan_gracefully(
    prediction_service: PredictionService,
    sample_upload_no_churn: pd.DataFrame,
) -> None:
    """Missing numeric/categorical values and unseen plan tiers are handled cleanly."""
    messy = sample_upload_no_churn.head(5).copy()
    messy.loc[0, "monthly_logins"] = np.nan
    messy.loc[1, "feature_adoption"] = np.nan
    messy.loc[2, "plan_type"] = np.nan
    messy.loc[3, "plan_type"] = "LegacyCustomTier"

    results = prediction_service.predict_dataframe(messy)
    assert len(results) == 5
    assert int(results.isna().sum().sum()) == 0
    assert results["health_score"].between(0.0, 100.0).all()


def test_no_leakage_when_churn_column_present_in_upload(
    prediction_service: PredictionService,
    sample_upload_no_churn: pd.DataFrame,
) -> None:
    """Including a churn column in the uploaded CSV has zero effect on predictions."""
    df_with_churn = sample_upload_no_churn.head(10).copy()
    df_with_churn["churn"] = 1

    res_without = prediction_service.predict_dataframe(sample_upload_no_churn.head(10))
    res_with = prediction_service.predict_dataframe(df_with_churn)
    pd.testing.assert_frame_equal(res_without, res_with)


def test_upload_validator_rejects_bad_schemas_and_invalid_values(
    sample_upload_no_churn: pd.DataFrame,
) -> None:
    """Validator rejects empty CSVs, missing columns, duplicate IDs, and impossible values."""
    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_dataframe(pd.DataFrame())

    with pytest.raises(ValueError, match="missing required column"):
        validate_uploaded_dataframe(sample_upload_no_churn.drop(columns=["feature_adoption"]))

    dup_df = pd.concat([sample_upload_no_churn.head(2), sample_upload_no_churn.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_uploaded_dataframe(dup_df)

    bad_vals = sample_upload_no_churn.head(3).copy()
    bad_vals.loc[0, "active_days"] = 45
    bad_vals.loc[1, "feature_adoption"] = 1.5
    with pytest.raises(ValueError, match="Invalid values"):
        validate_uploaded_dataframe(bad_vals)

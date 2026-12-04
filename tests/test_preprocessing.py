"""Unit tests for data preprocessing, feature engineering, and splitting (TASK 04)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG
from src.data.generate_dataset import generate_synthetic_dataset
from src.models.registry import load_artifact
from src.preprocessing.feature_engineering import (
    ALL_NUMERIC_FEATURES,
    SaaSFeatureEngineer,
)
from src.preprocessing.preprocessor import (
    PREPROCESSOR_FILENAME,
    build_preprocessing_pipeline,
    get_transformed_feature_names,
    run_preprocessing_pipeline,
    transform_to_dataframe,
)
from src.preprocessing.split_data import split_customer_data


@pytest.fixture(scope="module")
def sample_dataset() -> pd.DataFrame:
    """Generate a deterministic 600-row synthetic SaaS dataset for testing."""
    return generate_synthetic_dataset(n_customers=600, seed=42)


def test_stratified_split_proportions_and_exclusions(sample_dataset: pd.DataFrame) -> None:
    """Splits preserve churn stratification, sum to total rows, and exclude customer_id."""
    splits = split_customer_data(sample_dataset, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42)

    assert len(splits.X_train) == 420
    assert len(splits.X_val) == 90
    assert len(splits.X_test) == 90

    for X_part in (splits.X_train, splits.X_val, splits.X_test):
        assert "customer_id" not in X_part.columns
        assert "churn" not in X_part.columns

    overall_rate = sample_dataset["churn"].mean()
    assert abs(splits.y_train.mean() - overall_rate) < 0.02
    assert abs(splits.y_val.mean() - overall_rate) < 0.02
    assert abs(splits.y_test.mean() - overall_rate) < 0.02


def test_feature_engineering_outputs_and_zero_division_safety(sample_dataset: pd.DataFrame) -> None:
    """Feature engineer creates expected columns and handles active_days == 0 safely."""
    fe = SaaSFeatureEngineer()
    df_with_dormant = sample_dataset.head(5).copy()
    df_with_dormant.loc[0, "active_days"] = 0
    df_with_dormant.loc[0, "monthly_logins"] = 0
    df_with_dormant.loc[0, "avg_session_minutes"] = 0.0

    transformed = fe.fit_transform(df_with_dormant)
    assert "customer_id" not in transformed.columns
    assert "churn" not in transformed.columns
    for col in ALL_NUMERIC_FEATURES:
        assert col in transformed.columns

    assert transformed.loc[0, "logins_per_active_day"] == 0.0
    assert transformed.loc[0, "is_dormant"] == 1.0
    assert not np.isinf(transformed[list(ALL_NUMERIC_FEATURES)].to_numpy()).any()


def test_pipeline_handles_missing_values_and_unknown_categories(sample_dataset: pd.DataFrame) -> None:
    """Fitted pipeline cleanly imputes missing numeric/categorical values and unseen plans."""
    splits = split_customer_data(sample_dataset, random_state=42)
    pipe = build_preprocessing_pipeline()
    pipe.fit(splits.X_train)

    # Simulate a messy future CSV upload with NaNs, customer_id, and an unseen plan tier
    unseen_upload = splits.X_test.head(5).copy()
    unseen_upload.insert(0, "customer_id", [f"NEW_{i}" for i in range(5)])
    unseen_upload.loc[0, "monthly_logins"] = np.nan
    unseen_upload.loc[1, "feature_adoption"] = np.nan
    unseen_upload.loc[2, "plan_type"] = np.nan
    unseen_upload.loc[3, "plan_type"] = "CustomLegacyTier"

    transformed = transform_to_dataframe(pipe, unseen_upload)
    assert transformed.shape[0] == 5
    assert int(transformed.isna().sum().sum()) == 0
    assert "customer_id" not in transformed.columns
    assert list(transformed.columns) == get_transformed_feature_names(pipe)


def test_no_data_leakage_scaler_fit_only_on_train(sample_dataset: pd.DataFrame) -> None:
    """Continuous features have mean ~0 and std ~1 on train, proving fit is on train only."""
    splits = split_customer_data(sample_dataset, random_state=42)
    pipe = build_preprocessing_pipeline()
    pipe.fit(splits.X_train)

    X_train_proc = transform_to_dataframe(pipe, splits.X_train)
    # Continuous scaled features should be centered at ~0 on training data
    assert abs(X_train_proc["tenure_months"].mean()) < 1e-6
    assert abs(X_train_proc["tenure_months"].std(ddof=0) - 1.0) < 1e-6

    # Modifying X_test extreme values must NOT affect fitted scaler parameters
    mean_before = pipe.named_steps["column_transformer"].named_transformers_["num"].named_steps["scaler"].mean_.copy()
    X_test_extreme = splits.X_test.copy()
    X_test_extreme["monthly_revenue"] = 999_999.0
    _ = pipe.transform(X_test_extreme)
    mean_after = pipe.named_steps["column_transformer"].named_transformers_["num"].named_steps["scaler"].mean_
    np.testing.assert_array_equal(mean_before, mean_after)


def test_end_to_end_preprocessing_persistence_and_reuse(tmp_path: Path, sample_dataset: pd.DataFrame) -> None:
    """Full run_preprocessing_pipeline saves splits, metadata, and reusable joblib artifact."""
    raw_csv = tmp_path / "raw.csv"
    sample_dataset.to_csv(raw_csv, index=False)

    outputs = run_preprocessing_pipeline(
        input_path=raw_csv,
        processed_dir=tmp_path / "processed",
        artifacts_dir=tmp_path / "artifacts",
        random_state=42,
    )

    for path in outputs.values():
        assert path.exists()

    train_df = pd.read_csv(outputs["train"])
    val_df = pd.read_csv(outputs["val"])
    test_df = pd.read_csv(outputs["test"])

    assert len(train_df) + len(val_df) + len(test_df) == len(sample_dataset)
    assert int(train_df.isna().sum().sum()) == 0
    assert "customer_id" not in train_df.columns
    assert CONFIG.schema.target_column in train_df.columns

    # Reload persisted preprocessor and verify reuse on raw CSV without target column
    loaded_pipe = load_artifact(PREPROCESSOR_FILENAME, artifacts_dir=tmp_path / "artifacts")
    raw_no_target = sample_dataset.drop(columns=["churn"]).head(10)
    scored_features = transform_to_dataframe(loaded_pipe, raw_no_target)
    assert scored_features.shape == (10, train_df.shape[1] - 1)
    assert int(scored_features.isna().sum().sum()) == 0

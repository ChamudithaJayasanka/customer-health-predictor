"""Reusable Scikit-learn Preprocessing Pipeline (TASK 04).

Builds a leakage-free ``Pipeline`` combining:
1. ``SaaSFeatureEngineer`` (row-wise domain features, excludes ``customer_id``)
2. ``ColumnTransformer``:
   - Continuous numerical features -> median imputation + StandardScaler
   - Binary indicator features     -> most-frequent imputation (unscaled)
   - Categorical features          -> most-frequent imputation + OneHotEncoder

The pipeline is fit exclusively on the training split and saved to
``artifacts/preprocessor.joblib`` so identical transformations can be applied
to future uploaded CSV files.

Usage:
    python -m src.preprocessing.preprocessor
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.models.registry import save_artifact
from src.preprocessing.feature_engineering import (
    ALL_CATEGORICAL_FEATURES,
    ALL_NUMERIC_FEATURES,
    SaaSFeatureEngineer,
)
from src.preprocessing.split_data import split_customer_data
from src.utils.io import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

BINARY_INDICATOR_FEATURES: tuple[str, ...] = ("is_dormant", "is_declining_usage")
CONTINUOUS_NUMERIC_FEATURES: tuple[str, ...] = tuple(
    col for col in ALL_NUMERIC_FEATURES if col not in BINARY_INDICATOR_FEATURES
)
PREPROCESSOR_FILENAME = "preprocessor.joblib"


def build_preprocessing_pipeline() -> Pipeline:
    """Construct an unfitted Scikit-learn preprocessing Pipeline."""
    continuous_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", continuous_pipeline, list(CONTINUOUS_NUMERIC_FEATURES)),
            ("bin", binary_pipeline, list(BINARY_INDICATOR_FEATURES)),
            ("cat", categorical_pipeline, list(ALL_CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline(
        steps=[
            ("feature_engineering", SaaSFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
    return pipeline


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Extract clean output column names from a fitted preprocessing pipeline."""
    transformer: ColumnTransformer = fitted_pipeline.named_steps["column_transformer"]
    return [str(name) for name in transformer.get_feature_names_out()]


def transform_to_dataframe(fitted_pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform raw features into a labeled DataFrame using a fitted pipeline."""
    transformed = fitted_pipeline.transform(X)
    columns = get_transformed_feature_names(fitted_pipeline)
    return pd.DataFrame(transformed, columns=columns, index=X.index)


def run_preprocessing_pipeline(
    input_path: Path | None = None,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    random_state: int = CONFIG.random_seed,
) -> dict[str, Path]:
    """Execute full leakage-free preprocessing workflow and persist outputs.

    Steps:
    1. Load raw dataset.
    2. Stratified 70/15/15 split into train, validation, and test sets.
    3. Fit Scikit-learn preprocessing pipeline ONLY on ``X_train``.
    4. Transform ``X_train``, ``X_val``, and ``X_test``.
    5. Save processed CSV splits, feature metadata JSON, and fitted preprocessor.
    """
    source_path = input_path or CONFIG.paths.synthetic_dataset_file
    out_dir = processed_dir or CONFIG.paths.processed_data_dir
    art_dir = artifacts_dir or CONFIG.paths.artifacts_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    df = load_customer_csv(source_path, require_target=True)
    splits = split_customer_data(df, random_state=random_state)

    # Fit ONLY on training data to prevent data leakage
    preprocessor = build_preprocessing_pipeline()
    preprocessor.fit(splits.X_train)

    X_train_proc = transform_to_dataframe(preprocessor, splits.X_train)
    X_val_proc = transform_to_dataframe(preprocessor, splits.X_val)
    X_test_proc = transform_to_dataframe(preprocessor, splits.X_test)

    target_col = CONFIG.schema.target_column
    train_df = X_train_proc.assign(**{target_col: splits.y_train.values})
    val_df = X_val_proc.assign(**{target_col: splits.y_val.values})
    test_df = X_test_proc.assign(**{target_col: splits.y_test.values})

    train_path = out_dir / "train.csv"
    val_path = out_dir / "val.csv"
    test_path = out_dir / "test.csv"
    metadata_path = out_dir / "feature_metadata.json"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    feature_names = get_transformed_feature_names(preprocessor)
    metadata = {
        "random_seed": random_state,
        "source_file": str(source_path.name),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "train_churn_rate": round(float(splits.y_train.mean()), 4),
        "val_churn_rate": round(float(splits.y_val.mean()), 4),
        "test_churn_rate": round(float(splits.y_test.mean()), 4),
        "n_transformed_features": len(feature_names),
        "transformed_features": feature_names,
        "excluded_columns": [CONFIG.schema.id_column, CONFIG.schema.target_column],
    }
    save_json(metadata, metadata_path)

    artifact_path = save_artifact(preprocessor, PREPROCESSOR_FILENAME, artifacts_dir=art_dir)

    logger.info(
        "Saved processed splits to %s | features=%d | train=%d, val=%d, test=%d",
        out_dir,
        len(feature_names),
        len(train_df),
        len(val_df),
        len(test_df),
    )

    return {
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "metadata": metadata_path,
        "preprocessor": artifact_path,
    }


def main() -> None:
    """CLI entry point for TASK 04 preprocessing."""
    outputs = run_preprocessing_pipeline()
    print("Preprocessing complete. Saved outputs:")
    for key, path in outputs.items():
        print(f"  - {key:<13}: {path}")


if __name__ == "__main__":
    main()

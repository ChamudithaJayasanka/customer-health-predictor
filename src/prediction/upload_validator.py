"""Uploaded Customer CSV Schema & Value Validator (TASK 09).

Validates customer usage CSVs before inference:
- Ensures all required predictive columns + ``customer_id`` are present
- Does NOT require ``churn`` (and strips it if present to prevent leakage)
- Rejects empty uploads, duplicate/missing customer IDs, and impossible values
- Records non-fatal warnings for missing feature values handled by the pipeline's
  training-fitted imputer
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import pandas as pd

from src.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class UploadValidationResult:
    """Structured result of uploaded customer DataFrame validation."""

    cleaned_df: pd.DataFrame
    warnings: tuple[str, ...]


def validate_uploaded_dataframe(df: pd.DataFrame) -> UploadValidationResult:
    """Validate an uploaded customer DataFrame for churn prediction.

    Args:
        df: Raw uploaded Pandas DataFrame.

    Returns:
        ``UploadValidationResult`` containing a sanitized copy of the DataFrame
        (with ``churn`` removed if present) and any non-fatal warnings.

    Raises:
        ValueError: If the DataFrame is empty, missing required columns,
            contains duplicate/missing ``customer_id`` values, or contains
            impossible numeric values.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    if df.empty:
        raise ValueError("Uploaded CSV is empty. Please provide at least one customer record.")

    warnings: list[str] = []
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    # 1. Check required columns (churn is NOT required)
    required_cols = list(CONFIG.schema.required_input_columns)
    missing_cols = [c for c in required_cols if c not in cleaned.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required column(s): {missing_cols}. "
            f"Expected columns: {required_cols}"
        )

    # 2. Prevent prediction-time leakage by dropping target column if included
    target_col = CONFIG.schema.target_column
    if target_col in cleaned.columns:
        cleaned = cleaned.drop(columns=[target_col])
        warnings.append(
            f"Target column '{target_col}' was found in the upload and excluded from inference."
        )

    # 3. Validate customer_id integrity
    id_col = CONFIG.schema.id_column
    if cleaned[id_col].isna().any() or (cleaned[id_col].astype(str).str.strip() == "").any():
        raise ValueError(f"Column '{id_col}' contains missing or blank customer identifiers.")

    cleaned[id_col] = cleaned[id_col].astype(str).str.strip()
    dup_count = int(cleaned[id_col].duplicated().sum())
    if dup_count > 0:
        raise ValueError(
            f"Column '{id_col}' contains {dup_count} duplicate identifier(s). "
            "Each customer row must have a unique customer_id."
        )

    # 4. Coerce numeric columns and check for impossible values
    numeric_errors: list[str] = []
    for col in CONFIG.schema.numeric_features:
        raw_non_null = cleaned[col].notna()
        coerced = pd.to_numeric(cleaned[col], errors="coerce")
        bad_parse = int((raw_non_null & coerced.isna()).sum())
        if bad_parse > 0:
            numeric_errors.append(f"'{col}' has {bad_parse} non-numeric value(s).")
        cleaned[col] = coerced

    # Domain validity rules on non-null entries
    domain_checks = [
        ("tenure_months", lambda s: s < 0, ">= 0"),
        ("monthly_logins", lambda s: s < 0, ">= 0"),
        ("active_days", lambda s: (s < 0) | (s > 30), "within [0, 30]"),
        ("feature_adoption", lambda s: (s < 0.0) | (s > 1.0), "within [0.0, 1.0]"),
        ("avg_session_minutes", lambda s: s < 0.0, ">= 0"),
        ("support_tickets_30d", lambda s: s < 0, ">= 0"),
        ("payment_failures_90d", lambda s: s < 0, ">= 0"),
        ("days_since_last_login", lambda s: s < 0, ">= 0"),
        ("monthly_revenue", lambda s: s < 0.0, ">= 0"),
        ("usage_change_pct", lambda s: s < -100.0, ">= -100"),
    ]
    for col, predicate, desc in domain_checks:
        non_null = cleaned[col].dropna()
        n_bad = int(predicate(non_null).sum())
        if n_bad > 0:
            numeric_errors.append(f"'{col}' has {n_bad} invalid value(s) (must be {desc}).")

    if numeric_errors:
        raise ValueError("Invalid values found in uploaded CSV:\n  - " + "\n  - ".join(numeric_errors))

    # 5. Record warnings for missing feature values (handled gracefully by training imputer)
    feature_cols = list(CONFIG.schema.feature_columns)
    na_counts = cleaned[feature_cols].isna().sum()
    cols_with_na = na_counts[na_counts > 0].to_dict()
    if cols_with_na:
        warnings.append(
            f"Missing values detected in {cols_with_na}; "
            "they will be imputed using training-set statistics."
        )

    # Keep only required columns in canonical order
    cleaned = cleaned[required_cols].reset_index(drop=True)
    return UploadValidationResult(cleaned_df=cleaned, warnings=tuple(warnings))


def load_and_validate_upload(source: Path | str | IO[Any]) -> UploadValidationResult:
    """Read a CSV from a path or file-like buffer and validate it for prediction."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Uploaded CSV file not found: {path}")
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(source)

    result = validate_uploaded_dataframe(df)
    for warn in result.warnings:
        logger.warning(warn)
    return result

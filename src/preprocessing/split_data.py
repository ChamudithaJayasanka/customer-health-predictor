"""Stratified Train / Validation / Test Splitting Utilities (TASK 04).

Splits raw customer datasets *before* fitting any preprocessing transformations
to strictly prevent data leakage across splits.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DatasetSplits:
    """Container for stratified train, validation, and test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_customer_data(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = CONFIG.random_seed,
) -> DatasetSplits:
    """Separate target ``churn``, drop ``customer_id``, and perform stratified 3-way split.

    Args:
        df: Raw customer DataFrame containing features and ``churn`` target.
        train_size: Proportion of rows assigned to training set (default 0.70).
        val_size: Proportion of rows assigned to validation set (default 0.15).
        test_size: Proportion of rows assigned to test set (default 0.15).
        random_state: Fixed random seed for reproducibility.

    Returns:
        ``DatasetSplits`` containing ``X_train``, ``X_val``, ``X_test``,
        ``y_train``, ``y_val``, and ``y_test``.
    """
    if not abs((train_size + val_size + test_size) - 1.0) < 1e-6:
        raise ValueError("train_size + val_size + test_size must sum to 1.0.")

    target_col = CONFIG.schema.target_column
    id_col = CONFIG.schema.id_column

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    # Separate target and exclude customer_id from model features
    y = df[target_col].astype(int).copy()
    drop_cols = [c for c in (target_col, id_col) if c in df.columns]
    X = df.drop(columns=drop_cols).copy()

    # Step 1: Split off training set vs. temp (validation + test)
    temp_size = val_size + test_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=temp_size,
        stratify=y,
        random_state=random_state,
    )

    # Step 2: Split temp into validation and test sets
    relative_test_size = test_size / temp_size
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )

    logger.info(
        "Stratified split complete | train=%d (churn=%.2f%%), val=%d (churn=%.2f%%), test=%d (churn=%.2f%%)",
        len(X_train),
        y_train.mean() * 100.0,
        len(X_val),
        y_val.mean() * 100.0,
        len(X_test),
        y_test.mean() * 100.0,
    )

    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )

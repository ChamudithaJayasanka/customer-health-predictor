"""Unit tests for synthetic SaaS dataset generation and validation (TASK 02)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.generate_dataset import generate_synthetic_dataset, save_synthetic_dataset
from src.data.validate_dataset import validate_dataset


def test_reproducible_generation() -> None:
    """Same random seed produces identical synthetic datasets."""
    df_a = generate_synthetic_dataset(n_customers=200, seed=42)
    df_b = generate_synthetic_dataset(n_customers=200, seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_generated_dataset_passes_all_validation_checks(tmp_path: Path) -> None:
    """Saved 5,000-row dataset passes every schema, dtype, range, and logic check."""
    csv_path = save_synthetic_dataset(output_path=tmp_path / "synthetic_customers.csv")
    df = pd.read_csv(csv_path)
    errors = validate_dataset(df)
    assert errors == []

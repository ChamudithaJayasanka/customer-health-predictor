"""Reusable CSV loading and schema validation helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)


def validate_required_columns(
    df: pd.DataFrame,
    require_target: bool = False,
) -> list[str]:
    """Return a list of missing required columns for a customer DataFrame."""
    required = list(CONFIG.schema.required_input_columns)
    if require_target:
        required.append(CONFIG.schema.target_column)
    return [col for col in required if col not in df.columns]


def load_customer_csv(
    path: Path | str,
    require_target: bool = False,
) -> pd.DataFrame:
    """Load a customer CSV file and validate that required columns exist.

    Args:
        path: Path to the CSV file.
        require_target: If True, also require the ``churn`` target column.

    Returns:
        Loaded Pandas DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Customer dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = validate_required_columns(df, require_target=require_target)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")

    logger.info("Loaded %d customer records from %s", len(df), csv_path)
    return df

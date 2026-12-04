"""Feature preprocessing pipeline interfaces (to be implemented in later phase)."""

from __future__ import annotations

import pandas as pd

from src.config import CONFIG


def select_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the DataFrame containing only predictive feature columns."""
    missing = [c for c in CONFIG.schema.feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[list(CONFIG.schema.feature_columns)].copy()

"""Batch and single-customer churn prediction interface (placeholder)."""

from __future__ import annotations

import pandas as pd


class ChurnPredictor:
    """Interface for churn probability inference (to be wired to trained models)."""

    def predict_proba(self, features: pd.DataFrame) -> pd.Series:
        """Predict churn probabilities for the provided customer feature DataFrame."""
        raise NotImplementedError(
            "Model inference is not implemented yet. Train a model in a later phase."
        )

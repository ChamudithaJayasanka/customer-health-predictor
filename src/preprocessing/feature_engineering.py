"""Reusable SaaS Customer Feature Engineering Transformer (TASK 04).

Defines a Scikit-learn-compatible stateless transformer that creates domain-
specific SaaS engagement, billing-friction, and distribution-stabilized
features strictly row-by-row (preventing data leakage) and excludes
non-predictive identifiers such as ``customer_id``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import CONFIG

ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "logins_per_active_day",
    "total_monthly_minutes",
    "active_day_ratio",
    "engagement_index",
    "friction_score",
    "is_dormant",
    "is_declining_usage",
    "log_monthly_revenue",
    "log_days_since_last_login",
)

ALL_NUMERIC_FEATURES: tuple[str, ...] = (
    CONFIG.schema.numeric_features + ENGINEERED_NUMERIC_FEATURES
)
ALL_CATEGORICAL_FEATURES: tuple[str, ...] = CONFIG.schema.categorical_features


class SaaSFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create SaaS engagement and friction features from raw customer columns.

    - Explicitly drops ``customer_id`` and ``churn`` if present.
    - Preserves ``NaN`` values in derived features when source inputs are
      missing so downstream imputers (fit only on training data) handle them
      without leakage.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SaaSFeatureEngineer":
        """Stateless transformer: validate presence of expected raw features."""
        self._validate_input(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with raw predictive features plus engineered features."""
        self._validate_input(X)

        # Keep only predictive raw columns (excludes customer_id and churn)
        df = X[list(CONFIG.schema.feature_columns)].copy()

        # Coerce numeric columns cleanly (non-numeric strings become NaN for imputation)
        for col in CONFIG.schema.numeric_features:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        active_days = df["active_days"]
        monthly_logins = df["monthly_logins"]
        avg_session = df["avg_session_minutes"]
        feature_adoption = df["feature_adoption"]
        support_tickets = df["support_tickets_30d"]
        payment_failures = df["payment_failures_90d"]
        usage_change = df["usage_change_pct"]
        monthly_revenue = df["monthly_revenue"]
        days_since_login = df["days_since_last_login"]

        # 1. Session intensity per active day (0 when active_days == 0; NaN if missing)
        df["logins_per_active_day"] = np.where(
            active_days.isna() | monthly_logins.isna(),
            np.nan,
            np.where(active_days > 0, monthly_logins / np.where(active_days > 0, active_days, 1.0), 0.0),
        )

        # 2. Total monthly time spent in product (minutes)
        df["total_monthly_minutes"] = monthly_logins * avg_session

        # 3. Fraction of days active in the 30-day window [0, 1]
        df["active_day_ratio"] = active_days / 30.0

        # 4. Composite engagement index in [0, 1]
        session_norm = np.clip(avg_session / 60.0, 0.0, 1.0)
        df["engagement_index"] = (
            0.40 * df["active_day_ratio"]
            + 0.40 * feature_adoption
            + 0.20 * session_norm
        )

        # 5. Combined support and billing friction score (weights payment failures 2x)
        df["friction_score"] = support_tickets + 2.0 * payment_failures

        # 6. Dormancy indicator (captures steep churn jump at active_days == 0)
        df["is_dormant"] = np.where(
            active_days.isna(),
            np.nan,
            (active_days == 0).astype(float),
        )

        # 7. Steep usage decline indicator (usage dropped more than 15%)
        df["is_declining_usage"] = np.where(
            usage_change.isna(),
            np.nan,
            (usage_change < -15.0).astype(float),
        )

        # 8. Log-transformed right-skewed monetary and inactivity features
        df["log_monthly_revenue"] = np.where(
            monthly_revenue.isna(),
            np.nan,
            np.log1p(np.maximum(monthly_revenue, 0.0)),
        )
        df["log_days_since_last_login"] = np.where(
            days_since_login.isna(),
            np.nan,
            np.log1p(np.maximum(days_since_login, 0.0)),
        )

        ordered_cols = list(ALL_NUMERIC_FEATURES) + list(ALL_CATEGORICAL_FEATURES)
        return df[ordered_cols]

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"SaaSFeatureEngineer expects a pandas DataFrame, got {type(X).__name__}.")
        missing = [c for c in CONFIG.schema.feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for feature engineering: {missing}")

"""End-to-End Customer Churn & Health Prediction Service (TASK 09).

Connects all project components into a single reusable inference service:
1. Validate uploaded customer CSV (no ``churn`` column required)
2. Run saved end-to-end ML pipeline (``artifacts/churn_model.joblib``)
3. Compute multi-factor customer health scores (0-100)
4. Classify risk categories (Healthy / At Risk / Critical)
5. Generate prioritized retention recommendations and risk factors
6. Return a structured results DataFrame
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import CONFIG
from src.health.health_score import (
    DEFAULT_HEALTH_BENCHMARKS,
    DEFAULT_HEALTH_WEIGHTS,
    HealthBenchmarks,
    HealthScoreWeights,
    calculate_customer_health,
)
from src.health.risk_classifier import DEFAULT_RISK_THRESHOLDS, RiskThresholds
from src.models.registry import load_artifact
from src.models.train import MODEL_ARTIFACT_FILENAME
from src.prediction.upload_validator import (
    load_and_validate_upload,
    validate_uploaded_dataframe,
)
from src.recommendations.recommendation_service import RecommendationService
from src.recommendations.rule_engine import DEFAULT_RULES_CONFIG, RecommendationRulesConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

OUTPUT_RESULT_COLUMNS: tuple[str, ...] = (
    "customer_id",
    "churn_probability",
    "health_score",
    "risk_category",
    "recommended_actions",
    "risk_factors",
)


class PredictionService:
    """Reusable end-to-end prediction, health scoring, and recommendation service."""

    def __init__(
        self,
        model: Pipeline | None = None,
        model_filename: str = MODEL_ARTIFACT_FILENAME,
        artifacts_dir: Path | None = None,
        health_weights: HealthScoreWeights = DEFAULT_HEALTH_WEIGHTS,
        health_benchmarks: HealthBenchmarks = DEFAULT_HEALTH_BENCHMARKS,
        risk_thresholds: RiskThresholds = DEFAULT_RISK_THRESHOLDS,
        rules_config: RecommendationRulesConfig = DEFAULT_RULES_CONFIG,
    ) -> None:
        self.model: Pipeline = (
            model
            if model is not None
            else load_artifact(model_filename, artifacts_dir=artifacts_dir)
        )
        self.health_weights = health_weights
        self.health_benchmarks = health_benchmarks
        self.risk_thresholds = risk_thresholds
        self.recommendation_service = RecommendationService(rules_config=rules_config)
        self._training_medians = self._extract_training_medians()

    def _extract_training_medians(self) -> dict[str, float]:
        """Extract training-fitted median imputation values from the bundled pipeline."""
        medians: dict[str, float] = {}
        try:
            preprocessor = self.model.named_steps["preprocessor"]
            col_tf = preprocessor.named_steps["column_transformer"]
            num_pipe = col_tf.named_transformers_["num"]
            imputer = num_pipe.named_steps["imputer"]
            num_cols = list(col_tf.transformers_[0][2])
            for col, val in zip(num_cols, imputer.statistics_):
                medians[str(col)] = float(val)
        except (KeyError, AttributeError, IndexError):
            logger.debug("Could not extract training medians from pipeline; using safe defaults.")
        return medians

    def _fill_missing_for_scoring(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing numeric fields using training medians for health/rule evaluation."""
        filled = df.copy()
        for col in CONFIG.schema.numeric_features:
            if filled[col].isna().any():
                fallback = self._training_medians.get(col, 0.0)
                filled[col] = filled[col].fillna(fallback)
        return filled

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        include_input_features: bool = False,
        include_details: bool = False,
    ) -> pd.DataFrame:
        """Run full end-to-end prediction workflow on an uploaded DataFrame.

        Args:
            df: Uploaded customer DataFrame (does not require ``churn``).
            include_input_features: If True, append original customer feature columns.
            include_details: If True, include structured recommendation detail lists.

        Returns:
            Structured results DataFrame with required output columns:
            ``customer_id``, ``churn_probability``, ``health_score``,
            ``risk_category``, ``recommended_actions``, ``risk_factors``.
        """
        validation = validate_uploaded_dataframe(df)
        cleaned = validation.cleaned_df

        # 1. Predict churn probabilities via saved Pipeline (handles preprocessing + imputation)
        feature_input = cleaned[list(CONFIG.schema.feature_columns)]
        churn_probs = np.clip(self.model.predict_proba(feature_input)[:, 1], 0.0, 1.0)

        # 2. Impute any missing raw values consistently with training medians for health & rules
        scoring_df = self._fill_missing_for_scoring(cleaned)

        records: list[dict[str, Any]] = []
        for idx, row in scoring_df.iterrows():
            prob = float(churn_probs[idx])
            health_res = calculate_customer_health(
                churn_probability=prob,
                monthly_logins=row["monthly_logins"],
                active_days=row["active_days"],
                feature_adoption=row["feature_adoption"],
                usage_change_pct=row["usage_change_pct"],
                support_tickets_30d=row["support_tickets_30d"],
                payment_failures_90d=row["payment_failures_90d"],
                weights=self.health_weights,
                benchmarks=self.health_benchmarks,
                thresholds=self.risk_thresholds,
            )

            customer_context = row.to_dict()
            customer_context["churn_probability"] = round(prob, 4)
            customer_context["health_score"] = health_res.health_score
            customer_context["risk_category"] = health_res.risk_category

            rec_report = self.recommendation_service.recommend_for_customer(customer_context)

            entry: dict[str, Any] = {
                "customer_id": str(row["customer_id"]),
                "churn_probability": round(prob, 4),
                "health_score": health_res.health_score,
                "risk_category": health_res.risk_category,
                "recommended_actions": rec_report.summary_actions(),
                "risk_factors": ", ".join(rec_report.triggered_signals) if rec_report.triggered_signals else "none",
            }
            if include_details:
                entry["recommendation_details"] = [r.to_dict() for r in rec_report.recommendations]
                entry["health_components"] = health_res.component_scores
            records.append(entry)

        results_df = pd.DataFrame(records)

        if include_input_features:
            feature_cols = cleaned.drop(columns=["customer_id"])
            results_df = pd.concat([results_df, feature_cols], axis=1)

        logger.info(
            "Predicted %d customer(s) | Healthy=%d, At Risk=%d, Critical=%d",
            len(results_df),
            int((results_df["risk_category"] == "Healthy").sum()),
            int((results_df["risk_category"] == "At Risk").sum()),
            int((results_df["risk_category"] == "Critical").sum()),
        )
        return results_df

    def predict_csv(
        self,
        source: Path | str | IO[Any],
        include_input_features: bool = False,
        include_details: bool = False,
    ) -> pd.DataFrame:
        """Load, validate, and score a customer CSV from a path or uploaded file buffer."""
        validation = load_and_validate_upload(source)
        return self.predict_dataframe(
            validation.cleaned_df,
            include_input_features=include_input_features,
            include_details=include_details,
        )

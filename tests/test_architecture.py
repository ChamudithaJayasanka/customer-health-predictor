"""Architecture verification tests: config, logging, imports, and core helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG, PROJECT_ROOT, ensure_project_directories
from src.data import load_customer_csv, validate_required_columns
from src.evaluation import compute_classification_metrics
from src.health import (
    churn_probability_to_health_score,
    classify_health_status,
    score_probabilities_array,
)
from src.models import load_artifact, save_artifact
from src.prediction import ChurnPredictor
from src.preprocessing import select_feature_columns
from src.recommendations import recommend_actions
from src.utils import get_logger, load_json, save_json


def test_project_root_and_relative_paths() -> None:
    """All configured paths resolve inside PROJECT_ROOT via pathlib."""
    assert isinstance(PROJECT_ROOT, Path)
    assert CONFIG.paths.root == PROJECT_ROOT
    assert CONFIG.paths.data_dir == PROJECT_ROOT / "data"
    assert CONFIG.paths.artifacts_dir == PROJECT_ROOT / "artifacts"
    assert CONFIG.paths.reports_dir == PROJECT_ROOT / "reports"
    ensure_project_directories()
    assert CONFIG.paths.raw_data_dir.is_dir()
    assert CONFIG.paths.processed_data_dir.is_dir()
    assert CONFIG.paths.sample_data_dir.is_dir()


def test_logger_setup_without_duplicate_handlers(tmp_path: Path) -> None:
    """Logger initializes cleanly and supports optional file logging."""
    log_path = tmp_path / "test.log"
    logger = get_logger("test.architecture", log_to_file=True, log_file=log_path)
    logger_again = get_logger("test.architecture", log_to_file=True, log_file=log_path)
    assert logger is logger_again
    logger.info("Architecture smoke test log entry")
    assert log_path.exists()
    assert "Architecture smoke test log entry" in log_path.read_text(encoding="utf-8")


def test_health_score_and_tier_classification() -> None:
    """Health scores and tier thresholds behave consistently."""
    assert churn_probability_to_health_score(0.10) == 90.0
    assert churn_probability_to_health_score(0.50) == 50.0
    assert churn_probability_to_health_score(0.85) == 15.0

    assert classify_health_status(85.0) == "Healthy"
    assert classify_health_status(70.0) == "Healthy"
    assert classify_health_status(55.0) == "At Risk"
    assert classify_health_status(40.0) == "At Risk"
    assert classify_health_status(25.0) == "Critical"

    scores, statuses = score_probabilities_array(np.array([0.1, 0.45, 0.8]))
    assert list(scores) == [90.0, 55.0, 20.0]
    assert statuses == ["Healthy", "At Risk", "Critical"]

    with pytest.raises(ValueError):
        churn_probability_to_health_score(1.5)


def test_csv_loader_and_feature_selection(tmp_path: Path) -> None:
    """CSV loader validates schema and feature selection excludes customer_id."""
    sample_row = {
        "customer_id": "CUST_00001",
        "tenure_months": 12,
        "monthly_logins": 25,
        "active_days": 15,
        "feature_adoption": 0.65,
        "avg_session_minutes": 22.5,
        "support_tickets_30d": 1,
        "payment_failures_90d": 0,
        "days_since_last_login": 2,
        "plan_type": "Pro",
        "monthly_revenue": 249.0,
        "usage_change_pct": 5.5,
        "churn": 0,
    }
    csv_file = tmp_path / "sample.csv"
    pd.DataFrame([sample_row]).to_csv(csv_file, index=False)

    loaded = load_customer_csv(csv_file, require_target=True)
    assert len(loaded) == 1
    assert validate_required_columns(loaded, require_target=True) == []

    features = select_feature_columns(loaded)
    assert "customer_id" not in features.columns
    assert "churn" not in features.columns
    assert list(features.columns) == list(CONFIG.schema.feature_columns)


def test_artifact_and_json_roundtrip(tmp_path: Path) -> None:
    """Joblib and JSON persistence helpers round-trip cleanly."""
    payload = {"model": "placeholder", "seed": CONFIG.random_seed}
    save_artifact(payload, "dummy.joblib", artifacts_dir=tmp_path)
    assert load_artifact("dummy.joblib", artifacts_dir=tmp_path) == payload

    json_path = tmp_path / "meta.json"
    save_json(payload, json_path)
    assert load_json(json_path) == payload


def test_placeholders_and_recommendations() -> None:
    """Scaffolded interfaces are importable and return expected behavior."""
    actions = recommend_actions("Critical")
    assert len(actions) == 1
    assert actions[0].priority == "High"

    predictor = ChurnPredictor()
    with pytest.raises(NotImplementedError):
        predictor.predict_proba(pd.DataFrame())

    metrics = compute_classification_metrics(np.array([0, 1]), np.array([0.2, 0.8]))
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1_score"] == 1.0

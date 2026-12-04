"""Unit tests for churn prediction models, metrics, and selection (TASK 05)."""

from __future__ import annotations

import numpy as np

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.evaluation.evaluate_model import compute_expected_calibration_error
from src.evaluation.explainability import compute_shap_contributions, explain_single_customer
from src.evaluation.metrics import compute_classification_metrics
from src.models.model_selection import select_best_model
from src.models.registry import load_artifact
from src.models.train import MODEL_ARTIFACT_FILENAME


def test_compute_classification_metrics_values() -> None:
    """Classification metrics return expected values and confusion matrix counts."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)

    assert m["roc_auc"] == 0.75
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1_score"] == 0.5
    assert m["confusion_matrix"]["tn"] == 1
    assert m["confusion_matrix"]["fp"] == 1
    assert m["confusion_matrix"]["fn"] == 1
    assert m["confusion_matrix"]["tp"] == 1


def test_select_best_model_uses_validation_roc_auc() -> None:
    """Model selection picks highest validation ROC-AUC and breaks ties via F1."""
    mock_results = {
        "ModelA": {"estimator": "A", "validation_metrics": {"roc_auc": 0.88, "f1_score": 0.60}},
        "ModelB": {"estimator": "B", "validation_metrics": {"roc_auc": 0.91, "f1_score": 0.62}},
        "ModelC": {"estimator": "C", "validation_metrics": {"roc_auc": 0.91, "f1_score": 0.68}},
    }
    best_name, best_res = select_best_model(mock_results)
    assert best_name == "ModelC"
    assert best_res["estimator"] == "C"


def test_saved_churn_model_artifact_predicts_raw_csv() -> None:
    """Persisted churn_model.joblib accepts raw customer CSVs and outputs probabilities."""
    model_path = CONFIG.paths.artifacts_dir / MODEL_ARTIFACT_FILENAME
    assert model_path.exists(), "Run 'python -m src.models.train' before running model tests."

    model = load_artifact(MODEL_ARTIFACT_FILENAME)
    raw_df = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True).head(15)
    raw_no_target = raw_df.drop(columns=["churn"])

    probs = model.predict_proba(raw_no_target)[:, 1]
    assert probs.shape == (15,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_shap_explainability_and_calibration_error() -> None:
    """Linear SHAP contributions and ECE calibration metric compute cleanly."""
    model = load_artifact(MODEL_ARTIFACT_FILENAME)
    raw_df = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True).head(40)
    X_sample = raw_df.drop(columns=["churn", "customer_id"])

    shap_vals, feat_names, method = compute_shap_contributions(model, X_sample, X_sample.head(5))
    assert shap_vals.shape == (5, len(feat_names))
    assert "SHAP" in method

    drivers = explain_single_customer(shap_vals[0], feat_names, top_n=5)
    assert len(drivers) == 5

    ece = compute_expected_calibration_error(np.array([0, 0, 1, 1]), np.array([0.05, 0.15, 0.85, 0.95]))
    assert 0.0 <= ece <= 0.15

"""Unit tests for the Recommendation Action-Usefulness Evaluation Framework (TASK 11)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.action_evaluation import (
    DEFAULT_RUBRIC_PATH,
    compute_inter_reviewer_agreement,
    evaluate_action_rubric,
    validate_and_score_rubric,
)


def test_rubric_scoring_and_validation() -> None:
    """Rubric validator computes exact /20 totals and percentages and rejects out-of-range scores."""
    df = pd.DataFrame(
        [
            {"eval_id": "E1", "category": "Billing", "reviewer_id": "R1", "relevance": 5, "specificity": 4, "feasibility": 5, "business_impact": 4},
            {"eval_id": "E1", "category": "Billing", "reviewer_id": "R2", "relevance": 5, "specificity": 4, "feasibility": 4, "business_impact": 4},
        ]
    )
    scored = validate_and_score_rubric(df)
    assert list(scored["total_score"]) == [18.0, 17.0]
    assert list(scored["usefulness_pct"]) == [90.0, 85.0]

    bad = df.copy()
    bad.loc[0, "relevance"] = 6
    with pytest.raises(ValueError, match="between 1 and 5"):
        validate_and_score_rubric(bad)


def test_inter_reviewer_agreement_metrics() -> None:
    """Multi-reviewer agreement reports exact/within-1 percentages and weighted kappa."""
    df = pd.DataFrame(
        [
            {"eval_id": "E1", "category": "Billing", "reviewer_id": "A", "relevance": 5, "specificity": 4, "feasibility": 5, "business_impact": 4},
            {"eval_id": "E2", "category": "Growth", "reviewer_id": "A", "relevance": 3, "specificity": 3, "feasibility": 4, "business_impact": 3},
            {"eval_id": "E1", "category": "Billing", "reviewer_id": "B", "relevance": 5, "specificity": 4, "feasibility": 4, "business_impact": 4},
            {"eval_id": "E2", "category": "Growth", "reviewer_id": "B", "relevance": 3, "specificity": 3, "feasibility": 4, "business_impact": 3},
        ]
    )
    scored = validate_and_score_rubric(df)
    agr = compute_inter_reviewer_agreement(scored)
    assert agr["multi_reviewer"] is True
    assert agr["n_paired_items"] == 2
    assert agr["dimension_agreement"]["relevance"]["exact_agreement_pct"] == 100.0
    assert agr["dimension_agreement"]["feasibility"]["within_1_pct"] == 100.0


def test_default_action_rubric_evaluates_end_to_end(tmp_path) -> None:
    """Persisted data/sample/action_rubric.csv (40 recommendations) evaluates cleanly."""
    assert DEFAULT_RUBRIC_PATH.exists()
    res = evaluate_action_rubric(
        rubric_path=DEFAULT_RUBRIC_PATH,
        report_path=tmp_path / "action_report.md",
        figures_dir=tmp_path / "figures",
    )
    assert 30 <= res["n_unique_recommendations"] <= 50
    assert 0.0 <= res["mean_usefulness_pct"] <= 100.0
    assert res["agreement"]["multi_reviewer"] is True
    assert (tmp_path / "action_report.md").exists()

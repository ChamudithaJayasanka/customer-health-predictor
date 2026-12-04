"""End-to-End Churn Model Training, Selection & Evaluation Pipeline (TASK 05).

Workflow:
1. Load data/raw/synthetic_customers.csv and perform stratified 70/15/15 split.
2. Tune Logistic Regression, Random Forest, and XGBoost on training data using
   5-fold Stratified CV (ROC-AUC) with Task 04 preprocessing inside each fold.
3. Compare all models on the validation set.
4. Select the winning model strictly based on validation ROC-AUC.
5. Evaluate ONLY the selected model on the held-out test set.
6. Persist artifacts/churn_model.joblib, reports/model_metrics.json,
   reports/model_comparison.md, and reports/figures/model_comparison_roc.png.

Usage:
    python -m src.models.train
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.evaluation.metrics import compute_classification_metrics
from src.models.model_comparison import compare_models
from src.models.model_selection import select_best_model
from src.models.registry import save_artifact
from src.preprocessing.split_data import split_customer_data
from src.utils.io import save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_ARTIFACT_FILENAME = "churn_model.joblib"


def _save_validation_roc_plot(
    comparison_results: dict[str, dict[str, Any]],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    output_path: Path,
) -> Path:
    """Plot and save validation ROC curves for all candidate models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {
        "Logistic Regression": "#2A9D8F",
        "Random Forest": "#457B9D",
        "XGBoost": "#E76F51",
    }

    for name, res in comparison_results.items():
        probs = res["estimator"].predict_proba(X_val)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, probs)
        auc = res["validation_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, lw=2.2, color=colors.get(name), label=f"{name} (Val AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Baseline (AUC = 0.5000)")
    ax.set_title("Validation ROC Curve Comparison", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _render_markdown_report(metrics_payload: dict[str, Any]) -> str:
    """Render reports/model_comparison.md from structured evaluation metrics."""
    selected = metrics_payload["selected_model"]
    models = metrics_payload["models"]
    test_m = metrics_payload["held_out_test_metrics"]
    splits = metrics_payload["dataset_splits"]

    lines: list[str] = [
        "# Churn Prediction Model Comparison Report",
        "",
        f"**Selected Model:** `{selected}`  ",
        "**Primary Selection Metric:** Validation `ROC-AUC` (held-out test set used only after selection)  ",
        f"**Dataset Splits:** Train `{splits['n_train']:,}` (`{splits['train_churn_rate']*100:.2f}%` churn) | "
        f"Validation `{splits['n_val']:,}` (`{splits['val_churn_rate']*100:.2f}%` churn) | "
        f"Test `{splits['n_test']:,}` (`{splits['test_churn_rate']*100:.2f}%` churn)  ",
        f"**Random Seed:** `{metrics_payload['random_seed']}` | **CV Folds:** `{metrics_payload['cv_folds']}` (Stratified)",
        "",
        "> **Important Disclaimer:** All results below were measured on a **synthetic SaaS dataset** "
        "(`data/raw/synthetic_customers.csv`). Synthetic-data performance reflects the controlled "
        "data-generating process and **does not represent expected real-world production performance**.",
        "",
        "---",
        "",
        "## 1. Validation Model Comparison",
        "",
        "| Model | CV ROC-AUC (Mean) | Val ROC-AUC | Val Precision | Val Recall | Val F1-Score | Best Hyperparameters |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for name, info in models.items():
        vm = info["validation_metrics"]
        params_str = ", ".join(f"`{k.replace('model__', '')}={v}`" for k, v in info["best_params"].items())
        marker = " **(Selected)**" if name == selected else ""
        lines.append(
            f"| {name}{marker} | {info['cv_roc_auc_mean']:.4f} | **{vm['roc_auc']:.4f}** | "
            f"{vm['precision']:.4f} | {vm['recall']:.4f} | {vm['f1_score']:.4f} | {params_str} |"
        )

    lines.extend(
        [
            "",
            "### Validation Confusion Matrices (Threshold = 0.50)",
            "",
            "| Model | TN | FP | FN | TP |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, info in models.items():
        cm = info["validation_metrics"]["confusion_matrix"]
        lines.append(f"| {name} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |")

    tcm = test_m["confusion_matrix"]
    lines.extend(
        [
            "",
            "---",
            "",
            f"## 2. Held-Out Test Set Evaluation (`{selected}` Only)",
            "",
            "The held-out test set (`n = 750`) was touched **once**, strictly after model selection on the validation set.",
            "",
            "| Metric | Held-Out Test Value |",
            "| --- | ---: |",
            f"| **ROC-AUC** | **{test_m['roc_auc']:.4f}** |",
            f"| Precision | {test_m['precision']:.4f} |",
            f"| Recall | {test_m['recall']:.4f} |",
            f"| F1-Score | {test_m['f1_score']:.4f} |",
            f"| Confusion Matrix (`[[TN, FP], [FN, TP]]`) | `[[{tcm['tn']}, {tcm['fp']}], [{tcm['fn']}, {tcm['tp']}]]` |",
            "",
            "---",
            "",
            f"## 3. Model Interpretation — Top Features (`{selected}`)",
            "",
        ]
    )

    top_feats = models[selected]["top_features"]
    if top_feats and "signed_coefficient" in top_feats[0]:
        lines.append("| Rank | Feature | Signed Coefficient | Abs Importance | Effect on Churn Risk |")
        lines.append("| ---: | --- | ---: | ---: | --- |")
        for idx, row in enumerate(top_feats, start=1):
            direction = "Increases risk" if row["direction"] == "increases_churn_risk" else "Reduces risk"
            lines.append(
                f"| {idx} | `{row['feature']}` | `{row['signed_coefficient']:+.4f}` | "
                f"{row['importance']:.4f} | {direction} |"
            )
    else:
        lines.append("| Rank | Feature | Importance |")
        lines.append("| ---: | --- | ---: |")
        for idx, row in enumerate(top_feats, start=1):
            lines.append(f"| {idx} | `{row['feature']}` | {row['importance']:.4f} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Methodology & Class Imbalance Notes",
            "",
            "- **Leakage Prevention:** The Task 04 preprocessing pipeline (`SaaSFeatureEngineer` + `ColumnTransformer`) is nested inside each model's Scikit-learn `Pipeline`, ensuring imputers, scalers, and one-hot encoders are fit exclusively inside each CV training fold.",
            "- **Class Imbalance Handling:** With an `17.88%` positive churn rate (~4.6:1 class ratio), class weighting (`class_weight='balanced'` for Logistic Regression / Random Forest and `scale_pos_weight` for XGBoost) was included in the cross-validation search grid so weighting is applied only when justified by CV ROC-AUC.",
            "- **Deployment Readiness:** The saved artifact `artifacts/churn_model.joblib` is a self-contained Scikit-learn `Pipeline` that accepts raw customer usage DataFrames (with or without `customer_id`) and outputs churn probabilities directly.",
            "- **Visualization:** Validation ROC curves are saved in `reports/figures/model_comparison_roc.png`.",
            "",
        ]
    )
    return "\n".join(lines)


def train_and_select_model(
    input_path: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
    cv_folds: int = 5,
    random_state: int = CONFIG.random_seed,
) -> dict[str, Any]:
    """Run full training, CV tuning, validation selection, and held-out test evaluation."""
    source_path = input_path or CONFIG.paths.synthetic_dataset_file
    art_dir = artifacts_dir or CONFIG.paths.artifacts_dir
    rep_dir = reports_dir or CONFIG.paths.reports_dir
    rep_dir.mkdir(parents=True, exist_ok=True)

    df = load_customer_csv(source_path, require_target=True)
    splits = split_customer_data(df, random_state=random_state)

    # 1. Tune and compare candidate models on train/val only
    comparison_results = compare_models(
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    # 2. Select winner strictly on validation ROC-AUC
    best_model_name, best_result = select_best_model(comparison_results, primary_metric="roc_auc")
    best_pipeline = best_result["estimator"]

    # 3. Evaluate ONLY the selected model on the held-out test set
    test_probs = best_pipeline.predict_proba(splits.X_test)[:, 1]
    test_metrics = compute_classification_metrics(splits.y_test.to_numpy(), test_probs)
    logger.info(
        "Held-out TEST metrics (%s) | ROC-AUC=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f",
        best_model_name,
        test_metrics["roc_auc"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1_score"],
    )

    # 4. Persist winning end-to-end model artifact
    model_path = save_artifact(best_pipeline, MODEL_ARTIFACT_FILENAME, artifacts_dir=art_dir)

    # 5. Build JSON-serializable metrics report
    serializable_models = {
        name: {
            "best_params": res["best_params"],
            "cv_roc_auc_mean": res["cv_roc_auc_mean"],
            "validation_metrics": res["validation_metrics"],
            "top_features": res["top_features"],
        }
        for name, res in comparison_results.items()
    }

    metrics_payload: dict[str, Any] = {
        "random_seed": random_state,
        "cv_folds": cv_folds,
        "primary_metric": "roc_auc",
        "selected_model": best_model_name,
        "model_artifact": str(model_path.name),
        "synthetic_data_disclaimer": (
            "Metrics were computed on synthetic SaaS data and do not represent "
            "real-world production model performance."
        ),
        "dataset_splits": {
            "n_train": len(splits.X_train),
            "n_val": len(splits.X_val),
            "n_test": len(splits.X_test),
            "train_churn_rate": round(float(splits.y_train.mean()), 4),
            "val_churn_rate": round(float(splits.y_val.mean()), 4),
            "test_churn_rate": round(float(splits.y_test.mean()), 4),
        },
        "models": serializable_models,
        "held_out_test_metrics": test_metrics,
    }

    metrics_json_path = save_json(metrics_payload, rep_dir / "model_metrics.json")
    report_md_path = rep_dir / "model_comparison.md"
    report_md_path.write_text(_render_markdown_report(metrics_payload), encoding="utf-8")

    roc_plot_path = _save_validation_roc_plot(
        comparison_results=comparison_results,
        X_val=splits.X_val,
        y_val=splits.y_val,
        output_path=rep_dir / "figures" / "model_comparison_roc.png",
    )

    logger.info("Saved model comparison report to %s", report_md_path)
    logger.info("Saved metrics JSON to %s", metrics_json_path)
    logger.info("Saved ROC curve comparison to %s", roc_plot_path)

    return {
        "selected_model": best_model_name,
        "model_path": model_path,
        "metrics_json_path": metrics_json_path,
        "report_md_path": report_md_path,
        "roc_plot_path": roc_plot_path,
        "metrics_payload": metrics_payload,
    }


def main() -> None:
    """CLI entry point for TASK 05 model training and selection."""
    result = train_and_select_model()
    payload = result["metrics_payload"]
    print("\n" + "=" * 72)
    print(f"SELECTED MODEL (by Validation ROC-AUC): {result['selected_model']}")
    print("=" * 72)
    for name, info in payload["models"].items():
        vm = info["validation_metrics"]
        print(
            f"  {name:<20} | CV AUC={info['cv_roc_auc_mean']:.4f} | "
            f"Val AUC={vm['roc_auc']:.4f} | P={vm['precision']:.4f} | "
            f"R={vm['recall']:.4f} | F1={vm['f1_score']:.4f}"
        )
    tm = payload["held_out_test_metrics"]
    print("-" * 72)
    print(
        f"  HELD-OUT TEST ({result['selected_model']}) | "
        f"AUC={tm['roc_auc']:.4f} | P={tm['precision']:.4f} | "
        f"R={tm['recall']:.4f} | F1={tm['f1_score']:.4f}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()

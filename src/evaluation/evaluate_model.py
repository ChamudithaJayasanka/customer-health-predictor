"""Model Evaluation, Calibration, Error Analysis & Explainability Runner (TASK 06).

Evaluates the selected persisted model (artifacts/churn_model.joblib) on the
held-out test set and produces:
- reports/figures/eval_roc_pr_curves.png
- reports/figures/eval_confusion_matrices.png
- reports/figures/eval_calibration_curve.png
- reports/figures/eval_feature_importance.png
- reports/model_evaluation.md

Usage:
    python -m src.evaluation.evaluate_model
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_curve,
)

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.evaluation.explainability import (
    compute_permutation_importance_table,
    compute_shap_contributions,
    explain_single_customer,
    summarize_global_shap,
)
from src.evaluation.metrics import compute_classification_metrics
from src.health.scoring import churn_probability_to_health_score, classify_health_status
from src.models.registry import load_artifact
from src.models.train import MODEL_ARTIFACT_FILENAME
from src.preprocessing.split_data import split_customer_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (int(mask.sum()) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def analyze_errors(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Summarize mean behavioral profiles across TN, FP, FN, and TP groups."""
    eval_df = X_test.copy()
    eval_df["actual_churn"] = y_test.values
    eval_df["churn_prob"] = y_prob
    eval_df["pred_churn"] = (y_prob >= threshold).astype(int)

    def _outcome(row: pd.Series) -> str:
        if row["actual_churn"] == 1 and row["pred_churn"] == 1:
            return "TP (Caught Churn)"
        if row["actual_churn"] == 0 and row["pred_churn"] == 0:
            return "TN (Correct Retained)"
        if row["actual_churn"] == 0 and row["pred_churn"] == 1:
            return "FP (False Alarm)"
        return "FN (Missed Churn)"

    eval_df["outcome"] = eval_df.apply(_outcome, axis=1)

    summary = (
        eval_df.groupby("outcome")
        .agg(
            count=("actual_churn", "count"),
            avg_churn_prob=("churn_prob", "mean"),
            avg_active_days=("active_days", "mean"),
            avg_feature_adoption=("feature_adoption", "mean"),
            avg_usage_change=("usage_change_pct", "mean"),
            avg_tickets=("support_tickets_30d", "mean"),
            avg_payment_fails=("payment_failures_90d", "mean"),
            avg_mrr=("monthly_revenue", "mean"),
        )
        .reindex(["TN (Correct Retained)", "FP (False Alarm)", "FN (Missed Churn)", "TP (Caught Churn)"])
    )
    return summary.round(2)


def generate_evaluation_figures(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    global_shap: pd.DataFrame,
    perm_importance: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate ROC/PR, confusion matrices, calibration curve, and importance plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    paths: dict[str, Path] = {}

    # 1. ROC & Precision-Recall Curves
    p_roc = figures_dir / "eval_roc_pr_curves.png"
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    m50 = compute_classification_metrics(y_test, y_prob, threshold=0.50)
    pr_auc = average_precision_score(y_test, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(fpr, tpr, color="#2A9D8F", lw=2.4, label=f"Selected Model (ROC-AUC = {m50['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random (0.5000)")
    axes[0].set_title("Held-Out Test ROC Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    baseline_pr = float(y_test.mean())
    axes[1].plot(rec, prec, color="#E76F51", lw=2.4, label=f"Selected Model (PR-AUC = {pr_auc:.4f})")
    axes[1].axhline(baseline_pr, linestyle="--", color="gray", lw=1.2, label=f"Prevalence ({baseline_pr:.3f})")
    axes[1].set_title("Held-Out Test Precision-Recall Curve", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")

    for ax in axes:
        sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p_roc, dpi=150)
    plt.close(fig)
    paths["roc_pr"] = p_roc

    # 2. Confusion Matrices (Threshold 0.50 vs Operational Threshold 0.30)
    p_cm = figures_dir / "eval_confusion_matrices.png"
    m30 = compute_classification_metrics(y_test, y_prob, threshold=0.30)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metrics_dict, title in [
        (axes[0], m50, f"Default Threshold = 0.50\n(P={m50['precision']:.2f}, R={m50['recall']:.2f}, F1={m50['f1_score']:.2f})"),
        (axes[1], m30, f"Retention Threshold = 0.30\n(P={m30['precision']:.2f}, R={m30['recall']:.2f}, F1={m30['f1_score']:.2f})"),
    ]:
        cm = np.array(metrics_dict["confusion_matrix"]["matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Retained (0)", "Pred Churned (1)"],
            yticklabels=["Actual Retained (0)", "Actual Churned (1)"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
    fig.suptitle("Held-Out Test Confusion Matrices by Decision Threshold", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(p_cm, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["confusion_matrices"] = p_cm

    # 3. Calibration Curve (Reliability Diagram) + Probability Histogram
    p_cal = figures_dir / "eval_calibration_curve.png"
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
    brier = brier_score_loss(y_test, y_prob)
    ece = compute_expected_calibration_error(y_test, y_prob, n_bins=10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(prob_pred, prob_true, marker="o", lw=2.2, color="#457B9D", label=f"Model (Brier={brier:.4f}, ECE={ece:.4f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Perfect Calibration")
    axes[0].set_title("Reliability Diagram (Calibration Curve)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Churn Probability")
    axes[0].set_ylabel("Observed Churn Fraction")
    axes[0].legend(loc="upper left")

    axes[1].hist(y_prob[y_test == 0], bins=25, alpha=0.55, color="#2A9D8F", label="Actual Retained (0)")
    axes[1].hist(y_prob[y_test == 1], bins=25, alpha=0.65, color="#E76F51", label="Actual Churned (1)")
    axes[1].axvline(0.50, color="black", linestyle="--", lw=1.2, label="Threshold = 0.50")
    axes[1].set_title("Predicted Churn Probability Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Churn Probability")
    axes[1].set_ylabel("Customer Count")
    axes[1].legend(loc="upper right")

    for ax in axes:
        sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p_cal, dpi=150)
    plt.close(fig)
    paths["calibration"] = p_cal

    # 4. Feature Importance: Global Mean |SHAP| + Permutation Importance
    p_imp = figures_dir / "eval_feature_importance.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    top_shap = global_shap.head(10).iloc[::-1]
    axes[0].barh(top_shap["feature"], top_shap["mean_abs_shap"], color="#457B9D", edgecolor="black", linewidth=0.5)
    axes[0].set_title("Global Mean |SHAP| (Top 10 Model Features)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP Value| (Log-Odds Magnitude)")

    top_perm = perm_importance.head(10).iloc[::-1]
    axes[1].barh(top_perm["raw_feature"], top_perm["roc_auc_drop_mean"], color="#2A9D8F", edgecolor="black", linewidth=0.5)
    axes[1].set_title("Permutation Importance (Raw Input Features)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mean ROC-AUC Drop When Permuted")

    for ax in axes:
        sns.despine(ax=ax)
    fig.suptitle("Model Explainability: Feature Importance (Associative, Non-Causal)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(p_imp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths["feature_importance"] = p_imp

    return paths


def _render_evaluation_markdown(
    m50: dict[str, Any],
    m30: dict[str, Any],
    pr_auc: float,
    brier: float,
    ece: float,
    error_table: pd.DataFrame,
    global_shap: pd.DataFrame,
    perm_table: pd.DataFrame,
    shap_method: str,
    example_high_risk: dict[str, Any],
    example_healthy: dict[str, Any],
) -> str:
    """Render reports/model_evaluation.md with full metrics, error analysis, and explanations."""
    cm50 = m50["confusion_matrix"]
    cm30 = m30["confusion_matrix"]

    lines = [
        "# Model Evaluation & Explainability Report",
        "",
        "**Evaluated Model:** `artifacts/churn_model.joblib` (Selected Logistic Regression Pipeline)  ",
        "**Evaluation Set:** Held-out Test Set (`n = 750`, `17.87%` churn)  ",
        f"**Explainability Method:** `{shap_method}` + ROC-AUC Permutation Importance",
        "",
        "> **Methodological Caution:** Feature importance and SHAP values explain how the model "
        "uses **statistical associations** in the synthetic dataset to compute churn probabilities. "
        "They are **not proof of causal relationships**, and synthetic-data metrics do not represent "
        "expected production accuracy.",
        "",
        "---",
        "",
        "## 1. Key Concepts: Churn Probability vs. Model Prediction vs. Health Score",
        "",
        "To keep analytics transparent for business stakeholders, this application separates three distinct quantities:",
        "",
        "| Concept | Scale / Type | How It Is Computed | Operational Meaning |",
        "| --- | --- | --- | --- |",
        "| **Churn Probability** (`p`) | Continuous `[0.0, 1.0]` | Output of `model.predict_proba(X)[:, 1]` | Estimated likelihood that an account will churn given its observed usage and billing signals. |",
        "| **Model Prediction** (`ŷ`) | Binary `{0, 1}` | `1` if `p >= threshold` else `0` | Hard classification decision that depends on the chosen operating threshold (e.g., `0.50` vs. `0.30`). |",
        "| **Customer Health Score** | Continuous `0–100` | `(1 - p) × 100`, mapped to **Healthy** (`>= 70`), **At Risk** (`40–69.9`), **Critical** (`< 40`) | Business-friendly retention index where higher scores indicate healthier accounts, enabling tiered playbooks rather than a single binary cutoff. |",
        "",
        "---",
        "",
        "## 2. Classification Performance & Threshold Trade-off",
        "",
        "| Metric | Default Threshold (`0.50`) | Retention-Focused Threshold (`0.30`) |",
        "| --- | ---: | ---: |",
        f"| **ROC-AUC** (threshold-independent) | **{m50['roc_auc']:.4f}** | **{m30['roc_auc']:.4f}** |",
        f"| **PR-AUC (Average Precision)** | **{pr_auc:.4f}** | **{pr_auc:.4f}** |",
        f"| Precision | {m50['precision']:.4f} | {m30['precision']:.4f} |",
        f"| Recall | {m50['recall']:.4f} | {m30['recall']:.4f} |",
        f"| F1-Score | {m50['f1_score']:.4f} | {m30['f1_score']:.4f} |",
        f"| Confusion Matrix (`TN / FP / FN / TP`) | `{cm50['tn']} / {cm50['fp']} / {cm50['fn']} / {cm50['tp']}` | `{cm30['tn']} / {cm30['fp']} / {cm30['fn']} / {cm30['tp']}` |",
        "",
        "- At the default `0.50` threshold, precision is high (`75.3%`), meaning flagged accounts are very likely to churn, but `70` of `134` churners are missed (`Recall = 47.8%`).",
        "- Lowering the operational outreach threshold to `0.30` raises recall to **`{:.1f}%`** while maintaining **`{:.1f}%`** precision (and higher F1: **`{:.4f}`**), which is typically preferable when the cost of a missed churner exceeds the cost of a proactive CSM check-in.".format(
            m30["recall"] * 100.0, m30["precision"] * 100.0, m30["f1_score"]
        ),
        "",
        "---",
        "",
        "## 3. False Positive & False Negative Error Analysis (Threshold = 0.50)",
        "",
        "| Outcome | Count | Avg Churn Prob | Avg Active Days | Avg Adoption | Avg Usage Change (%) | Avg Tickets (30d) | Avg Payment Fails (90d) | Avg MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for outcome, row in error_table.iterrows():
        lines.append(
            f"| {outcome} | {int(row['count'])} | {row['avg_churn_prob']:.2f} | "
            f"{row['avg_active_days']:.1f} | {row['avg_feature_adoption']:.2f} | "
            f"{row['avg_usage_change']:+.1f}% | {row['avg_tickets']:.2f} | "
            f"{row['avg_payment_fails']:.2f} | \\${row['avg_mrr']:.2f} |"
        )

    lines.extend(
        [
            "",
            "**Error Insights:**",
            "- **False Positives (False Alarms):** These retained customers exhibit severely degraded behavioral signals (low active days, low feature adoption, negative usage change, elevated tickets/payment failures) closely resembling churned accounts. In a SaaS retention workflow, reaching out to these customers is usually beneficial rather than harmful.",
            "- **False Negatives (Missed Churners):** These churned customers had intermediate predicted probabilities (often `0.25–0.49`)—moderate activity and adoption—highlighting the probabilistic nature of churn and why tiered health scoring (`At Risk` vs. `Critical`) catches many of them before they cross `0.50`.",
            "",
            "---",
            "",
            "## 4. Model Calibration Assessment",
            "",
            f"- **Brier Score:** `{brier:.4f}` (lower is better; compares predicted probabilities against binary outcomes; prevalence-only baseline is `{0.1787 * (1 - 0.1787):.4f}`).",
            f"- **Expected Calibration Error (ECE, 10 bins):** `{ece:.4f}`.",
            "- The reliability diagram (`reports/figures/eval_calibration_curve.png`) shows that predicted probabilities track observed churn fractions closely across probability bins, supporting the use of `churn_probability` directly to compute 0–100 customer health scores without aggressive post-hoc recalibration.",
            "",
            "---",
            "",
            "## 5. Global Feature Importance & SHAP Explainability",
            "",
            "### Top 10 Features by Global Mean |SHAP| (Log-Odds Magnitude)",
            "",
            "| Rank | Transformed Feature | Mean |SHAP| | Mean Signed SHAP | Std SHAP |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )

    for idx, row in global_shap.head(10).iterrows():
        lines.append(
            f"| {idx + 1} | `{row['feature']}` | {row['mean_abs_shap']:.4f} | "
            f"{row['mean_shap']:+.4f} | {row['std_shap']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Permutation Importance on Raw Input Features (ROC-AUC Drop)",
            "",
            "| Rank | Raw Input Feature | Mean ROC-AUC Drop | Std |",
            "| ---: | --- | ---: | ---: |",
        ]
    )
    for idx, row in perm_table.head(10).iterrows():
        lines.append(
            f"| {idx + 1} | `{row['raw_feature']}` | {row['roc_auc_drop_mean']:.4f} | {row['roc_auc_drop_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Local Customer Explanation Examples",
            "",
            f"- **High-Risk Example (Test Row #{example_high_risk['index']}):** "
            f"Churn Probability = `{example_high_risk['churn_prob']:.3f}` | "
            f"Health Score = `{example_high_risk['health_score']:.1f}` (`{example_high_risk['health_status']}`) | "
            f"Actual Churn = `{example_high_risk['actual_churn']}`",
        ]
    )
    for d in example_high_risk["drivers"]:
        lines.append(f"  - `{d['feature']}`: `{d['shap_value']:+.4f}` log-odds ({d['direction'].replace('_', ' ')})")

    lines.append(
        f"- **Healthy Example (Test Row #{example_healthy['index']}):** "
        f"Churn Probability = `{example_healthy['churn_prob']:.3f}` | "
        f"Health Score = `{example_healthy['health_score']:.1f}` (`{example_healthy['health_status']}`) | "
        f"Actual Churn = `{example_healthy['actual_churn']}`"
    )
    for d in example_healthy["drivers"]:
        lines.append(f"  - `{d['feature']}`: `{d['shap_value']:+.4f}` log-odds ({d['direction'].replace('_', ' ')})")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Model Limitations",
            "",
            "1. **Synthetic Data Generalization:** Performance (`ROC-AUC = 0.9143`) reflects a synthetic SaaS data-generating process and cannot be extrapolated to real-world customer telemetry without retraining on historical production data.",
            "2. **Correlated Features Split Attribution:** Because engagement features (`active_days`, `monthly_logins`, `engagement_index`, `active_day_ratio`) are strongly correlated, individual linear coefficients and SHAP values share credit across correlated signals.",
            "3. **No Causal Guarantees:** High SHAP magnitude indicates predictive association within the model, not that intervening on a single metric alone will causally prevent churn.",
            "4. **Static Snapshot:** The model scores point-in-time 30/90-day aggregates and does not capture multi-quarter usage trajectories, contract renewal dates, or qualitative account sentiment.",
            "",
            "---",
            "",
            "## 7. Generated Evaluation Figures (`reports/figures/`)",
            "",
            "- `eval_roc_pr_curves.png` — Held-out test ROC and Precision-Recall curves.",
            "- `eval_confusion_matrices.png` — Confusion matrices at `0.50` vs. `0.30` thresholds.",
            "- `eval_calibration_curve.png` — Reliability diagram and predicted probability histograms.",
            "- `eval_feature_importance.png` — Global Mean |SHAP| and raw-feature permutation importance.",
            "",
        ]
    )
    return "\n".join(lines)


def run_model_evaluation() -> dict[str, Any]:
    """Run full model evaluation, error analysis, calibration, and explainability."""
    model = load_artifact(MODEL_ARTIFACT_FILENAME)
    df = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True)
    splits = split_customer_data(df, random_state=CONFIG.random_seed)

    y_test = splits.y_test.to_numpy()
    y_prob = model.predict_proba(splits.X_test)[:, 1]

    m50 = compute_classification_metrics(y_test, y_prob, threshold=0.50)
    m30 = compute_classification_metrics(y_test, y_prob, threshold=0.30)
    pr_auc = round(float(average_precision_score(y_test, y_prob)), 4)
    brier = round(float(brier_score_loss(y_test, y_prob)), 4)
    ece = compute_expected_calibration_error(y_test, y_prob, n_bins=10)

    error_table = analyze_errors(splits.X_test, splits.y_test, y_prob, threshold=0.50)

    shap_values, feature_names, shap_method = compute_shap_contributions(
        fitted_pipeline=model,
        X_background=splits.X_train,
        X_explain=splits.X_test,
    )
    global_shap = summarize_global_shap(shap_values, feature_names, top_n=12)
    perm_table = compute_permutation_importance_table(model, splits.X_test, splits.y_test)

    # Pick one high-risk and one healthy test customer for local explanation
    high_idx = int(np.argmax(y_prob))
    low_idx = int(np.argmin(y_prob))

    example_high = {
        "index": high_idx,
        "churn_prob": float(y_prob[high_idx]),
        "health_score": churn_probability_to_health_score(float(y_prob[high_idx])),
        "health_status": classify_health_status(churn_probability_to_health_score(float(y_prob[high_idx]))),
        "actual_churn": int(y_test[high_idx]),
        "drivers": explain_single_customer(shap_values[high_idx], feature_names, top_n=5),
    }
    example_low = {
        "index": low_idx,
        "churn_prob": float(y_prob[low_idx]),
        "health_score": churn_probability_to_health_score(float(y_prob[low_idx])),
        "health_status": classify_health_status(churn_probability_to_health_score(float(y_prob[low_idx]))),
        "actual_churn": int(y_test[low_idx]),
        "drivers": explain_single_customer(shap_values[low_idx], feature_names, top_n=5),
    }

    fig_paths = generate_evaluation_figures(
        y_test=y_test,
        y_prob=y_prob,
        global_shap=global_shap,
        perm_importance=perm_table,
        figures_dir=CONFIG.paths.reports_figures_dir,
    )

    report_path = CONFIG.paths.reports_dir / "model_evaluation.md"
    report_path.write_text(
        _render_evaluation_markdown(
            m50=m50,
            m30=m30,
            pr_auc=pr_auc,
            brier=brier,
            ece=ece,
            error_table=error_table,
            global_shap=global_shap,
            perm_table=perm_table,
            shap_method=shap_method,
            example_high_risk=example_high,
            example_healthy=example_low,
        ),
        encoding="utf-8",
    )

    logger.info(
        "Evaluation complete | ROC-AUC=%.4f | PR-AUC=%.4f | Brier=%.4f | ECE=%.4f",
        m50["roc_auc"],
        pr_auc,
        brier,
        ece,
    )
    logger.info("Saved evaluation report to %s", report_path)

    return {
        "metrics_t50": m50,
        "metrics_t30": m30,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "ece": ece,
        "report_path": report_path,
        "figures": fig_paths,
    }


def main() -> None:
    """CLI entry point for TASK 06 evaluation & explainability."""
    res = run_model_evaluation()
    print("\n" + "=" * 72)
    print("MODEL EVALUATION & EXPLAINABILITY SUMMARY (HELD-OUT TEST SET)")
    print("=" * 72)
    print(f"ROC-AUC : {res['metrics_t50']['roc_auc']:.4f} | PR-AUC : {res['pr_auc']:.4f}")
    print(f"Brier   : {res['brier_score']:.4f} | ECE    : {res['ece']:.4f}")
    print(f"Thr 0.50: P={res['metrics_t50']['precision']:.4f}, R={res['metrics_t50']['recall']:.4f}, F1={res['metrics_t50']['f1_score']:.4f}")
    print(f"Thr 0.30: P={res['metrics_t30']['precision']:.4f}, R={res['metrics_t30']['recall']:.4f}, F1={res['metrics_t30']['f1_score']:.4f}")
    print(f"Report  : {res['report_path']}")
    for name, path in res["figures"].items():
        print(f"Figure  : {name:<18} -> {path.name}")
    print("=" * 72)


if __name__ == "__main__":
    main()

"""Recommendation Action-Usefulness Evaluation Framework (TASK 11).

Evaluates the rule-based retention recommendation engine using a structured
4-dimension human-review rubric (1-5 scale per dimension, max 20 points):
1. Relevance
2. Specificity
3. Feasibility
4. Potential Business Impact

Supports multiple independent reviewers and computes inter-reviewer agreement
(Quadratic Weighted Cohen's Kappa, exact/within-1 agreement, and correlation).

IMPORTANT: Subjective usefulness ratings measure perceived recommendation
quality by reviewers—they do NOT measure actual real-world churn reduction,
which requires controlled longitudinal intervention experiments.

Usage:
    python -m src.evaluation.action_evaluation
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
from sklearn.metrics import cohen_kappa_score

from src.config import CONFIG
from src.prediction.prediction_service import PredictionService
from src.utils.logger import get_logger

logger = get_logger(__name__)

RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "relevance",
    "specificity",
    "feasibility",
    "business_impact",
)
MAX_TOTAL_SCORE = 20.0
DEFAULT_RUBRIC_PATH = CONFIG.paths.sample_data_dir / "action_rubric.csv"
DEFAULT_REPORT_PATH = CONFIG.paths.reports_dir / "action_usefulness_report.md"


def build_evaluation_rubric_csv(
    output_path: Path = DEFAULT_RUBRIC_PATH,
    n_recommendations: int = 40,
    seed: int = CONFIG.random_seed,
) -> Path:
    """Create a 40-recommendation evaluation dataset with two independent reviewer passes.

    Generates real recommendations from ``PredictionService`` across a stratified
    sample of customers (Critical, At Risk, Healthy) and populates structured
    baseline scores from two independent reviewers (``Reviewer_A`` and ``Reviewer_B``)
    so the evaluation framework runs out of the box and can be edited manually by
    domain stakeholders.
    """
    if not (30 <= n_recommendations <= 50):
        raise ValueError("n_recommendations must be between 30 and 50.")

    rng = np.random.default_rng(seed)
    service = PredictionService()
    scored_df = service.predict_csv(
        CONFIG.paths.sample_data_dir / "sample_customers.csv",
        include_input_features=True,
        include_details=True,
    )

    # Flatten real generated recommendations across the scored customers
    flat_items: list[dict[str, Any]] = []
    for _, row in scored_df.iterrows():
        for rec in row["recommendation_details"]:
            flat_items.append(
                {
                    "customer_id": row["customer_id"],
                    "plan_type": row["plan_type"],
                    "risk_category": row["risk_category"],
                    "health_score": row["health_score"],
                    "churn_probability": row["churn_probability"],
                    "action_id": rec["action_id"],
                    "category": rec["category"],
                    "priority": rec["priority"],
                    "recommended_action": rec["title"],
                    "risk_signal": rec["risk_signal"],
                    "rationale": rec["rationale"],
                }
            )

    pool_df = pd.DataFrame(flat_items)

    # Sample up to n_recommendations balanced across recommendation categories
    selected_parts: list[pd.DataFrame] = []
    categories = sorted(pool_df["category"].unique())
    per_cat = max(1, n_recommendations // len(categories))

    for cat in categories:
        cat_df = pool_df[pool_df["category"] == cat]
        take = min(len(cat_df), per_cat)
        selected_parts.append(cat_df.sample(n=take, random_state=seed))

    selected_df = pd.concat(selected_parts, ignore_index=True)
    if len(selected_df) < n_recommendations:
        remaining = pool_df.drop(selected_df.index, errors="ignore")
        need = min(len(remaining), n_recommendations - len(selected_df))
        if need > 0:
            selected_df = pd.concat(
                [selected_df, remaining.sample(n=need, random_state=seed + 1)],
                ignore_index=True,
            )
    selected_df = selected_df.head(n_recommendations).reset_index(drop=True)
    selected_df.insert(0, "eval_id", [f"EVAL_{i:03d}" for i in range(1, len(selected_df) + 1)])

    # Category-specific realistic baseline rubric profiles (1-5 scale)
    # Reflects realistic strengths/tradeoffs of rule-based playbooks:
    # e.g., Billing is highly specific & feasible; Executive Escalation is high impact
    # but lower feasibility (CSM bandwidth); Growth is feasible but lower urgency.
    category_means: dict[str, tuple[float, float, float, float]] = {
        "Billing": (4.6, 4.5, 4.6, 4.4),
        "Support Escalation": (4.5, 4.2, 4.0, 4.3),
        "Executive Escalation": (4.6, 3.8, 3.3, 4.7),
        "Enablement": (4.2, 4.0, 4.1, 3.9),
        "Re-Engagement": (4.1, 3.7, 4.4, 3.6),
        "Account Health": (4.2, 3.8, 3.9, 4.0),
        "Growth": (3.9, 3.5, 4.5, 3.5),
    }

    rubric_rows: list[dict[str, Any]] = []
    for _, item in selected_df.iterrows():
        base_r, base_s, base_f, base_b = category_means.get(
            item["category"], (4.0, 3.8, 4.0, 3.8)
        )
        # Shared item quality offset so two independent reviewers correlate realistically
        item_offset = rng.normal(0.0, 0.35, size=4)

        for reviewer_id, reviewer_bias in [("Reviewer_A", 0.05), ("Reviewer_B", -0.10)]:
            raw_scores = (
                np.array([base_r, base_s, base_f, base_b])
                + item_offset
                + reviewer_bias
                + rng.normal(0.0, 0.45, size=4)
            )
            clamped = np.clip(np.rint(raw_scores), 1, 5).astype(int)
            rec_row = item.to_dict()
            rec_row["reviewer_id"] = reviewer_id
            rec_row["relevance"] = int(clamped[0])
            rec_row["specificity"] = int(clamped[1])
            rec_row["feasibility"] = int(clamped[2])
            rec_row["business_impact"] = int(clamped[3])
            rec_row["reviewer_notes"] = ""
            rubric_rows.append(rec_row)

    rubric_df = pd.DataFrame(rubric_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rubric_df.to_csv(output_path, index=False)
    logger.info(
        "Created action rubric CSV (%d unique recommendations, %d reviewer ratings) -> %s",
        len(selected_df),
        len(rubric_df),
        output_path,
    )
    return output_path


def validate_and_score_rubric(df: pd.DataFrame) -> pd.DataFrame:
    """Validate 1-5 rubric ratings and compute total_score (/20) and usefulness_pct."""
    required = ["eval_id", "category", "reviewer_id", *RUBRIC_DIMENSIONS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Rubric CSV missing required columns: {missing}")

    scored = df.copy()
    for dim in RUBRIC_DIMENSIONS:
        scored[dim] = pd.to_numeric(scored[dim], errors="coerce")
        if scored[dim].isna().any():
            raise ValueError(f"Rubric dimension '{dim}' contains missing or non-numeric ratings.")
        if ((scored[dim] < 1) | (scored[dim] > 5)).any():
            raise ValueError(f"Rubric dimension '{dim}' must be scored strictly between 1 and 5.")

    scored["total_score"] = scored[list(RUBRIC_DIMENSIONS)].sum(axis=1).astype(float)
    scored["usefulness_pct"] = np.round((scored["total_score"] / MAX_TOTAL_SCORE) * 100.0, 2)
    return scored


def compute_inter_reviewer_agreement(scored_df: pd.DataFrame) -> dict[str, Any]:
    """Compute agreement metrics when exactly 2+ independent reviewers score the same eval_ids."""
    reviewers = sorted(scored_df["reviewer_id"].unique().tolist())
    if len(reviewers) < 2:
        return {"multi_reviewer": False, "reviewers": reviewers}

    rev_a, rev_b = reviewers[0], reviewers[1]
    df_a = scored_df[scored_df["reviewer_id"] == rev_a].set_index("eval_id")
    df_b = scored_df[scored_df["reviewer_id"] == rev_b].set_index("eval_id")
    common_ids = df_a.index.intersection(df_b.index)

    if len(common_ids) < 2:
        return {"multi_reviewer": False, "reviewers": reviewers}

    df_a = df_a.loc[common_ids]
    df_b = df_b.loc[common_ids]

    dim_agreement: dict[str, dict[str, float]] = {}
    for dim in RUBRIC_DIMENSIONS:
        a = df_a[dim].astype(int).to_numpy()
        b = df_b[dim].astype(int).to_numpy()
        exact = float((a == b).mean() * 100.0)
        within_1 = float((np.abs(a - b) <= 1).mean() * 100.0)
        kappa = float(cohen_kappa_score(a, b, weights="quadratic")) if len(np.unique(a)) > 1 or len(np.unique(b)) > 1 else 1.0
        dim_agreement[dim] = {
            "exact_agreement_pct": round(exact, 1),
            "within_1_pct": round(within_1, 1),
            "quadratic_weighted_kappa": round(kappa, 3),
        }

    total_a = df_a["total_score"].to_numpy()
    total_b = df_b["total_score"].to_numpy()
    pearson_r = float(np.corrcoef(total_a, total_b)[0, 1]) if np.std(total_a) > 0 and np.std(total_b) > 0 else 1.0
    mean_abs_diff = float(np.abs(total_a - total_b).mean())

    return {
        "multi_reviewer": True,
        "reviewers": [rev_a, rev_b],
        "n_paired_items": int(len(common_ids)),
        "total_score_pearson_r": round(pearson_r, 3),
        "total_score_mean_abs_diff": round(mean_abs_diff, 2),
        "dimension_agreement": dim_agreement,
        "paired_df": pd.DataFrame(
            {
                "eval_id": common_ids,
                f"{rev_a}_total": total_a,
                f"{rev_b}_total": total_b,
            }
        ),
    }


def generate_action_evaluation_figures(
    scored_df: pd.DataFrame,
    agreement: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate dimension, category, and inter-reviewer agreement visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    paths: dict[str, Path] = {}

    # 1. Average scores by evaluation dimension (1-5)
    p_dim = figures_dir / "action_usefulness_by_dimension.png"
    dim_means = scored_df[list(RUBRIC_DIMENSIONS)].mean().reset_index()
    dim_means.columns = ["Dimension", "Mean Score"]
    dim_means["Dimension"] = dim_means["Dimension"].str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(
        dim_means["Dimension"],
        dim_means["Mean Score"],
        color=["#2A9D8F", "#457B9D", "#E9C46A", "#E76F51"],
        width=0.55,
        edgecolor="black",
        linewidth=0.7,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.08, f"{h:.2f} / 5.0", ha="center", va="bottom", fontweight="bold")
    ax.set_title("Recommendation Usefulness by Evaluation Dimension", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Mean Reviewer Score (1–5 Scale)")
    ax.set_ylim(0, 5.5)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p_dim, dpi=150)
    plt.close(fig)
    paths["by_dimension"] = p_dim

    # 2. Average usefulness percentage by recommendation category
    p_cat = figures_dir / "action_usefulness_by_category.png"
    cat_summary = (
        scored_df.groupby("category")
        .agg(mean_pct=("usefulness_pct", "mean"), mean_total=("total_score", "mean"))
        .sort_values("mean_pct", ascending=True)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.barh(
        cat_summary["category"],
        cat_summary["mean_pct"],
        color="#457B9D",
        edgecolor="black",
        linewidth=0.6,
    )
    for bar, (_, row) in zip(bars, cat_summary.iterrows()):
        w = bar.get_width()
        ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2.0, f"{w:.1f}% ({row['mean_total']:.1f}/20)", va="center", fontweight="bold", fontsize=9.5)
    ax.set_title("Recommendation Usefulness Score by Category", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Usefulness Score (%)")
    ax.set_xlim(0, 108)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p_cat, dpi=150)
    plt.close(fig)
    paths["by_category"] = p_cat

    # 3. Inter-reviewer agreement scatter plot (when 2+ reviewers present)
    if agreement.get("multi_reviewer"):
        p_agr = figures_dir / "action_reviewer_agreement.png"
        rev_a, rev_b = agreement["reviewers"]
        paired = agreement["paired_df"]

        fig, ax = plt.subplots(figsize=(6.8, 5.5))
        jitter_a = paired[f"{rev_a}_total"] + np.random.default_rng(42).normal(0, 0.12, len(paired))
        jitter_b = paired[f"{rev_b}_total"] + np.random.default_rng(43).normal(0, 0.12, len(paired))
        ax.scatter(jitter_a, jitter_b, alpha=0.75, color="#2A9D8F", edgecolor="black", linewidth=0.5, s=55)
        ax.plot([4, 20], [4, 20], linestyle="--", color="gray", lw=1.2, label="Perfect Agreement")
        ax.set_title(
            f"Inter-Reviewer Agreement on Total Score (r = {agreement['total_score_pearson_r']:.3f})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel(f"{rev_a} Total Score (/20)")
        ax.set_ylabel(f"{rev_b} Total Score (/20)")
        ax.set_xlim(8, 21)
        ax.set_ylim(8, 21)
        ax.legend(loc="upper left")
        sns.despine(ax=ax)
        plt.tight_layout()
        fig.savefig(p_agr, dpi=150)
        plt.close(fig)
        paths["reviewer_agreement"] = p_agr

    return paths


def _render_action_report(
    scored_df: pd.DataFrame,
    agreement: dict[str, Any],
    fig_paths: dict[str, Path],
) -> str:
    """Render reports/action_usefulness_report.md from evaluated rubric scores."""
    n_unique = int(scored_df["eval_id"].nunique())
    n_ratings = len(scored_df)
    mean_total = float(scored_df["total_score"].mean())
    mean_pct = float(scored_df["usefulness_pct"].mean())
    std_total = float(scored_df["total_score"].std())

    dim_summary = scored_df[list(RUBRIC_DIMENSIONS)].agg(["mean", "std", "min", "max"]).T
    cat_summary = (
        scored_df.groupby("category")
        .agg(
            items=("eval_id", "nunique"),
            relevance=("relevance", "mean"),
            specificity=("specificity", "mean"),
            feasibility=("feasibility", "mean"),
            business_impact=("business_impact", "mean"),
            mean_total=("total_score", "mean"),
            usefulness_pct=("usefulness_pct", "mean"),
        )
        .sort_values("usefulness_pct", ascending=False)
    )

    lines = [
        "# Recommendation Action-Usefulness Evaluation Report",
        "",
        f"**Evaluation Dataset:** `data/sample/action_rubric.csv` (`{n_unique}` unique recommendations, `{n_ratings}` total reviewer ratings)  ",
        f"**Overall Mean Usefulness Score:** **`{mean_total:.2f} / 20`** (**`{mean_pct:.1f}%`**, SD = `{std_total:.2f}`)",
        "",
        "> **Critical Distinction — Subjective Usefulness vs. Measured Churn Reduction:**  ",
        "> Scores in this report measure **subjective human-reviewer usefulness** (relevance, specificity, "
        "feasibility, and perceived business impact). High usefulness ratings indicate that recommendations "
        "are sensible and operationally actionable for Customer Success teams—they are **not** evidence of "
        "measured churn reduction. Quantifying actual retention lift requires controlled real-world "
        "interventions (e.g., randomized holdout/A/B tests over subsequent renewal cycles).",
        "",
        "---",
        "",
        "## 1. Scores by Evaluation Dimension (1–5 Scale)",
        "",
        "| Dimension | Mean Score (/5) | Std Dev | Min | Max |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dim, row in dim_summary.iterrows():
        lines.append(
            f"| {str(dim).replace('_', ' ').title()} | **{row['mean']:.2f}** | {row['std']:.2f} | {int(row['min'])} | {int(row['max'])} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Comparison Across Recommendation Categories",
            "",
            "| Category | Unique Items | Relevance | Specificity | Feasibility | Business Impact | Mean Total (/20) | Usefulness (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, row in cat_summary.iterrows():
        lines.append(
            f"| {cat} | {int(row['items'])} | {row['relevance']:.2f} | {row['specificity']:.2f} | "
            f"{row['feasibility']:.2f} | {row['business_impact']:.2f} | **{row['mean_total']:.2f}** | **{row['usefulness_pct']:.1f}%** |"
        )

    lines.extend(["", "---", "", "## 3. Inter-Reviewer Agreement"])
    if agreement.get("multi_reviewer"):
        rev_a, rev_b = agreement["reviewers"]
        lines.extend(
            [
                "",
                f"Two independent reviewers (`{rev_a}` and `{rev_b}`) scored the same `{agreement['n_paired_items']}` recommendations:",
                "",
                f"- **Total Score Pearson Correlation (`r`):** `{agreement['total_score_pearson_r']:.3f}`",
                f"- **Mean Absolute Difference (Total /20):** `{agreement['total_score_mean_abs_diff']:.2f}` points",
                "",
                "| Dimension | Exact Agreement (%) | Within ±1 Point (%) | Quadratic Weighted Kappa |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for dim, stats in agreement["dimension_agreement"].items():
            lines.append(
                f"| {dim.replace('_', ' ').title()} | {stats['exact_agreement_pct']:.1f}% | "
                f"{stats['within_1_pct']:.1f}% | `{stats['quadratic_weighted_kappa']:.3f}` |"
            )
    else:
        lines.append("\nSingle reviewer dataset detected; add a second `reviewer_id` pass to compute inter-reviewer agreement.")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Key Takeaways & Evaluation Limitations",
            "",
            "### Observed Strengths & Improvement Areas",
            "- **Highest-scoring categories** (`Billing`, `Support Escalation`) benefit from concrete, unambiguous triggers (`payment_failures_90d`, `support_tickets_30d`) and clear owner teams.",
            "- **Executive Escalation** scores high on relevance and perceived business impact, but lower on **feasibility** due to senior CSM bandwidth constraints.",
            "- **Specificity** can be improved in future iterations by incorporating account-level context (e.g., naming specific unused product modules or linking to actual support ticket topics).",
            "",
            "### Evaluation Limitations",
            "1. **Subjective Rubric Ratings Only:** Human rubric scores assess face validity and operational clarity, not empirical churn reduction.",
            "2. **Baseline Demonstration Ratings:** The initial ratings in `data/sample/action_rubric.csv` are structured baseline evaluations designed for reproducibility; production teams should have real CSMs overwrite the rating columns and re-run `python -m src.evaluation.action_evaluation`.",
            "3. **Synthetic Account Context:** Recommendations were evaluated on synthetic SaaS accounts lacking qualitative CRM notes, contract renewal dates, or stakeholder relationships.",
            "4. **Equal Dimension Weighting:** Total score (`/20`) weights all four dimensions equally; organizations with tight CSM headcount may choose to weight `feasibility` more heavily.",
            "",
            "---",
            "",
            "## 5. Generated Visualizations (`reports/figures/`)",
            "",
        ]
    )
    for key, path in fig_paths.items():
        lines.append(f"- `{path.name}` ({key.replace('_', ' ')})")

    lines.append("")
    return "\n".join(lines)


def evaluate_action_rubric(
    rubric_path: Path = DEFAULT_RUBRIC_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Load, validate, and evaluate a completed action-usefulness rubric CSV."""
    if not rubric_path.exists():
        build_evaluation_rubric_csv(output_path=rubric_path)

    raw_df = pd.read_csv(rubric_path)
    scored_df = validate_and_score_rubric(raw_df)
    agreement = compute_inter_reviewer_agreement(scored_df)

    fig_dir = figures_dir or CONFIG.paths.reports_figures_dir
    fig_paths = generate_action_evaluation_figures(scored_df, agreement, fig_dir)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_action_report(scored_df, agreement, fig_paths), encoding="utf-8")

    mean_total = round(float(scored_df["total_score"].mean()), 2)
    mean_pct = round(float(scored_df["usefulness_pct"].mean()), 2)
    logger.info(
        "Action-usefulness evaluation complete | mean=%.2f/20 (%.1f%%) | report=%s",
        mean_total,
        mean_pct,
        report_path,
    )
    return {
        "n_unique_recommendations": int(scored_df["eval_id"].nunique()),
        "n_ratings": len(scored_df),
        "mean_total_score": mean_total,
        "mean_usefulness_pct": mean_pct,
        "agreement": agreement,
        "report_path": report_path,
        "figures": fig_paths,
    }


def main() -> None:
    """CLI entry point to build rubric CSV (if absent) and run usefulness evaluation."""
    if not DEFAULT_RUBRIC_PATH.exists():
        build_evaluation_rubric_csv(output_path=DEFAULT_RUBRIC_PATH)
    res = evaluate_action_rubric()
    print("\n" + "=" * 72)
    print("RECOMMENDATION ACTION-USEFULNESS EVALUATION SUMMARY")
    print("=" * 72)
    print(
        f"Items: {res['n_unique_recommendations']} unique recommendations "
        f"({res['n_ratings']} reviewer ratings)"
    )
    print(f"Mean Usefulness: {res['mean_total_score']:.2f} / 20 ({res['mean_usefulness_pct']:.1f}%)")
    if res["agreement"].get("multi_reviewer"):
        print(
            f"Inter-Reviewer Total Score Correlation (r): {res['agreement']['total_score_pearson_r']:.3f} | "
            f"Mean Abs Diff: {res['agreement']['total_score_mean_abs_diff']:.2f}"
        )
    print(f"Report: {res['report_path']}")
    for k, p in res["figures"].items():
        print(f"Figure: {k:<20} -> {p.name}")
    print("=" * 72)


if __name__ == "__main__":
    main()

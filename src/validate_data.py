"""Data Validation & Exploratory Visualization Script (Phase 1).

Validates the synthetic SaaS customer dataset for:
- Schema conformance (exact required columns, no hidden generation variables)
- Missing values and duplicate records
- Domain bounds and logical consistency between features
- Realistic directional relationships between behavior and churn

Also prints dataset shape, churn distribution, and basic summary statistics,
and generates two visualizations saved under data/figures/:
1. churn_distribution.png
2. feature_adoption_vs_churn.png

Usage:
    python src/validate_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_customers.csv"
FIGURES_DIR = PROJECT_ROOT / "data" / "figures"

EXPECTED_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_logins",
    "active_days",
    "feature_adoption",
    "avg_session_minutes",
    "support_tickets_30d",
    "payment_failures_90d",
    "days_since_last_login",
    "plan_type",
    "monthly_revenue",
    "usage_change_pct",
    "churn",
]

VALID_PLANS = {"Starter", "Pro", "Enterprise"}


def run_validation_checks(df: pd.DataFrame) -> list[str]:
    """Run all schema, integrity, range, and logical consistency checks.

    Returns:
        List of error messages. An empty list means all checks passed.
    """
    errors: list[str] = []

    # 1. Row count & schema check (ensures no missing or hidden columns)
    if len(df) != 5_000:
        errors.append(f"Expected 5,000 rows, found {len(df):,}.")

    if list(df.columns) != EXPECTED_COLUMNS:
        errors.append(
            f"Column mismatch.\n  Expected: {EXPECTED_COLUMNS}\n  Found:    {list(df.columns)}"
        )
        return errors  # Stop further checks if schema is broken

    # 2. Missing values check
    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    if total_missing > 0:
        cols_with_na = missing_counts[missing_counts > 0].to_dict()
        errors.append(f"Found {total_missing} missing values: {cols_with_na}")

    # 3. Duplicate records check (full rows and customer_id uniqueness)
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["customer_id"].duplicated().sum())
    if dup_rows > 0:
        errors.append(f"Found {dup_rows} duplicate rows.")
    if dup_ids > 0:
        errors.append(f"Found {dup_ids} duplicate customer_id values.")

    # 4. Domain / range checks
    range_rules = [
        ("tenure_months", (df["tenure_months"] < 1) | (df["tenure_months"] > 60), "[1, 60]"),
        ("monthly_logins", df["monthly_logins"] < 0, ">= 0"),
        ("active_days", (df["active_days"] < 0) | (df["active_days"] > 30), "[0, 30]"),
        ("feature_adoption", (df["feature_adoption"] < 0.0) | (df["feature_adoption"] > 1.0), "[0.0, 1.0]"),
        ("avg_session_minutes", df["avg_session_minutes"] < 0.0, ">= 0.0"),
        ("support_tickets_30d", df["support_tickets_30d"] < 0, ">= 0"),
        ("payment_failures_90d", df["payment_failures_90d"] < 0, ">= 0"),
        ("days_since_last_login", df["days_since_last_login"] < 0, ">= 0"),
        ("monthly_revenue", df["monthly_revenue"] <= 0.0, "> 0.0"),
        ("usage_change_pct", (df["usage_change_pct"] < -100.0) | (df["usage_change_pct"] > 200.0), "[-100.0, 200.0]"),
    ]
    for col, invalid_mask, expected_range in range_rules:
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            errors.append(f"Column '{col}' has {n_invalid} values outside {expected_range}.")

    invalid_plans = set(df["plan_type"].unique()) - VALID_PLANS
    if invalid_plans:
        errors.append(f"Invalid plan_type values found: {invalid_plans}")

    invalid_churn = set(df["churn"].unique()) - {0, 1}
    if invalid_churn:
        errors.append(f"Invalid churn values found (must be 0 or 1): {invalid_churn}")

    # 5. Cross-feature logical consistency checks
    # Logins must be >= active days
    inconsistent_logins = int((df["monthly_logins"] < df["active_days"]).sum())
    if inconsistent_logins > 0:
        errors.append(f"{inconsistent_logins} rows have monthly_logins < active_days.")

    # Zero active days must correspond to zero monthly logins
    zero_days_nonzero_logins = int(
        ((df["active_days"] == 0) & (df["monthly_logins"] > 0)).sum()
    )
    if zero_days_nonzero_logins > 0:
        errors.append(
            f"{zero_days_nonzero_logins} rows have active_days == 0 but monthly_logins > 0."
        )

    # Zero logins must have avg_session_minutes == 0, positive logins must have > 0
    bad_zero_session = int(
        ((df["monthly_logins"] == 0) & (df["avg_session_minutes"] != 0.0)).sum()
    )
    bad_pos_session = int(
        ((df["monthly_logins"] > 0) & (df["avg_session_minutes"] <= 0.0)).sum()
    )
    if bad_zero_session > 0:
        errors.append(f"{bad_zero_session} rows have monthly_logins == 0 but avg_session_minutes != 0.")
    if bad_pos_session > 0:
        errors.append(f"{bad_pos_session} rows have monthly_logins > 0 but avg_session_minutes <= 0.")

    # Active customers must have days_since_last_login <= 30 - active_days
    active_recency_violation = int(
        ((df["active_days"] > 0) & (df["days_since_last_login"] > (30 - df["active_days"]))).sum()
    )
    if active_recency_violation > 0:
        errors.append(
            f"{active_recency_violation} active rows violate days_since_last_login <= 30 - active_days."
        )

    # Dormant customers (active_days == 0) must have days_since_last_login >= 30
    dormant_recency_violation = int(
        ((df["active_days"] == 0) & (df["days_since_last_login"] < 30)).sum()
    )
    if dormant_recency_violation > 0:
        errors.append(
            f"{dormant_recency_violation} dormant rows have active_days == 0 but days_since_last_login < 30."
        )

    # 6. Behavioral relationship sanity checks (group means by churn)
    retained = df[df["churn"] == 0]
    churned = df[df["churn"] == 1]

    if len(churned) == 0 or len(retained) == 0:
        errors.append("Dataset does not contain both churned and retained customers.")
    else:
        if churned["feature_adoption"].mean() >= retained["feature_adoption"].mean():
            errors.append("Expected lower mean feature_adoption for churned customers.")
        if churned["monthly_logins"].mean() >= retained["monthly_logins"].mean():
            errors.append("Expected lower mean monthly_logins for churned customers.")
        if churned["support_tickets_30d"].mean() <= retained["support_tickets_30d"].mean():
            errors.append("Expected higher mean support_tickets_30d for churned customers.")
        if churned["payment_failures_90d"].mean() <= retained["payment_failures_90d"].mean():
            errors.append("Expected higher mean payment_failures_90d for churned customers.")
        if churned["usage_change_pct"].mean() >= retained["usage_change_pct"].mean():
            errors.append("Expected lower mean usage_change_pct for churned customers.")

    return errors


def print_summary(df: pd.DataFrame) -> None:
    """Display dataset shape, churn distribution, and descriptive statistics."""
    print("=" * 72)
    print("DATASET SUMMARY")
    print("=" * 72)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print(f"Unique customer IDs: {df['customer_id'].nunique():,}")

    print("\nChurn Distribution:")
    churn_counts = df["churn"].value_counts().sort_index()
    churn_pcts = df["churn"].value_counts(normalize=True).sort_index() * 100.0
    for label, count in churn_counts.items():
        name = "Retained (0)" if label == 0 else "Churned  (1)"
        print(f"  {name}: {count:5,d} ({churn_pcts[label]:5.2f}%)")

    print("\nPlan Type Distribution & Churn Rate:")
    plan_summary = (
        df.groupby("plan_type")
        .agg(
            customers=("customer_id", "count"),
            avg_mrr=("monthly_revenue", "mean"),
            churn_rate_pct=("churn", lambda s: s.mean() * 100.0),
        )
        .reindex(["Starter", "Pro", "Enterprise"])
    )
    print(plan_summary.round(2).to_string())

    print("\nBasic Numeric Statistics:")
    numeric_cols = df.select_dtypes(include="number").columns
    print(df[numeric_cols].describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())

    print("\nMean Feature Comparison (Retained vs. Churned):")
    compare_cols = [
        "tenure_months",
        "monthly_logins",
        "active_days",
        "feature_adoption",
        "avg_session_minutes",
        "support_tickets_30d",
        "payment_failures_90d",
        "days_since_last_login",
        "monthly_revenue",
        "usage_change_pct",
    ]
    comparison = df.groupby("churn")[compare_cols].mean().T
    comparison.columns = ["Retained (0)", "Churned (1)"]
    print(comparison.round(3).to_string())
    print("=" * 72)


def generate_visualizations(df: pd.DataFrame) -> tuple[Path, Path]:
    """Create and save the two required Phase 1 visualizations."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # -------------------------------------------------------------------------
    # Visualization 1: Churn Distribution
    # -------------------------------------------------------------------------
    fig1_path = FIGURES_DIR / "churn_distribution.png"
    churn_counts = df["churn"].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    counts = [int(churn_counts.get(0, 0)), int(churn_counts.get(1, 0))]
    total = len(df)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2A9D8F", "#E76F51"]
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.7)

    for bar, count in zip(bars, counts):
        pct = (count / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.015,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title("SaaS Customer Churn Distribution (n = 5,000)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Customers", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Visualization 2: Feature Adoption vs. Churn
    # -------------------------------------------------------------------------
    fig2_path = FIGURES_DIR / "feature_adoption_vs_churn.png"
    plot_df = df[["feature_adoption", "churn"]].copy()
    plot_df["Churn Status"] = plot_df["churn"].map({0: "Retained (0)", 1: "Churned (1)"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: Boxplot comparing feature adoption distributions
    sns.boxplot(
        data=plot_df,
        x="Churn Status",
        y="feature_adoption",
        hue="Churn Status",
        palette={"Retained (0)": "#2A9D8F", "Churned (1)": "#E76F51"},
        legend=False,
        width=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Feature Adoption Distribution by Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Feature Adoption Score (0.0 – 1.0)", fontsize=11)
    axes[0].set_ylim(-0.02, 1.05)

    # Right panel: Churn rate across feature adoption buckets
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bin_labels = ["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
    plot_df["adoption_bin"] = pd.cut(
        plot_df["feature_adoption"],
        bins=bins,
        labels=bin_labels,
        include_lowest=True,
    )
    bin_rates = (
        plot_df.groupby("adoption_bin", observed=False)["churn"].mean().mul(100.0).reset_index()
    )
    sns.barplot(
        data=bin_rates,
        x="adoption_bin",
        y="churn",
        color="#457B9D",
        edgecolor="black",
        linewidth=0.6,
        ax=axes[1],
    )
    for idx, row in bin_rates.iterrows():
        axes[1].text(
            idx,
            row["churn"] + 1.2,
            f"{row['churn']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[1].set_title("Churn Rate by Feature Adoption Bucket", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Feature Adoption Range", fontsize=11)
    axes[1].set_ylabel("Churn Rate (%)", fontsize=11)
    axes[1].set_ylim(0, min(100.0, bin_rates["churn"].max() * 1.22 + 5.0))

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Feature Adoption vs. Customer Churn", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return fig1_path, fig2_path


def main() -> None:
    """Load dataset, run validation checks, print summary, and save plots."""
    if not DATA_PATH.exists():
        print(f"ERROR: Dataset not found at {DATA_PATH}", file=sys.stderr)
        print("Run 'python src/generate_data.py' first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    errors = run_validation_checks(df)

    print_summary(df)

    if errors:
        print("\nVALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print("\nVALIDATION PASSED: All schema, range, duplicate, missing-value, and consistency checks succeeded.")

    fig1_path, fig2_path = generate_visualizations(df)
    print("\nGenerated Visualizations:")
    print(f"  1. {fig1_path}")
    print(f"  2. {fig2_path}")


if __name__ == "__main__":
    main()

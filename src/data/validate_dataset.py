"""Synthetic SaaS Dataset Validation & Visualization Script (TASK 02).

Validates data/raw/synthetic_customers.csv for:
- Exact row count (5,000) and column count (13) with no hidden variables
- Missing values and duplicate customer records
- Valid column data types (string, integer, float)
- Valid value ranges and categorical labels
- Churn distribution (both retained and churned present)
- Logical consistency between activity fields

Generates two visualizations in reports/figures/:
- churn_distribution.png
- feature_adoption_vs_churn.png

Usage:
    python -m src.data.validate_dataset
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CONFIG
from src.data.generate_dataset import NUM_CUSTOMERS, OUTPUT_COLUMNS
from src.utils.logger import get_logger

logger = get_logger(__name__)

VALID_PLANS = {"Starter", "Pro", "Enterprise"}

INTEGER_COLUMNS = [
    "tenure_months",
    "monthly_logins",
    "active_days",
    "support_tickets_30d",
    "payment_failures_90d",
    "days_since_last_login",
    "churn",
]

FLOAT_COLUMNS = [
    "feature_adoption",
    "avg_session_minutes",
    "monthly_revenue",
    "usage_change_pct",
]

STRING_COLUMNS = [
    "customer_id",
    "plan_type",
]


def validate_dataset(df: pd.DataFrame, expected_rows: int = NUM_CUSTOMERS) -> list[str]:
    """Run all schema, dtype, missingness, duplicate, range, and logic checks.

    Returns:
        List of validation error strings. Empty list indicates all checks passed.
    """
    errors: list[str] = []

    # 1. Row count & column count / schema check
    if len(df) != expected_rows:
        errors.append(f"Expected {expected_rows:,} rows, found {len(df):,}.")

    if list(df.columns) != OUTPUT_COLUMNS:
        errors.append(
            f"Column mismatch.\n  Expected ({len(OUTPUT_COLUMNS)}): {OUTPUT_COLUMNS}\n"
            f"  Found    ({len(df.columns)}): {list(df.columns)}"
        )
        return errors

    # 2. Missing values
    missing_counts = df.isna().sum()
    if int(missing_counts.sum()) > 0:
        errors.append(f"Missing values detected: {missing_counts[missing_counts > 0].to_dict()}")

    # 3. Duplicate records & duplicate customer_id
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["customer_id"].duplicated().sum())
    if dup_rows > 0:
        errors.append(f"Found {dup_rows} duplicate rows.")
    if dup_ids > 0:
        errors.append(f"Found {dup_ids} duplicate customer_id values.")

    # 4. Data types check
    for col in INTEGER_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[col]):
            errors.append(f"Column '{col}' expected integer dtype, got {df[col].dtype}.")
    for col in FLOAT_COLUMNS:
        if not pd.api.types.is_float_dtype(df[col]):
            errors.append(f"Column '{col}' expected float dtype, got {df[col].dtype}.")
    for col in STRING_COLUMNS:
        if not (pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col])):
            errors.append(f"Column '{col}' expected string dtype, got {df[col].dtype}.")

    # 5. Valid ranges & categorical domains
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
    for col, invalid_mask, bounds in range_rules:
        n_bad = int(invalid_mask.sum())
        if n_bad > 0:
            errors.append(f"Column '{col}' has {n_bad} values outside {bounds}.")

    invalid_plans = set(df["plan_type"].unique()) - VALID_PLANS
    if invalid_plans:
        errors.append(f"Unexpected plan_type values: {invalid_plans}")

    invalid_churn = set(df["churn"].unique()) - {0, 1}
    if invalid_churn:
        errors.append(f"Unexpected churn values (must be 0 or 1): {invalid_churn}")

    # 6. Logical consistency between activity fields
    if int((df["monthly_logins"] < df["active_days"]).sum()) > 0:
        errors.append("Logical error: monthly_logins < active_days detected.")

    if int(((df["active_days"] == 0) & (df["monthly_logins"] > 0)).sum()) > 0:
        errors.append("Logical error: active_days == 0 with monthly_logins > 0 detected.")

    if int(((df["monthly_logins"] == 0) & (df["avg_session_minutes"] != 0.0)).sum()) > 0:
        errors.append("Logical error: monthly_logins == 0 with avg_session_minutes != 0.0.")

    if int(((df["monthly_logins"] > 0) & (df["avg_session_minutes"] <= 0.0)).sum()) > 0:
        errors.append("Logical error: monthly_logins > 0 with avg_session_minutes <= 0.0.")

    if int(((df["active_days"] > 0) & (df["days_since_last_login"] > (30 - df["active_days"]))).sum()) > 0:
        errors.append("Logical error: active accounts exceed max possible days_since_last_login (30 - active_days).")

    if int(((df["active_days"] == 0) & (df["days_since_last_login"] < 30)).sum()) > 0:
        errors.append("Logical error: dormant accounts (active_days == 0) have days_since_last_login < 30.")

    # 7. Churn distribution & directional relationship sanity checks
    retained = df[df["churn"] == 0]
    churned = df[df["churn"] == 1]
    if len(retained) == 0 or len(churned) == 0:
        errors.append("Churn distribution must include both retained (0) and churned (1) customers.")
    else:
        if churned["feature_adoption"].mean() >= retained["feature_adoption"].mean():
            errors.append("Expected lower mean feature_adoption among churned customers.")
        if churned["monthly_logins"].mean() >= retained["monthly_logins"].mean():
            errors.append("Expected lower mean monthly_logins among churned customers.")
        if churned["support_tickets_30d"].mean() <= retained["support_tickets_30d"].mean():
            errors.append("Expected higher mean support_tickets_30d among churned customers.")
        if churned["payment_failures_90d"].mean() <= retained["payment_failures_90d"].mean():
            errors.append("Expected higher mean payment_failures_90d among churned customers.")
        if churned["usage_change_pct"].mean() >= retained["usage_change_pct"].mean():
            errors.append("Expected lower mean usage_change_pct among churned customers.")

    return errors


def print_dataset_report(df: pd.DataFrame) -> None:
    """Print dataset shape, dtypes, churn distribution, and descriptive stats."""
    print("=" * 72)
    print("SYNTHETIC SAAS DATASET VALIDATION REPORT")
    print("=" * 72)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print(f"Unique customers: {df['customer_id'].nunique():,}")

    print("\nColumn Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"  {col:<24} {dtype}")

    print("\nChurn Distribution:")
    counts = df["churn"].value_counts().sort_index()
    pcts = df["churn"].value_counts(normalize=True).sort_index() * 100.0
    for label, count in counts.items():
        name = "Retained (0)" if label == 0 else "Churned  (1)"
        print(f"  {name}: {count:5,d} ({pcts[label]:5.2f}%)")

    print("\nPlan Type Breakdown:")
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

    print("\nNumeric Summary Statistics:")
    numeric_cols = df.select_dtypes(include="number").columns
    print(df[numeric_cols].describe().T[["mean", "std", "min", "50%", "max"]].round(2).to_string())

    print("\nFeature Means by Churn Status:")
    compare_cols = [c for c in numeric_cols if c != "churn"]
    comparison = df.groupby("churn")[compare_cols].mean().T
    comparison.columns = ["Retained (0)", "Churned (1)"]
    print(comparison.round(3).to_string())
    print("=" * 72)


def generate_validation_plots(
    df: pd.DataFrame,
    figures_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate and save churn distribution and feature adoption vs churn plots."""
    out_dir = figures_dir or CONFIG.paths.reports_figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Churn distribution
    churn_plot_path = out_dir / "churn_distribution.png"
    churn_counts = df["churn"].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    counts = [int(churn_counts.get(0, 0)), int(churn_counts.get(1, 0))]
    total = len(df)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts, color=["#2A9D8F", "#E76F51"], width=0.55, edgecolor="black", linewidth=0.7)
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
    ax.set_title(f"SaaS Customer Churn Distribution (n = {total:,})", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Customers", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(churn_plot_path, dpi=150)
    plt.close(fig)

    # 2. Feature adoption vs churn
    adoption_plot_path = out_dir / "feature_adoption_vs_churn.png"
    plot_df = df[["feature_adoption", "churn"]].copy()
    plot_df["Churn Status"] = plot_df["churn"].map({0: "Retained (0)", 1: "Churned (1)"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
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

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bin_labels = ["0.0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
    plot_df["adoption_bin"] = pd.cut(
        plot_df["feature_adoption"],
        bins=bins,
        labels=bin_labels,
        include_lowest=True,
    )
    bin_rates = plot_df.groupby("adoption_bin", observed=False)["churn"].mean().mul(100.0).reset_index()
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
    fig.savefig(adoption_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return churn_plot_path, adoption_plot_path


def main() -> None:
    """CLI entry point to validate data/raw/synthetic_customers.csv and generate plots."""
    data_path = CONFIG.paths.synthetic_dataset_file
    if not data_path.exists():
        logger.error("Dataset not found at %s. Run 'python -m src.data.generate_dataset' first.", data_path)
        sys.exit(1)

    df = pd.read_csv(data_path)
    errors = validate_dataset(df)
    print_dataset_report(df)

    if errors:
        logger.error("Validation failed with %d error(s):", len(errors))
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    logger.info("VALIDATION PASSED: All dataset checks succeeded.")
    churn_fig, adoption_fig = generate_validation_plots(df)
    logger.info("Saved visualizations: %s and %s", churn_fig, adoption_fig)


if __name__ == "__main__":
    main()

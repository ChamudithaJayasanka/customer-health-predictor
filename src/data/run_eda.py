"""Reproducible Exploratory Data Analysis (EDA) Script (TASK 03).

Loads data/raw/synthetic_customers.csv, computes descriptive statistics,
outlier diagnostics (IQR method), correlation analysis, plan-level and
engagement-tier breakdowns, and generates all 9 required visualizations in
reports/figures/.

Usage:
    python -m src.data.run_eda
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CONFIG
from src.data.loader import load_customer_csv
from src.utils.logger import get_logger

logger = get_logger(__name__)

NUMERIC_FEATURES = list(CONFIG.schema.numeric_features)
PLAN_ORDER = ["Starter", "Pro", "Enterprise"]
CHURN_PALETTE = {"Retained (0)": "#2A9D8F", "Churned (1)": "#E76F51"}


def compute_iqr_outliers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Summarize IQR-based outlier counts and bounds for numeric features."""
    rows = []
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_low = int((df[col] < lower).sum())
        n_high = int((df[col] > upper).sum())
        total_out = n_low + n_high
        rows.append(
            {
                "feature": col,
                "q1": round(float(q1), 2),
                "median": round(float(df[col].median()), 2),
                "q3": round(float(q3), 2),
                "iqr": round(float(iqr), 2),
                "lower_fence": round(float(lower), 2),
                "upper_fence": round(float(upper), 2),
                "outliers_low": n_low,
                "outliers_high": n_high,
                "outliers_total": total_out,
                "outlier_pct": round(total_out / len(df) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def generate_eda_figures(df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate all 9 required EDA visualizations and save them as PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    plot_df = df.copy()
    plot_df["churn_label"] = plot_df["churn"].map({0: "Retained (0)", 1: "Churned (1)"})
    saved: list[Path] = []

    # ------------------------------------------------------------------
    # 1. Churn distribution
    # ------------------------------------------------------------------
    p1 = figures_dir / "churn_distribution.png"
    counts = df["churn"].value_counts().sort_index()
    total = len(df)
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        ["Retained (0)", "Churned (1)"],
        [int(counts.get(0, 0)), int(counts.get(1, 0))],
        color=["#2A9D8F", "#E76F51"],
        width=0.55,
        edgecolor="black",
        linewidth=0.7,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + total * 0.015,
            f"{int(h):,}\n({h / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title(f"Customer Churn Distribution (n = {total:,})", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, max(counts) * 1.18)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # 2. Feature adoption distribution
    # ------------------------------------------------------------------
    p2 = figures_dir / "feature_adoption_distribution.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        data=plot_df,
        x="feature_adoption",
        hue="churn_label",
        palette=CHURN_PALETTE,
        bins=25,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("Feature Adoption Distribution by Churn Status", fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature Adoption Score (0.0 – 1.0)")
    ax.set_ylabel("Density")
    ax.legend(title="Customer Status", labels=["Churned (1)", "Retained (0)"])
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # 3. Monthly login distribution
    # ------------------------------------------------------------------
    p3 = figures_dir / "monthly_logins_distribution.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        data=plot_df,
        x="monthly_logins",
        hue="churn_label",
        palette=CHURN_PALETTE,
        bins=30,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("Monthly Logins Distribution by Churn Status", fontsize=13, fontweight="bold")
    ax.set_xlabel("Monthly Logins (Last 30 Days)")
    ax.set_ylabel("Density")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # 4. Active days versus churn
    # ------------------------------------------------------------------
    p4 = figures_dir / "active_days_vs_churn.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(
        data=plot_df,
        x="churn_label",
        y="active_days",
        hue="churn_label",
        palette=CHURN_PALETTE,
        legend=False,
        width=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Active Days Distribution by Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Active Days (Last 30 Days)")

    plot_df["active_days_bin"] = pd.cut(
        plot_df["active_days"],
        bins=[-1, 0, 5, 10, 15, 20, 30],
        labels=["0", "1–5", "6–10", "11–15", "16–20", "21–30"],
    )
    ad_rates = plot_df.groupby("active_days_bin", observed=False)["churn"].mean().mul(100.0).reset_index()
    sns.barplot(data=ad_rates, x="active_days_bin", y="churn", color="#457B9D", edgecolor="black", linewidth=0.6, ax=axes[1])
    for i, row in ad_rates.iterrows():
        axes[1].text(i, row["churn"] + 1.5, f"{row['churn']:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_title("Observed Churn Rate by Active Days Bucket", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Active Days (Last 30 Days)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, min(105.0, ad_rates["churn"].max() * 1.2 + 5.0))
    for ax in axes:
        sns.despine(ax=ax)
    fig.suptitle("Active Days vs. Customer Churn", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # 5. Support tickets versus churn
    # ------------------------------------------------------------------
    p5 = figures_dir / "support_tickets_vs_churn.png"
    plot_df["ticket_bucket"] = pd.cut(
        plot_df["support_tickets_30d"],
        bins=[-1, 0, 1, 2, 3, 5, 100],
        labels=["0", "1", "2", "3", "4–5", "6+"],
    )
    tk_rates = plot_df.groupby("ticket_bucket", observed=False)["churn"].mean().mul(100.0).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(
        data=plot_df,
        x="churn_label",
        y="support_tickets_30d",
        hue="churn_label",
        palette=CHURN_PALETTE,
        legend=False,
        width=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Support Tickets (30d) by Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Support Tickets (Last 30 Days)")

    sns.barplot(data=tk_rates, x="ticket_bucket", y="churn", color="#E76F51", edgecolor="black", linewidth=0.6, ax=axes[1])
    for i, row in tk_rates.iterrows():
        axes[1].text(i, row["churn"] + 1.5, f"{row['churn']:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_title("Observed Churn Rate by Support Ticket Volume", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Support Tickets (Last 30 Days)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, min(105.0, tk_rates["churn"].max() * 1.2 + 5.0))
    for ax in axes:
        sns.despine(ax=ax)
    fig.suptitle("Support Tickets (30d) vs. Customer Churn", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # ------------------------------------------------------------------
    # 6. Payment failures versus churn
    # ------------------------------------------------------------------
    p6 = figures_dir / "payment_failures_vs_churn.png"
    plot_df["pf_bucket"] = plot_df["payment_failures_90d"].apply(lambda x: "3+" if x >= 3 else str(int(x)))
    pf_order = ["0", "1", "2", "3+"]
    pf_summary = (
        plot_df.groupby("pf_bucket")
        .agg(customers=("churn", "count"), churn_rate=("churn", lambda s: s.mean() * 100.0))
        .reindex(pf_order)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = sns.barplot(data=pf_summary, x="pf_bucket", y="churn_rate", color="#F4A261", edgecolor="black", linewidth=0.7, ax=ax)
    for i, row in pf_summary.iterrows():
        ax.text(
            i,
            row["churn_rate"] + 1.5,
            f"{row['churn_rate']:.1f}%\n(n={int(row['customers']):,})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Observed Churn Rate by Payment Failures (Last 90 Days)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Payment Failures in Last 90 Days")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, min(105.0, pf_summary["churn_rate"].max() * 1.25 + 6.0))
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # ------------------------------------------------------------------
    # 7. Plan type versus churn
    # ------------------------------------------------------------------
    p7 = figures_dir / "plan_type_vs_churn.png"
    plan_summary = (
        df.groupby("plan_type")
        .agg(customers=("churn", "count"), churn_rate=("churn", lambda s: s.mean() * 100.0))
        .reindex(PLAN_ORDER)
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.countplot(
        data=plot_df,
        x="plan_type",
        hue="churn_label",
        order=PLAN_ORDER,
        palette=CHURN_PALETTE,
        edgecolor="black",
        linewidth=0.6,
        ax=axes[0],
    )
    axes[0].set_title("Customer Counts by Plan Type & Churn", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Plan Type")
    axes[0].set_ylabel("Number of Customers")
    axes[0].legend(title="Status")

    sns.barplot(
        data=plan_summary,
        x="plan_type",
        y="churn_rate",
        hue="plan_type",
        palette=["#E76F51", "#457B9D", "#2A9D8F"],
        legend=False,
        edgecolor="black",
        linewidth=0.6,
        ax=axes[1],
    )
    for i, row in plan_summary.iterrows():
        axes[1].text(i, row["churn_rate"] + 0.8, f"{row['churn_rate']:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    axes[1].set_title("Observed Churn Rate by Subscription Plan", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Plan Type")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, plan_summary["churn_rate"].max() * 1.25 + 3.0)
    for ax in axes:
        sns.despine(ax=ax)
    fig.suptitle("Subscription Plan Type vs. Customer Churn", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(p7, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7)

    # ------------------------------------------------------------------
    # 8. Correlation heatmap
    # ------------------------------------------------------------------
    p8 = figures_dir / "correlation_heatmap.png"
    corr_cols = NUMERIC_FEATURES + ["churn"]
    corr = df[corr_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix (Numeric Features & Churn)", fontsize=13, fontweight="bold", pad=14)
    plt.xticks(rotation=40, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(p8, dpi=150)
    plt.close(fig)
    saved.append(p8)

    # ------------------------------------------------------------------
    # 9. Numerical feature boxplots
    # ------------------------------------------------------------------
    p9 = figures_dir / "numerical_feature_boxplots.png"
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    for ax, col in zip(axes.flat, NUMERIC_FEATURES):
        sns.boxplot(
            data=plot_df,
            x="churn_label",
            y=col,
            hue="churn_label",
            palette=CHURN_PALETTE,
            legend=False,
            width=0.55,
            fliersize=2.5,
            ax=ax,
        )
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=8.5)
        sns.despine(ax=ax)

    fig.suptitle("Numerical Feature Boxplots by Churn Status", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(p9, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p9)

    return saved


def run_eda() -> dict:
    """Execute full EDA, print findings, and generate all figures."""
    df = load_customer_csv(CONFIG.paths.synthetic_dataset_file, require_target=True)

    # 1. Overview
    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())

    # 2. Outliers (IQR)
    outliers_df = compute_iqr_outliers(df, NUMERIC_FEATURES)

    # 3. Correlations with churn
    corr_with_churn = (
        df[NUMERIC_FEATURES + ["churn"]]
        .corr(method="pearson")["churn"]
        .drop("churn")
        .sort_values()
    )

    # 4. Plan breakdown
    plan_stats = (
        df.groupby("plan_type")
        .agg(
            customers=("customer_id", "count"),
            share_pct=("customer_id", lambda s: len(s) / len(df) * 100.0),
            churn_rate_pct=("churn", lambda s: s.mean() * 100.0),
            avg_mrr=("monthly_revenue", "mean"),
            avg_tenure=("tenure_months", "mean"),
            avg_logins=("monthly_logins", "mean"),
            avg_adoption=("feature_adoption", "mean"),
            avg_tickets=("support_tickets_30d", "mean"),
        )
        .reindex(PLAN_ORDER)
    )

    # 5. Engagement segmentation (quartiles of active_days / logins)
    df_eng = df.copy()
    df_eng["engagement_segment"] = pd.cut(
        df_eng["active_days"],
        bins=[-1, 5, 14, 22, 30],
        labels=["Dormant / Very Low (0–5d)", "Low–Moderate (6–14d)", "Engaged (15–22d)", "Power Users (23–30d)"],
    )
    engagement_stats = df_eng.groupby("engagement_segment", observed=False).agg(
        customers=("customer_id", "count"),
        churn_rate_pct=("churn", lambda s: s.mean() * 100.0),
        avg_adoption=("feature_adoption", "mean"),
        avg_usage_change=("usage_change_pct", "mean"),
        avg_mrr=("monthly_revenue", "mean"),
    )

    # 6. Support tickets & payment failures breakdown
    pf_stats = (
        df.assign(pf_bucket=df["payment_failures_90d"].apply(lambda x: "3+" if x >= 3 else str(int(x))))
        .groupby("pf_bucket")
        .agg(customers=("churn", "count"), churn_rate_pct=("churn", lambda s: s.mean() * 100.0))
        .reindex(["0", "1", "2", "3+"])
    )
    tk_stats = (
        df.assign(
            tk_bucket=pd.cut(
                df["support_tickets_30d"],
                bins=[-1, 0, 1, 2, 3, 5, 100],
                labels=["0", "1", "2", "3", "4–5", "6+"],
            )
        )
        .groupby("tk_bucket", observed=False)
        .agg(customers=("churn", "count"), churn_rate_pct=("churn", lambda s: s.mean() * 100.0))
    )

    # 7. Generate figures
    saved_figures = generate_eda_figures(df, CONFIG.paths.reports_figures_dir)

    print("=" * 72)
    print("EDA SUMMARY OUTPUT")
    print("=" * 72)
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]} | Missing: {missing_total} | Duplicates: {dup_total}")
    print(f"Dormant accounts (active_days == 0): {int((df['active_days'] == 0).sum())} ({(df['active_days'] == 0).mean()*100:.2f}%)")
    print(f"Churn rate among dormant accounts: {df.loc[df['active_days'] == 0, 'churn'].mean()*100:.2f}%")

    print("\nIQR Outlier Diagnostics:")
    print(outliers_df[["feature", "median", "iqr", "upper_fence", "outliers_total", "outlier_pct"]].to_string(index=False))

    print("\nPearson Correlations with Churn:")
    print(corr_with_churn.round(3).to_string())

    print("\nPlan Type Comparison:")
    print(plan_stats.round(2).to_string())

    print("\nEngagement Segment Comparison:")
    print(engagement_stats.round(2).to_string())

    print("\nPayment Failures (90d) vs Churn:")
    print(pf_stats.round(2).to_string())

    print("\nSupport Tickets (30d) vs Churn:")
    print(tk_stats.round(2).to_string())

    print("\nGenerated Figures:")
    for path in saved_figures:
        print(f"  - {path.name}")
    print("=" * 72)

    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing": missing_total,
        "duplicates": dup_total,
        "figures": [str(p) for p in saved_figures],
    }


def main() -> None:
    """CLI entry point for reproducible EDA."""
    run_eda()


if __name__ == "__main__":
    main()

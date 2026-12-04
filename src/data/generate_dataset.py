"""Synthetic SaaS Customer Dataset Generator (TASK 02).

Generates 5,000 realistic, logically consistent synthetic SaaS customer records
with probabilistic churn labels and saves the output to:
    data/raw/synthetic_customers.csv

Usage:
    python -m src.data.generate_dataset
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CONFIG
from src.utils.logger import get_logger

logger = get_logger(__name__)

NUM_CUSTOMERS = 5_000

# Exact output schema (no internal/hidden generation variables are persisted)
OUTPUT_COLUMNS = [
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_synthetic_dataset(
    n_customers: int = NUM_CUSTOMERS,
    seed: int = CONFIG.random_seed,
) -> pd.DataFrame:
    """Generate a synthetic SaaS customer dataset with probabilistic churn.

    Args:
        n_customers: Number of synthetic customer records to generate.
        seed: Fixed random seed for reproducibility.

    Returns:
        DataFrame with observable SaaS customer features and binary churn label.
    """
    rng = np.random.default_rng(seed)

    # 1. Customer identifiers (non-predictive; never referenced in churn model)
    customer_id = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]

    # 2. Subscription plan tier and monthly recurring revenue (MRR)
    plan_types = np.array(["Starter", "Pro", "Enterprise"])
    plan_probs = np.array([0.45, 0.38, 0.17])
    plan_type = rng.choice(plan_types, size=n_customers, p=plan_probs)

    is_starter = plan_type == "Starter"
    is_pro = plan_type == "Pro"
    is_enterprise = plan_type == "Enterprise"

    monthly_revenue = np.empty(n_customers, dtype=float)
    monthly_revenue[is_starter] = rng.choice(
        [29.0, 49.0, 79.0, 99.0],
        size=is_starter.sum(),
        p=[0.30, 0.40, 0.20, 0.10],
    ) + rng.normal(0.0, 3.0, size=is_starter.sum())
    monthly_revenue[is_pro] = rng.normal(249.0, 65.0, size=is_pro.sum())
    monthly_revenue[is_enterprise] = rng.lognormal(
        mean=np.log(1400.0), sigma=0.35, size=is_enterprise.sum()
    )

    monthly_revenue[is_starter] = np.clip(monthly_revenue[is_starter], 19.0, 120.0)
    monthly_revenue[is_pro] = np.clip(monthly_revenue[is_pro], 129.0, 550.0)
    monthly_revenue[is_enterprise] = np.clip(
        monthly_revenue[is_enterprise], 650.0, 5000.0
    )
    monthly_revenue = np.round(monthly_revenue, 2)

    # 3. Account tenure in months [1, 60]
    tenure_raw = np.empty(n_customers, dtype=float)
    tenure_raw[is_starter] = rng.gamma(shape=1.6, scale=7.5, size=is_starter.sum())
    tenure_raw[is_pro] = rng.gamma(shape=2.1, scale=9.5, size=is_pro.sum())
    tenure_raw[is_enterprise] = rng.gamma(
        shape=2.8, scale=10.5, size=is_enterprise.sum()
    )
    tenure_months = np.clip(np.rint(tenure_raw), 1, 60).astype(int)

    # 4. Internal engagement propensity (used only to induce realistic feature
    #    correlations; intentionally omitted from the final dataset)
    plan_engagement_boost = np.where(
        is_enterprise, 0.12, np.where(is_pro, 0.05, -0.04)
    )
    tenure_boost = 0.08 * np.log1p(tenure_months) / np.log1p(60)
    engagement_propensity = np.clip(
        rng.beta(a=2.3, b=2.0, size=n_customers)
        + plan_engagement_boost
        + tenure_boost
        + rng.normal(0.0, 0.07, size=n_customers),
        0.02,
        0.98,
    )

    # 5. Activity & engagement features with strict logical consistency
    # Active days in the last 30 days: integer in [0, 30]
    active_days = rng.binomial(
        n=30, p=np.clip(engagement_propensity * 0.88, 0.01, 0.96)
    )
    dormant_mask = (engagement_propensity < 0.25) & (rng.random(n_customers) < 0.35)
    active_days = np.where(dormant_mask, 0, active_days).astype(int)

    # Monthly logins >= active_days (and exactly 0 when active_days == 0)
    extra_logins_rate = 0.35 + 1.6 * engagement_propensity
    extra_logins = rng.poisson(lam=np.maximum(active_days * extra_logins_rate, 0.0))
    monthly_logins = np.where(active_days == 0, 0, active_days + extra_logins).astype(int)

    # Average session duration (minutes): 0.0 iff monthly_logins == 0
    session_mean = 5.0 + 38.0 * engagement_propensity + np.where(is_enterprise, 6.0, 0.0)
    raw_session = rng.gamma(shape=3.0, scale=session_mean / 3.0)
    avg_session_minutes = np.where(
        monthly_logins == 0,
        0.0,
        np.clip(raw_session, 1.0, 120.0),
    )
    avg_session_minutes = np.round(avg_session_minutes, 1)

    # Days since last login:
    # - Active accounts (active_days > 0): bounded in [0, 30 - active_days]
    # - Dormant accounts (active_days == 0): in [30, min(tenure_months * 30, 180)]
    max_gap_active = np.maximum(30 - active_days, 0)
    recency_bias = np.clip(1.0 - engagement_propensity, 0.08, 0.95)
    active_gap = np.rint(
        rng.beta(a=1.2, b=2.5, size=n_customers)
        * max_gap_active
        * (0.4 + 0.6 * recency_bias)
    ).astype(int)
    active_gap = np.clip(active_gap, 0, max_gap_active)

    max_dormant_days = np.maximum(np.minimum(tenure_months * 30, 180), 30)
    dormant_gap = rng.integers(30, max_dormant_days + 1)
    days_since_last_login = np.where(active_days == 0, dormant_gap, active_gap).astype(int)

    # Feature adoption proportion in [0.0, 1.0]
    adoption_mean = np.clip(
        0.10
        + 0.72 * engagement_propensity
        + 0.10 * (tenure_months / 60.0)
        + np.where(is_enterprise, 0.06, np.where(is_pro, 0.03, -0.03)),
        0.03,
        0.97,
    )
    kappa = 8.0
    feature_adoption = rng.beta(
        a=adoption_mean * kappa,
        b=(1.0 - adoption_mean) * kappa,
    )
    feature_adoption = np.round(np.clip(feature_adoption, 0.0, 1.0), 3)

    # Month-over-month usage change (%) in [-100.0, 150.0]
    usage_mean = -32.0 + 58.0 * engagement_propensity + 12.0 * (feature_adoption - 0.5)
    usage_change_pct = rng.normal(loc=usage_mean, scale=22.0)
    usage_change_pct = np.where(
        monthly_logins == 0,
        rng.uniform(-100.0, -70.0, size=n_customers),
        usage_change_pct,
    )
    usage_change_pct = np.round(np.clip(usage_change_pct, -100.0, 150.0), 1)

    # 6. Support friction and billing health
    ticket_rate = (
        0.45
        + 2.4 * (1.0 - feature_adoption)
        + 1.3 * np.clip(-usage_change_pct / 100.0, 0.0, 1.0)
        + np.where(is_enterprise, 0.4, 0.0)
    )
    support_tickets_30d = np.clip(rng.poisson(lam=ticket_rate), 0, 25).astype(int)

    payment_fail_rate = (
        0.10
        + 0.45 * (1.0 - engagement_propensity)
        + np.where(is_starter, 0.14, np.where(is_pro, 0.06, -0.05))
    )
    payment_failures_90d = np.clip(
        rng.poisson(lam=np.maximum(payment_fail_rate, 0.02)), 0, 6
    ).astype(int)

    # 7. Probabilistic churn labels via logistic model + Bernoulli sampling
    # Driven exclusively by observable customer features + real-world noise.
    plan_churn_offset = np.where(is_starter, 0.30, np.where(is_pro, 0.0, -0.25))

    churn_logit = (
        0.35
        - 0.032 * tenure_months
        - 0.015 * np.minimum(monthly_logins, 80)
        - 0.065 * active_days
        - 2.40 * feature_adoption
        - 0.018 * avg_session_minutes
        + 0.28 * support_tickets_30d
        + 0.72 * payment_failures_90d
        + 0.038 * np.minimum(days_since_last_login, 60)
        - 0.022 * usage_change_pct
        + plan_churn_offset
        + rng.normal(0.0, 0.45, size=n_customers)
    )
    churn_prob = _sigmoid(churn_logit)
    churn = rng.binomial(n=1, p=churn_prob).astype(int)

    # 8. Assemble observable-only DataFrame
    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_logins": monthly_logins,
            "active_days": active_days,
            "feature_adoption": feature_adoption,
            "avg_session_minutes": avg_session_minutes,
            "support_tickets_30d": support_tickets_30d,
            "payment_failures_90d": payment_failures_90d,
            "days_since_last_login": days_since_last_login,
            "plan_type": plan_type,
            "monthly_revenue": monthly_revenue,
            "usage_change_pct": usage_change_pct,
            "churn": churn,
        }
    )[OUTPUT_COLUMNS]

    return df


def save_synthetic_dataset(
    output_path: Path | None = None,
    n_customers: int = NUM_CUSTOMERS,
    seed: int = CONFIG.random_seed,
) -> Path:
    """Generate and save the synthetic dataset to CSV."""
    target_path = output_path or CONFIG.paths.synthetic_dataset_file
    target_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_dataset(n_customers=n_customers, seed=seed)
    df.to_csv(target_path, index=False)

    churn_rate = df["churn"].mean() * 100.0
    logger.info(
        "Generated %d customers (%d columns) -> %s | Churn rate: %.2f%% (%d churned)",
        df.shape[0],
        df.shape[1],
        target_path,
        churn_rate,
        int(df["churn"].sum()),
    )
    return target_path


def main() -> None:
    """CLI entry point for generating data/raw/synthetic_customers.csv."""
    save_synthetic_dataset()


if __name__ == "__main__":
    main()

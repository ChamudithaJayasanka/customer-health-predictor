"""Synthetic SaaS Customer Dataset Generator (Phase 1).

Generates a realistic, logically consistent synthetic dataset of 5,000 SaaS
customers with probabilistic churn labels for the Customer Health Predictor
project.

Usage:
    python src/generate_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Default configuration
NUM_CUSTOMERS = 5_000
RANDOM_SEED = 42

# Project paths (resolved relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic_customers.csv"

# Final output schema (excludes any internal/hidden generation variables)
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


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute the logistic sigmoid function safely without overflow."""
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def generate_synthetic_saas_data(
    n_customers: int = NUM_CUSTOMERS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a synthetic SaaS customer dataset with probabilistic churn.

    Args:
        n_customers: Number of synthetic customer records to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame containing only the observable customer features and binary
        churn target.
    """
    rng = np.random.default_rng(seed)

    # -------------------------------------------------------------------------
    # 1. Customer identifiers (non-predictive; excluded from churn calculation)
    # -------------------------------------------------------------------------
    customer_id = [f"CUST_{i:05d}" for i in range(1, n_customers + 1)]

    # -------------------------------------------------------------------------
    # 2. Plan tier and monthly recurring revenue (MRR)
    # -------------------------------------------------------------------------
    plan_types = np.array(["Starter", "Pro", "Enterprise"])
    plan_probs = np.array([0.45, 0.38, 0.17])
    plan_type = rng.choice(plan_types, size=n_customers, p=plan_probs)

    # Monthly revenue reflects tier pricing plus realistic seat/add-on variance
    monthly_revenue = np.empty(n_customers, dtype=float)
    is_starter = plan_type == "Starter"
    is_pro = plan_type == "Pro"
    is_enterprise = plan_type == "Enterprise"

    monthly_revenue[is_starter] = rng.choice(
        [29.0, 49.0, 79.0, 99.0],
        size=is_starter.sum(),
        p=[0.30, 0.40, 0.20, 0.10],
    ) + rng.normal(0.0, 3.0, size=is_starter.sum())
    monthly_revenue[is_pro] = rng.normal(249.0, 65.0, size=is_pro.sum())
    monthly_revenue[is_enterprise] = rng.lognormal(
        mean=np.log(1400.0), sigma=0.35, size=is_enterprise.sum()
    )

    # Enforce realistic positive bounds per tier
    monthly_revenue[is_starter] = np.clip(monthly_revenue[is_starter], 19.0, 120.0)
    monthly_revenue[is_pro] = np.clip(monthly_revenue[is_pro], 129.0, 550.0)
    monthly_revenue[is_enterprise] = np.clip(
        monthly_revenue[is_enterprise], 650.0, 5000.0
    )
    monthly_revenue = np.round(monthly_revenue, 2)

    # -------------------------------------------------------------------------
    # 3. Customer tenure (months since signup, range [1, 60])
    # -------------------------------------------------------------------------
    # Enterprise and Pro accounts typically skew toward longer tenures
    tenure_raw = np.empty(n_customers, dtype=float)
    tenure_raw[is_starter] = rng.gamma(shape=1.6, scale=7.5, size=is_starter.sum())
    tenure_raw[is_pro] = rng.gamma(shape=2.1, scale=9.5, size=is_pro.sum())
    tenure_raw[is_enterprise] = rng.gamma(
        shape=2.8, scale=10.5, size=is_enterprise.sum()
    )
    tenure_months = np.clip(np.rint(tenure_raw), 1, 60).astype(int)

    # -------------------------------------------------------------------------
    # 4. Internal engagement & friction profiles (used only to create realistic
    #    correlations between observable features; never saved to the CSV)
    # -------------------------------------------------------------------------
    # Base engagement propensity in [0, 1], slightly higher on higher plans
    # and for established accounts.
    plan_engagement_boost = np.where(
        is_enterprise, 0.12, np.where(is_pro, 0.05, -0.04)
    )
    tenure_boost = 0.08 * np.log1p(tenure_months) / np.log1p(60)
    engagement_latent = np.clip(
        rng.beta(a=2.3, b=2.0, size=n_customers)
        + plan_engagement_boost
        + tenure_boost
        + rng.normal(0.0, 0.07, size=n_customers),
        0.02,
        0.98,
    )

    # -------------------------------------------------------------------------
    # 5. Core behavioral engagement metrics (with strict logical consistency)
    # -------------------------------------------------------------------------
    # Active days in the last 30 days: integer in [0, 30]
    active_days = rng.binomial(n=30, p=np.clip(engagement_latent * 0.88, 0.01, 0.96))

    # Introduce a small dormant segment (~5% of low-engagement users with 0 active days)
    dormant_mask = (engagement_latent < 0.25) & (rng.random(n_customers) < 0.35)
    active_days = np.where(dormant_mask, 0, active_days).astype(int)

    # Monthly logins must be >= active_days (and exactly 0 when active_days == 0)
    extra_logins_rate = 0.35 + 1.6 * engagement_latent
    extra_logins = rng.poisson(lam=np.maximum(active_days * extra_logins_rate, 0.0))
    monthly_logins = np.where(active_days == 0, 0, active_days + extra_logins).astype(int)

    # Average session duration (minutes): 0.0 if no logins, else positive
    session_mean = 5.0 + 38.0 * engagement_latent + np.where(is_enterprise, 6.0, 0.0)
    raw_session = rng.gamma(shape=3.0, scale=session_mean / 3.0)
    avg_session_minutes = np.where(
        monthly_logins == 0,
        0.0,
        np.clip(raw_session, 1.0, 120.0),
    )
    avg_session_minutes = np.round(avg_session_minutes, 1)

    # Days since last login:
    # - If active_days == 30 -> 0 days
    # - If 0 < active_days < 30 -> bounded in [0, 30 - active_days]
    # - If active_days == 0 -> >= 30 days, capped by account age (tenure_months * 30)
    max_gap_active = np.maximum(30 - active_days, 0)
    # Higher engagement users logged in more recently within their allowed window
    recency_bias = np.clip(1.0 - engagement_latent, 0.08, 0.95)
    active_gap = np.rint(
        rng.beta(a=1.2, b=2.5, size=n_customers) * max_gap_active * (0.4 + 0.6 * recency_bias)
    ).astype(int)
    active_gap = np.clip(active_gap, 0, max_gap_active)

    max_dormant_days = np.minimum(tenure_months * 30, 180)
    # Ensure upper bound is at least 30 for 1-month-old dormant accounts
    max_dormant_days = np.maximum(max_dormant_days, 30)
    dormant_gap = rng.integers(30, max_dormant_days + 1)

    days_since_last_login = np.where(
        active_days == 0, dormant_gap, active_gap
    ).astype(int)

    # Feature adoption: proportion of key product features used, in [0.0, 1.0]
    adoption_mean = np.clip(
        0.10
        + 0.72 * engagement_latent
        + 0.10 * (tenure_months / 60.0)
        + np.where(is_enterprise, 0.06, np.where(is_pro, 0.03, -0.03)),
        0.03,
        0.97,
    )
    # Beta parameterization with concentration kappa=8 for realistic spread
    kappa = 8.0
    feature_adoption = rng.beta(
        a=adoption_mean * kappa,
        b=(1.0 - adoption_mean) * kappa,
    )
    feature_adoption = np.round(np.clip(feature_adoption, 0.0, 1.0), 3)

    # Usage change (%) vs prior 30-day period, in [-100.0, 150.0]
    # Engaged customers tend to grow or stay stable; disengaged customers decline.
    usage_mean = -32.0 + 58.0 * engagement_latent + 12.0 * (feature_adoption - 0.5)
    usage_change_pct = rng.normal(loc=usage_mean, scale=22.0)
    # Dormant accounts experienced a severe usage drop
    usage_change_pct = np.where(
        monthly_logins == 0,
        rng.uniform(-100.0, -70.0, size=n_customers),
        usage_change_pct,
    )
    usage_change_pct = np.round(np.clip(usage_change_pct, -100.0, 150.0), 1)

    # -------------------------------------------------------------------------
    # 6. Support friction and billing health
    # -------------------------------------------------------------------------
    # Support tickets in last 30 days: higher when adoption is low or usage drops
    ticket_rate = (
        0.45
        + 2.4 * (1.0 - feature_adoption)
        + 1.3 * np.clip(-usage_change_pct / 100.0, 0.0, 1.0)
        + np.where(is_enterprise, 0.4, 0.0)
    )
    support_tickets_30d = np.clip(rng.poisson(lam=ticket_rate), 0, 25).astype(int)

    # Payment failures in last 90 days: rarer on Enterprise (invoiced), higher
    # when customers are disengaged or on self-serve plans
    payment_fail_rate = (
        0.10
        + 0.45 * (1.0 - engagement_latent)
        + np.where(is_starter, 0.14, np.where(is_pro, 0.06, -0.05))
    )
    payment_failures_90d = np.clip(
        rng.poisson(lam=np.maximum(payment_fail_rate, 0.02)), 0, 6
    ).astype(int)

    # -------------------------------------------------------------------------
    # 7. Probabilistic churn generation (logistic model + Bernoulli sampling)
    # -------------------------------------------------------------------------
    # Churn log-odds are driven strictly by observable behavioral/billing
    # features plus zero-mean noise (never by customer_id).
    # Negative coefficients reduce churn risk; positive coefficients increase it.
    plan_churn_offset = np.where(is_starter, 0.30, np.where(is_pro, 0.0, -0.25))

    churn_logit = (
        0.35  # baseline intercept calibrated for ~20% SaaS churn rate
        - 0.032 * tenure_months  # longer-tenured customers churn less
        - 0.015 * np.minimum(monthly_logins, 80)  # higher login volume reduces risk
        - 0.065 * active_days  # consistent daily activity reduces risk
        - 2.40 * feature_adoption  # deeper feature adoption strongly retains users
        - 0.018 * avg_session_minutes  # longer sessions indicate product value
        + 0.28 * support_tickets_30d  # frequent support issues signal friction
        + 0.72 * payment_failures_90d  # billing failures strongly elevate churn
        + 0.038 * np.minimum(days_since_last_login, 60)  # inactivity increases risk
        - 0.022 * usage_change_pct  # declining usage (negative pct) increases risk
        + plan_churn_offset
        + rng.normal(0.0, 0.45, size=n_customers)  # unobservable real-world randomness
    )

    churn_probability = sigmoid(churn_logit)
    churn = rng.binomial(n=1, p=churn_probability).astype(int)

    # -------------------------------------------------------------------------
    # 8. Assemble final DataFrame (observable columns only)
    # -------------------------------------------------------------------------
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


def main() -> None:
    """Generate the dataset and save it to data/synthetic_customers.csv."""
    df = generate_synthetic_saas_data(n_customers=NUM_CUSTOMERS, seed=RANDOM_SEED)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    churn_rate = df["churn"].mean() * 100.0
    print(f"Saved synthetic dataset to: {OUTPUT_PATH}")
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Overall churn rate: {churn_rate:.2f}% ({df['churn'].sum():,} churned)")


if __name__ == "__main__":
    main()

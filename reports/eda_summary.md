# Exploratory Data Analysis Summary

**Dataset:** `data/raw/synthetic_customers.csv` (`5,000` rows × `13` columns)  
**Reproducible Sources:** `notebooks/01_exploratory_data_analysis.ipynb` and `src/data/run_eda.py`  
**Figures Directory:** `reports/figures/`

> **Methodological Note:** All findings below describe **statistical associations and observed patterns** in the synthetic dataset. Correlations do not imply causal relationships.

---

## 1. Executive Summary

- **Class Balance:** Out of `5,000` SaaS customer records, `4,106` (`82.12%`) are retained (`churn = 0`) and `894` (`17.88%`) are churned (`churn = 1`).
- **Data Integrity:** `0` missing values, `0` duplicate rows, and `5,000` unique `customer_id` values. All activity fields satisfy logical consistency constraints.
- **Strongest Churn Associations:** Lower engagement (`active_days`, `monthly_logins`, `feature_adoption`, `usage_change_pct`) and higher inactivity/friction (`days_since_last_login`, `support_tickets_30d`, `payment_failures_90d`) are strongly associated with higher observed churn rates.
- **Plan Tier Gradient:** Observed churn rates vary substantially across subscription tiers, from `28.28%` on `Starter` down to `11.21%` on `Pro` and `4.44%` on `Enterprise`.

---

## 2. Missing Values & Outlier Investigation (IQR Method)

No missing values or duplicate records exist. Using the standard `1.5 × IQR` rule, flagged outliers reflect legitimate right-skewed SaaS distributions rather than data errors:

| Feature | Median | IQR | Upper Fence | Outliers (`n`) | Outliers (`%`) | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `monthly_revenue` | 167.00 | 248.72 | 671.40 | 824 | 16.48% | Expected right-tail from Enterprise accounts (\$650–\$5,000 MRR). |
| `support_tickets_30d` | 1.00 | 1.00 | 3.50 | 561 | 11.22% | High-friction accounts (4–12 tickets/month); strong churn signal. |
| `days_since_last_login` | 2.00 | 4.00 | 11.00 | 276 | 5.52% | Includes `141` dormant accounts (`active_days == 0`, 30–178 days inactive). |
| `avg_session_minutes` | 24.10 | 24.30 | 74.75 | 177 | 3.54% | Heavy-usage power sessions (up to 120 min). |
| `tenure_months` | 14.00 | 18.00 | 52.00 | 166 | 3.32% | Long-tenured loyal accounts (53–60 months). |
| `usage_change_pct` | 3.60 | 37.62 | 78.34 | 160 | 3.20% | Steep usage drops (dormant accounts) or rapid expansion spikes. |
| `payment_failures_90d` | 0.00 | 1.00 | 2.50 | 49 | 0.98% | Accounts with 3–5 billing failures; strongly associated with churn. |
| `monthly_logins` | 37.00 | 32.00 | 102.00 | 0 | 0.00% | No IQR outliers. |
| `active_days` | 16.00 | 10.00 | 36.00 | 0 | 0.00% | Bounded in `[0, 30]`. |
| `feature_adoption` | 0.58 | 0.38 | 1.33 | 0 | 0.00% | Bounded in `[0.0, 1.0]`. |

**Recommendation for Preprocessing:** Do **not** drop these outliers—they carry high-value risk and tier information. Tree-based models (e.g., XGBoost) handle skewed features naturally, while linear models will benefit from scaling or log transforms on `monthly_revenue` and `days_since_last_login`.

---

## 3. Churned vs. Retained Customer Comparison

| Feature | Retained Mean (`0`) | Churned Mean (`1`) | Observed Direction |
| --- | ---: | ---: | --- |
| `active_days` | 17.46 | 8.24 | Lower in churned accounts |
| `monthly_logins` | 43.75 | 16.92 | Lower in churned accounts |
| `feature_adoption` | 0.624 | 0.322 | Lower in churned accounts |
| `usage_change_pct` | +8.48% | -27.77% | Declining usage in churned accounts |
| `avg_session_minutes` | 31.50 | 15.85 | Shorter sessions in churned accounts |
| `tenure_months` | 19.18 | 12.72 | Shorter tenure in churned accounts |
| `monthly_revenue` | \$407.85 | \$159.39 | Lower average MRR in churned accounts |
| `days_since_last_login` | 2.73 | 19.28 | Longer inactivity in churned accounts |
| `support_tickets_30d` | 1.47 | 2.80 | Higher ticket volume in churned accounts |
| `payment_failures_90d` | 0.31 | 0.66 | More billing failures in churned accounts |

---

## 4. Subscription Plan Differences

| Plan Type | Customers | Share (%) | Avg MRR | Avg Tenure (mo) | Avg Logins | Avg Adoption | Avg Tickets | Observed Churn Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Starter` | 2,284 | 45.68% | \$53.28 | 11.95 | 33.36 | 0.47 | 1.91 | **28.28%** |
| `Pro` | 1,882 | 37.64% | \$248.81 | 20.66 | 41.46 | 0.62 | 1.49 | **11.21%** |
| `Enterprise` | 834 | 16.68% | \$1,471.46 | 28.73 | 48.64 | 0.72 | 1.62 | **4.44%** |

Higher-tier plans are observed alongside longer tenures, higher login frequency, deeper feature adoption, and substantially lower churn rates.

---

## 5. Customer Engagement, Support Friction & Billing Health

### Engagement Segments (`active_days`)
| Segment | Customers | Observed Churn Rate | Avg Adoption | Avg Usage Change | Avg MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dormant / Very Low (`0–5d`) | 387 | **77.00%** | 0.24 | -45.69% | \$168.01 |
| Low–Moderate (`6–14d`) | 1,649 | **28.14%** | 0.44 | -7.21% | \$294.10 |
| Engaged (`15–22d`) | 2,060 | **6.07%** | 0.63 | +9.03% | \$374.05 |
| Power Users (`23–30d`) | 904 | **0.77%** | 0.81 | +23.19% | \$549.33 |

- Among the `141` completely dormant accounts (`active_days == 0`, `2.82%` of total), the observed churn rate reaches **97.16%**.

### Support Tickets (Last 30 Days)
- `0` tickets (`n=1,106`): **5.88%** churn
- `1` ticket (`n=1,466`): **10.85%** churn
- `2` tickets (`n=1,181`): **17.70%** churn
- `3` tickets (`n=686`): **26.82%** churn
- `4–5` tickets (`n=461`): **44.69%** churn
- `6+` tickets (`n=100`): **71.00%** churn

### Payment Failures (Last 90 Days)
- `0` failures (`n=3,476`): **12.97%** churn
- `1` failure (`n=1,243`): **25.99%** churn
- `2` failures (`n=232`): **41.81%** churn
- `3+` failures (`n=49`): **46.94%** churn

---

## 6. Correlation Analysis

Pearson correlations (`r`) with `churn` (associations only, not causal effects):

| Feature | Pearson `r` with `churn` | Association Strength |
| --- | ---: | --- |
| `active_days` | `-0.516` | Strong negative |
| `monthly_logins` | `-0.479` | Moderate–strong negative |
| `feature_adoption` | `-0.478` | Moderate–strong negative |
| `usage_change_pct` | `-0.463` | Moderate–strong negative |
| `days_since_last_login` | `+0.365` | Moderate positive |
| `support_tickets_30d` | `+0.346` | Moderate positive |
| `avg_session_minutes` | `-0.293` | Moderate negative |
| `payment_failures_90d` | `+0.215` | Weak–moderate positive |
| `tenure_months` | `-0.179` | Weak negative |
| `monthly_revenue` | `-0.173` | Weak negative |

**Multicollinearity Note:** Engagement variables (`active_days`, `monthly_logins`, `feature_adoption`, `avg_session_minutes`, `usage_change_pct`) exhibit substantial inter-correlation. Regularized models (Logistic Regression with L2 penalty) and tree ensembles (Random Forest / XGBoost) should be evaluated in the modeling phase, and permutation or SHAP importance should be preferred over raw unregularized coefficients.

---

## 7. Potential Churn Indicators for Future Modeling & Retention Rules

1. **Inactivity & Engagement Decay:** `active_days <= 5`, `days_since_last_login >= 15`, or `usage_change_pct <= -25%` are strongly associated with elevated churn risk.
2. **Shallow Product Adoption:** Accounts with `feature_adoption < 0.40` experience markedly higher churn than deeply adopted accounts.
3. **Support Escalation:** Opening `4+` tickets in 30 days is associated with `45%–71%` observed churn rates.
4. **Billing Friction:** Even a single payment failure in 90 days doubles the observed churn rate (`12.97%` → `25.99%`), rising above `41%` at `2+` failures.
5. **Early-Tenure Starter Accounts:** Lower-tenure `Starter` accounts combine lower adoption with the highest plan-level churn rate (`28.28%`).

---

## 8. Generated Visualizations (`reports/figures/`)

1. `churn_distribution.png` — Overall retained vs. churned counts and percentages.
2. `feature_adoption_distribution.png` — Density/histogram of feature adoption split by churn status.
3. `monthly_logins_distribution.png` — Density/histogram of monthly logins split by churn status.
4. `active_days_vs_churn.png` — Boxplot and bucketed churn rates across active days.
5. `support_tickets_vs_churn.png` — Boxplot and churn rates across support ticket volumes.
6. `payment_failures_vs_churn.png` — Churn rates by 90-day payment failure counts.
7. `plan_type_vs_churn.png` — Customer volume and churn rate by subscription plan.
8. `correlation_heatmap.png` — Lower-triangular Pearson correlation heatmap across all numeric features and churn.
9. `numerical_feature_boxplots.png` — 2×5 grid of boxplots comparing all 10 numeric features by churn status.

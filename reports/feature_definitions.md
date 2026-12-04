# Feature Definitions & Preprocessing Pipeline Documentation

**Pipeline Implementation:** `src/preprocessing/preprocessor.py`, `src/preprocessing/feature_engineering.py`, `src/preprocessing/split_data.py`  
**Fitted Artifact:** `artifacts/preprocessor.joblib`  
**Processed Splits:** `data/processed/train.csv` (70%), `data/processed/val.csv` (15%), `data/processed/test.csv` (15%)

---

## 1. Excluded Columns

| Column | Handling | Reason |
| --- | --- | --- |
| `customer_id` | Dropped prior to modeling | Non-predictive account identifier; excluded to prevent memorization/leakage. |
| `churn` | Separated as binary target (`y`) | Supervised target variable (`0` = retained, `1` = churned). |

---

## 2. Raw Predictive Features

| Feature | Type | Preprocessing | Description |
| --- | --- | --- | --- |
| `tenure_months` | Continuous | Median imputation + `StandardScaler` | Account age in months (`1`–`60`). |
| `monthly_logins` | Continuous | Median imputation + `StandardScaler` | Total logins in the last 30 days. |
| `active_days` | Continuous | Median imputation + `StandardScaler` | Distinct active days in the last 30 days (`0`–`30`). |
| `feature_adoption` | Continuous | Median imputation + `StandardScaler` | Proportion of core product features adopted (`0.0`–`1.0`). |
| `avg_session_minutes` | Continuous | Median imputation + `StandardScaler` | Average session length in minutes. |
| `support_tickets_30d` | Continuous | Median imputation + `StandardScaler` | Support tickets opened in the last 30 days. |
| `payment_failures_90d` | Continuous | Median imputation + `StandardScaler` | Failed billing attempts in the last 90 days. |
| `days_since_last_login` | Continuous | Median imputation + `StandardScaler` | Days elapsed since most recent login. |
| `monthly_revenue` | Continuous | Median imputation + `StandardScaler` | Monthly recurring revenue (MRR) in USD. |
| `usage_change_pct` | Continuous | Median imputation + `StandardScaler` | Month-over-month percentage change in usage. |
| `plan_type` | Categorical | Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` | Subscription tier (`Starter`, `Pro`, `Enterprise`) expanded into binary indicator columns. |

---

## 3. Engineered Features (`SaaSFeatureEngineer`)

All engineered features are computed strictly row-by-row from observable inputs (no target usage or cross-row statistics), ensuring zero data leakage and seamless reuse on future uploaded CSV files.

| Engineered Feature | Formula / Definition | Preprocessing | Rationale |
| --- | --- | --- | --- |
| `logins_per_active_day` | `monthly_logins / active_days` (`0.0` if `active_days == 0`) | Median imputation + `StandardScaler` | Decouples daily session intensity from active day count (addresses `r = 0.96` collinearity). |
| `total_monthly_minutes` | `monthly_logins * avg_session_minutes` | Median imputation + `StandardScaler` | Captures total monthly product time investment. |
| `active_day_ratio` | `active_days / 30.0` | Median imputation + `StandardScaler` | Normalized monthly engagement cadence in `[0, 1]`. |
| `engagement_index` | `0.40 * active_day_ratio + 0.40 * feature_adoption + 0.20 * clip(avg_session_minutes / 60, 0, 1)` | Median imputation + `StandardScaler` | Composite 0–1 product engagement summary metric. |
| `friction_score` | `support_tickets_30d + 2.0 * payment_failures_90d` | Median imputation + `StandardScaler` | Aggregates customer support friction and high-impact billing failures. |
| `is_dormant` | `1.0` if `active_days == 0` else `0.0` | Most-frequent imputation (unscaled) | Explicitly flags dormant accounts (observed churn rate `97.16%` in EDA). |
| `is_declining_usage` | `1.0` if `usage_change_pct < -15.0` else `0.0` | Most-frequent imputation (unscaled) | Flags steep month-over-month usage contraction. |
| `log_monthly_revenue` | `log1p(max(monthly_revenue, 0))` | Median imputation + `StandardScaler` | Stabilizes right-skewed Enterprise MRR distribution for linear models. |
| `log_days_since_last_login` | `log1p(max(days_since_last_login, 0))` | Median imputation + `StandardScaler` | Compresses heavy upper tail of dormant account inactivity. |

---

## 4. Data Leakage Prevention

1. **Split Before Fit:** `split_customer_data()` performs stratified 70% / 15% / 15% splitting (`random_state=42`) on the raw DataFrame before any imputer, encoder, or scaler is fitted.
2. **Train-Only Fitting:** `preprocessor.fit(X_train)` computes medians, modes, one-hot categories, means, and standard deviations strictly from the training fold.
3. **NaN-Safe Feature Engineering:** If an uploaded CSV contains missing raw values, `SaaSFeatureEngineer` propagates `NaN` to affected derived columns so the training-fitted `SimpleImputer` fills them consistently.
4. **Production Reuse:** `artifacts/preprocessor.joblib` encapsulates both feature engineering and column transformations in a single Scikit-learn `Pipeline`, allowing identical preprocessing of future unseen CSV uploads.

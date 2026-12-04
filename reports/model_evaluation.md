# Model Evaluation & Explainability Report

**Evaluated Model:** `artifacts/churn_model.joblib` (Selected Logistic Regression Pipeline)  
**Evaluation Set:** Held-out Test Set (`n = 750`, `17.87%` churn)  
**Explainability Method:** `Analytical Linear SHAP (exact log-odds attribution)` + ROC-AUC Permutation Importance

> **Methodological Caution:** Feature importance and SHAP values explain how the model uses **statistical associations** in the synthetic dataset to compute churn probabilities. They are **not proof of causal relationships**, and synthetic-data metrics do not represent expected production accuracy.

---

## 1. Key Concepts: Churn Probability vs. Model Prediction vs. Health Score

To keep analytics transparent for business stakeholders, this application separates three distinct quantities:

| Concept | Scale / Type | How It Is Computed | Operational Meaning |
| --- | --- | --- | --- |
| **Churn Probability** (`p`) | Continuous `[0.0, 1.0]` | Output of `model.predict_proba(X)[:, 1]` | Estimated likelihood that an account will churn given its observed usage and billing signals. |
| **Model Prediction** (`ŷ`) | Binary `{0, 1}` | `1` if `p >= threshold` else `0` | Hard classification decision that depends on the chosen operating threshold (e.g., `0.50` vs. `0.30`). |
| **Customer Health Score** | Continuous `0–100` | `(1 - p) × 100`, mapped to **Healthy** (`>= 70`), **At Risk** (`40–69.9`), **Critical** (`< 40`) | Business-friendly retention index where higher scores indicate healthier accounts, enabling tiered playbooks rather than a single binary cutoff. |

---

## 2. Classification Performance & Threshold Trade-off

| Metric | Default Threshold (`0.50`) | Retention-Focused Threshold (`0.30`) |
| --- | ---: | ---: |
| **ROC-AUC** (threshold-independent) | **0.9143** | **0.9143** |
| **PR-AUC (Average Precision)** | **0.7377** | **0.7377** |
| Precision | 0.7529 | 0.5839 |
| Recall | 0.4776 | 0.6493 |
| F1-Score | 0.5845 | 0.6148 |
| Confusion Matrix (`TN / FP / FN / TP`) | `595 / 21 / 70 / 64` | `554 / 62 / 47 / 87` |

- At the default `0.50` threshold, precision is high (`75.3%`), meaning flagged accounts are very likely to churn, but `70` of `134` churners are missed (`Recall = 47.8%`).
- Lowering the operational outreach threshold to `0.30` raises recall to **`64.9%`** while maintaining **`58.4%`** precision (and higher F1: **`0.6148`**), which is typically preferable when the cost of a missed churner exceeds the cost of a proactive CSM check-in.

---

## 3. False Positive & False Negative Error Analysis (Threshold = 0.50)

| Outcome | Count | Avg Churn Prob | Avg Active Days | Avg Adoption | Avg Usage Change (%) | Avg Tickets (30d) | Avg Payment Fails (90d) | Avg MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TN (Correct Retained) | 595 | 0.08 | 18.0 | 0.64 | +10.6% | 1.44 | 0.26 | \$458.06 |
| FP (False Alarm) | 21 | 0.61 | 7.5 | 0.28 | -32.3% | 3.05 | 0.52 | \$237.52 |
| FN (Missed Churn) | 70 | 0.25 | 12.0 | 0.40 | -15.2% | 1.83 | 0.49 | \$210.96 |
| TP (Caught Churn) | 64 | 0.80 | 4.2 | 0.25 | -47.3% | 3.22 | 0.78 | \$69.73 |

**Error Insights:**
- **False Positives (False Alarms):** These retained customers exhibit severely degraded behavioral signals (low active days, low feature adoption, negative usage change, elevated tickets/payment failures) closely resembling churned accounts. In a SaaS retention workflow, reaching out to these customers is usually beneficial rather than harmful.
- **False Negatives (Missed Churners):** These churned customers had intermediate predicted probabilities (often `0.25–0.49`)—moderate activity and adoption—highlighting the probabilistic nature of churn and why tiered health scoring (`At Risk` vs. `Critical`) catches many of them before they cross `0.50`.

---

## 4. Model Calibration Assessment

- **Brier Score:** `0.0842` (lower is better; compares predicted probabilities against binary outcomes; prevalence-only baseline is `0.1468`).
- **Expected Calibration Error (ECE, 10 bins):** `0.0208`.
- The reliability diagram (`reports/figures/eval_calibration_curve.png`) shows that predicted probabilities track observed churn fractions closely across probability bins, supporting the use of `churn_probability` directly to compute 0–100 customer health scores without aggressive post-hoc recalibration.

---

## 5. Global Feature Importance & SHAP Explainability

### Top 10 Features by Global Mean |SHAP| (Log-Odds Magnitude)

| Rank | Transformed Feature | Mean |SHAP| | Mean Signed SHAP | Std SHAP |
| ---: | --- | ---: | ---: | ---: |
| 1 | `usage_change_pct` | 0.3625 | -0.0014 | 0.4669 |
| 2 | `engagement_index` | 0.2538 | -0.0151 | 0.3051 |
| 3 | `feature_adoption` | 0.2488 | -0.0136 | 0.2925 |
| 4 | `friction_score` | 0.2057 | -0.0207 | 0.2562 |
| 5 | `support_tickets_30d` | 0.1897 | -0.0093 | 0.2381 |
| 6 | `active_days` | 0.1825 | -0.0054 | 0.2199 |
| 7 | `active_day_ratio` | 0.1825 | -0.0054 | 0.2199 |
| 8 | `avg_session_minutes` | 0.1806 | -0.0132 | 0.2360 |
| 9 | `tenure_months` | 0.1570 | -0.0155 | 0.2005 |
| 10 | `monthly_logins` | 0.1561 | -0.0042 | 0.1854 |

### Permutation Importance on Raw Input Features (ROC-AUC Drop)

| Rank | Raw Input Feature | Mean ROC-AUC Drop | Std |
| ---: | --- | ---: | ---: |
| 1 | `monthly_logins` | 0.1048 | 0.0113 |
| 2 | `usage_change_pct` | 0.0205 | 0.0050 |
| 3 | `feature_adoption` | 0.0127 | 0.0035 |
| 4 | `active_days` | 0.0125 | 0.0069 |
| 5 | `payment_failures_90d` | 0.0096 | 0.0020 |
| 6 | `tenure_months` | 0.0036 | 0.0015 |
| 7 | `monthly_revenue` | 0.0027 | 0.0019 |
| 8 | `avg_session_minutes` | 0.0024 | 0.0038 |
| 9 | `support_tickets_30d` | 0.0016 | 0.0032 |
| 10 | `plan_type` | 0.0013 | 0.0011 |

### Local Customer Explanation Examples

- **High-Risk Example (Test Row #497):** Churn Probability = `0.991` | Health Score = `0.9` (`Critical`) | Actual Churn = `1`
  - `usage_change_pct`: `+1.4217` log-odds (increases churn risk)
  - `logins_per_active_day`: `+0.7457` log-odds (increases churn risk)
  - `engagement_index`: `+0.7294` log-odds (increases churn risk)
  - `friction_score`: `+0.6066` log-odds (increases churn risk)
  - `feature_adoption`: `+0.5952` log-odds (increases churn risk)
- **Healthy Example (Test Row #166):** Churn Probability = `0.000` | Health Score = `100.0` (`Healthy`) | Actual Churn = `0`
  - `usage_change_pct`: `-1.2918` log-odds (reduces churn risk)
  - `engagement_index`: `-0.6891` log-odds (reduces churn risk)
  - `feature_adoption`: `-0.5156` log-odds (reduces churn risk)
  - `active_days`: `-0.4500` log-odds (reduces churn risk)
  - `active_day_ratio`: `-0.4500` log-odds (reduces churn risk)

---

## 6. Model Limitations

1. **Synthetic Data Generalization:** Performance (`ROC-AUC = 0.9143`) reflects a synthetic SaaS data-generating process and cannot be extrapolated to real-world customer telemetry without retraining on historical production data.
2. **Correlated Features Split Attribution:** Because engagement features (`active_days`, `monthly_logins`, `engagement_index`, `active_day_ratio`) are strongly correlated, individual linear coefficients and SHAP values share credit across correlated signals.
3. **No Causal Guarantees:** High SHAP magnitude indicates predictive association within the model, not that intervening on a single metric alone will causally prevent churn.
4. **Static Snapshot:** The model scores point-in-time 30/90-day aggregates and does not capture multi-quarter usage trajectories, contract renewal dates, or qualitative account sentiment.

---

## 7. Generated Evaluation Figures (`reports/figures/`)

- `eval_roc_pr_curves.png` — Held-out test ROC and Precision-Recall curves.
- `eval_confusion_matrices.png` — Confusion matrices at `0.50` vs. `0.30` thresholds.
- `eval_calibration_curve.png` — Reliability diagram and predicted probability histograms.
- `eval_feature_importance.png` — Global Mean |SHAP| and raw-feature permutation importance.

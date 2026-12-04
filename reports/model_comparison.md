# Churn Prediction Model Comparison Report

**Selected Model:** `Logistic Regression`  
**Primary Selection Metric:** Validation `ROC-AUC` (held-out test set used only after selection)  
**Dataset Splits:** Train `3,500` (`17.89%` churn) | Validation `750` (`17.87%` churn) | Test `750` (`17.87%` churn)  
**Random Seed:** `42` | **CV Folds:** `5` (Stratified)

> **Important Disclaimer:** All results below were measured on a **synthetic SaaS dataset** (`data/raw/synthetic_customers.csv`). Synthetic-data performance reflects the controlled data-generating process and **does not represent expected real-world production performance**.

---

## 1. Validation Model Comparison

| Model | CV ROC-AUC (Mean) | Val ROC-AUC | Val Precision | Val Recall | Val F1-Score | Best Hyperparameters |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Logistic Regression **(Selected)** | 0.9109 | **0.9198** | 0.7927 | 0.4851 | 0.6019 | `C=0.05`, `class_weight=None` |
| Random Forest | 0.9008 | **0.9093** | 0.5362 | 0.8284 | 0.6510 | `class_weight=balanced`, `max_depth=6`, `min_samples_leaf=5` |
| XGBoost | 0.9039 | **0.9162** | 0.7805 | 0.4776 | 0.5926 | `learning_rate=0.03`, `max_depth=3`, `n_estimators=150`, `scale_pos_weight=1.0` |

### Validation Confusion Matrices (Threshold = 0.50)

| Model | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 599 | 17 | 69 | 65 |
| Random Forest | 520 | 96 | 23 | 111 |
| XGBoost | 598 | 18 | 70 | 64 |

---

## 2. Held-Out Test Set Evaluation (`Logistic Regression` Only)

The held-out test set (`n = 750`) was touched **once**, strictly after model selection on the validation set.

| Metric | Held-Out Test Value |
| --- | ---: |
| **ROC-AUC** | **0.9143** |
| Precision | 0.7529 |
| Recall | 0.4776 |
| F1-Score | 0.5845 |
| Confusion Matrix (`[[TN, FP], [FN, TP]]`) | `[[595, 21], [70, 64]]` |

---

## 3. Model Interpretation — Top Features (`Logistic Regression`)

| Rank | Feature | Signed Coefficient | Abs Importance | Effect on Churn Risk |
| ---: | --- | ---: | ---: | --- |
| 1 | `usage_change_pct` | `-0.4467` | 0.4467 | Reduces risk |
| 2 | `engagement_index` | `-0.2996` | 0.2996 | Reduces risk |
| 3 | `feature_adoption` | `-0.2914` | 0.2914 | Reduces risk |
| 4 | `plan_type_Starter` | `+0.2820` | 0.2820 | Increases risk |
| 5 | `friction_score` | `+0.2768` | 0.2768 | Increases risk |
| 6 | `support_tickets_30d` | `+0.2518` | 0.2518 | Increases risk |
| 7 | `avg_session_minutes` | `-0.2303` | 0.2303 | Reduces risk |
| 8 | `plan_type_Pro` | `-0.2221` | 0.2221 | Reduces risk |
| 9 | `active_days` | `-0.2167` | 0.2167 | Reduces risk |
| 10 | `active_day_ratio` | `-0.2167` | 0.2167 | Reduces risk |
| 11 | `tenure_months` | `-0.1988` | 0.1988 | Reduces risk |
| 12 | `logins_per_active_day` | `-0.1954` | 0.1954 | Reduces risk |

---

## 4. Methodology & Class Imbalance Notes

- **Leakage Prevention:** The Task 04 preprocessing pipeline (`SaaSFeatureEngineer` + `ColumnTransformer`) is nested inside each model's Scikit-learn `Pipeline`, ensuring imputers, scalers, and one-hot encoders are fit exclusively inside each CV training fold.
- **Class Imbalance Handling:** With an `17.88%` positive churn rate (~4.6:1 class ratio), class weighting (`class_weight='balanced'` for Logistic Regression / Random Forest and `scale_pos_weight` for XGBoost) was included in the cross-validation search grid so weighting is applied only when justified by CV ROC-AUC.
- **Deployment Readiness:** The saved artifact `artifacts/churn_model.joblib` is a self-contained Scikit-learn `Pipeline` that accepts raw customer usage DataFrames (with or without `customer_id`) and outputs churn probabilities directly.
- **Visualization:** Validation ROC curves are saved in `reports/figures/model_comparison_roc.png`.

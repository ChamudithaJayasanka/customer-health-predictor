# Customer Health Predictor for SaaS

A modular, end-to-end machine learning and analytics application that predicts SaaS customer churn risk, calculates transparent 0–100 customer health scores, classifies accounts into **Healthy**, **At Risk**, and **Critical** tiers, recommends prioritized customer retention actions, and presents interactive insights via a Streamlit + Plotly dashboard.

> **Portfolio & Validation Notice:** This project was developed and evaluated on a **reproducible synthetic SaaS dataset** (`5,000` accounts). Reported model metrics and rubric usefulness scores demonstrate system architecture and methodology—they **do not represent validated real-world production performance** without retraining and longitudinal testing on live customer telemetry.

---

## 1. Business Problem

Subscription (SaaS) businesses depend on net revenue retention. Acquiring a new customer is significantly more expensive than retaining an existing one, yet Customer Success teams often react only *after* a cancellation notice arrives. Key operational challenges include:

- **Delayed visibility:** Usage decay, shallow feature adoption, support escalations, and billing failures live in separate signals.
- **Prioritization overload:** Customer Success Managers (CSMs) cannot manually inspect thousands of accounts every week.
- **Black-box distrust:** A raw churn probability alone rarely tells a CSM *why* an account is struggling or *what action* to take next.

## 2. Proposed Solution

The **Customer Health Predictor for SaaS** unifies predictive modeling, transparent health scoring, and rule-based retention playbooks into one interactive workflow:

1. **Upload & Validate:** Ingest any SaaS customer usage CSV (no `churn` column required) with automatic schema, dtype, duplicate, and domain checks.
2. **Predict Churn Probability:** Apply a leakage-free Scikit-learn `Pipeline` (`artifacts/churn_model.joblib`) to estimate churn probability in `[0, 1]`.
3. **Compute Customer Health Score (0–100):** Combine churn probability (`30%` weight) with six direct engagement, usage-trend, support, and billing sub-scores (`70%` weight) so stakeholders see *both* ML risk and concrete operational health.
4. **Classify Risk Tiers:** Segment accounts into **Healthy (`70–100`)**, **At Risk (`40–69`)**, and **Critical (`0–39`)** using configurable thresholds.
5. **Recommend Retention Actions:** Trigger deduplicated, prioritized playbooks with explicit risk signals, owner teams, and human-readable rationales.
6. **Explore & Export:** Inspect portfolio KPIs, drill into individual accounts, review saved model evaluation metrics, evaluate team workload, and download filtered predictions as CSV.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Uploaded Customer CSV<br/>(no churn column)"] --> B["Upload Validator<br/>src/prediction/upload_validator.py"]
    B --> C["Saved ML Pipeline<br/>artifacts/churn_model.joblib<br/>(Feature Eng + ColumnTransformer + LogisticRegression)"]
    C --> D["Health Scoring Engine<br/>src/health/health_score.py<br/>& risk_classifier.py"]
    D --> E["Retention Rule Engine<br/>src/recommendations/rule_engine.py"]
    E --> F["PredictionService<br/>src/prediction/prediction_service.py"]
    F --> G["Streamlit + Plotly Dashboard<br/>app.py & dashboard/"]
```

### Final Project Structure

```text
customer-health-predictor/
├── app.py                              # Streamlit dashboard entry point
├── pyproject.toml                      # Pytest & Ruff configuration
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Streamlit theme & headless server settings
├── config/
│   └── settings.yaml                   # Declarative app settings & schema
├── docs/
│   └── demo_guide.md                   # Portfolio walkthrough & deployment checklist
├── src/
│   ├── config.py                       # Central pathlib paths, thresholds, and schema
│   ├── data/
│   │   ├── generate_dataset.py         # Synthetic 5,000-customer SaaS generator
│   │   ├── validate_dataset.py         # Schema, dtype, range & consistency validator
│   │   ├── loader.py                   # Reusable CSV loader
│   │   └── run_eda.py                  # Reproducible EDA & 9-chart generator
│   ├── preprocessing/
│   │   ├── feature_engineering.py      # Stateless SaaSFeatureEngineer transformer
│   │   ├── split_data.py               # Stratified 70/15/15 train/val/test split
│   │   └── preprocessor.py             # Scikit-learn Pipeline & ColumnTransformer
│   ├── models/
│   │   ├── model_comparison.py         # CV tuning for Logistic Regression, RF, XGBoost
│   │   ├── model_selection.py          # Validation-only ROC-AUC model selection
│   │   ├── registry.py                 # Joblib artifact save/load utilities
│   │   └── train.py                    # End-to-end training & held-out test CLI
│   ├── evaluation/
│   │   ├── metrics.py                  # ROC-AUC, Precision, Recall, F1, Confusion Matrix
│   │   ├── explainability.py           # Linear/Tree SHAP + Permutation Importance
│   │   ├── evaluate_model.py           # Calibration, FP/FN error analysis & plots
│   │   └── action_evaluation.py        # 4-dimension recommendation rubric & agreement
│   ├── health/
│   │   ├── health_score.py             # Configurable 7-component 0-100 health engine
│   │   └── risk_classifier.py          # Healthy / At Risk / Critical classifier
│   ├── recommendations/
│   │   ├── action_catalog.py           # Playbook catalog & structured output schemas
│   │   ├── rule_engine.py              # Configurable multi-signal rule engine
│   │   └── recommendation_service.py   # Single & batch recommendation orchestration
│   ├── prediction/
│   │   ├── upload_validator.py         # Upload schema, dtype & leakage validator
│   │   └── prediction_service.py       # End-to-end inference orchestration service
│   └── utils/
│       ├── logger.py                   # Central logging setup
│       └── io.py                       # JSON & pathlib directory helpers
├── dashboard/
│   ├── components/                     # Reusable CSS styles, KPI cards, Plotly charts
│   └── pages/                          # 7 modular Streamlit page renderers
├── data/
│   ├── raw/synthetic_customers.csv     # 5,000-customer synthetic dataset
│   ├── processed/                      # Leakage-free train/val/test splits & metadata
│   └── sample/
│       ├── sample_customers.csv        # 100-customer demo upload CSV (no churn column)
│       └── action_rubric.csv           # 40-recommendation multi-reviewer evaluation CSV
├── artifacts/
│   ├── churn_model.joblib              # Persisted end-to-end Scikit-learn Pipeline
│   └── preprocessor.joblib             # Persisted preprocessing Pipeline
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
├── reports/
│   ├── eda_summary.md
│   ├── feature_definitions.md
│   ├── model_comparison.md
│   ├── model_metrics.json
│   ├── model_evaluation.md
│   ├── action_usefulness_report.md
│   └── figures/                        # Generated EDA, evaluation & rubric plots
└── tests/                              # 69 Pytest unit & integration tests
```

---

## 4. Technologies Used

- **Core Python & Data:** Python 3.12, Pandas, NumPy, `pathlib`, standard `logging`
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `StratifiedKFold`, `LogisticRegression`, `RandomForestClassifier`), XGBoost, Joblib
- **Visualization & Dashboard:** Streamlit, Plotly, Matplotlib, Seaborn
- **Testing & Code Quality:** Pytest (`69` passing tests), Ruff (`0` lint errors)

---

## 5. Dataset Generation

`src/data/generate_dataset.py` generates **5,000 synthetic SaaS customers** (`seed=42`) across 13 observable columns (`customer_id`, `tenure_months`, `monthly_logins`, `active_days`, `feature_adoption`, `avg_session_minutes`, `support_tickets_30d`, `payment_failures_90d`, `days_since_last_login`, `plan_type`, `monthly_revenue`, `usage_change_pct`, `churn`):

- **Probabilistic churn labels:** Generated via a logistic sigmoid over observable behavioral/billing features plus Gaussian noise (`17.88%` overall churn rate; `28.28%` Starter, `11.21%` Pro, `4.44%` Enterprise).
- **Strict logical consistency:** Enforces `monthly_logins >= active_days`, `avg_session_minutes == 0` iff `monthly_logins == 0`, and `days_since_last_login` bounded by `30 - active_days` for active accounts and `>= 30` for dormant accounts.
- **No leakage:** `customer_id` is excluded from churn generation and modeling; no hidden generation variables are saved to CSV.

---

## 6. Machine Learning Methodology & Evaluation Metrics

1. **Leakage-Free Preprocessing (`src/preprocessing/`):** Stratified 70% (`3,500`) / 15% (`750`) / 15% (`750`) split performed *before* fitting. `SaaSFeatureEngineer` adds 9 row-wise engagement, friction, dormancy, and log-stabilized features (`22` total transformed features). Median/most-frequent imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` are nested inside each model's CV `Pipeline`.
2. **Model Tuning & Selection (`src/models/`):** Tuned Logistic Regression, Random Forest, and XGBoost with 5-fold Stratified CV (`scoring="roc_auc"`), including class-imbalance weighting options in the grid. Selected the winning model strictly on **Validation ROC-AUC** (`Logistic Regression`: `0.9198` vs. `XGBoost`: `0.9162` vs. `Random Forest`: `0.9093`).
3. **Held-Out Test Performance (`Logistic Regression`, evaluated once after selection, `n = 750`):**
   - **ROC-AUC:** `0.9143` | **PR-AUC:** `0.7377`
   - **Calibration:** Brier Score `0.0842`, Expected Calibration Error (ECE) `0.0208`
   - **Default Threshold (`0.50`):** Precision `0.7529`, Recall `0.4776`, F1 `0.5845` (`TN=595, FP=21, FN=70, TP=64`)
   - **Retention Threshold (`0.30`):** Precision `0.5839`, Recall `0.6493`, F1 `0.6148` (`TN=554, FP=62, FN=47, TP=87`)
4. **Explainability (`src/evaluation/explainability.py`):** Global Mean `|SHAP|` and ROC-AUC permutation importance highlight `usage_change_pct`, `engagement_index`, `feature_adoption`, `monthly_logins`, `friction_score`, and `payment_failures_90d` as top predictive associations (non-causal).

---

## 7. Customer Health Scoring Engine

`src/health/health_score.py` computes an independent **0–100 health score** (distinct from `(1 - churn_probability) × 100`) using configurable weights summing to `1.0`:

- Retention Confidence (`1 - churn_probability`): `30%`
- Login Activity (`monthly_logins`): `15%`
- Active Days (`active_days`): `15%`
- Feature Adoption (`feature_adoption`): `15%`
- Usage Trend (`usage_change_pct`): `10%`
- Support Health (`support_tickets_30d`): `7.5%`
- Billing Health (`payment_failures_90d`): `7.5%`

Accounts are classified via configurable `RiskThresholds` (`src/health/risk_classifier.py`):
- **Healthy:** `70–100`
- **At Risk:** `40–69`
- **Critical:** `0–39`

---

## 8. Retention Recommendation Engine & Action Evaluation

`src/recommendations/` implements a transparent, configurable rule engine covering 6 core retention playbooks (`Personalized Re-Engagement Campaign`, `Onboarding & Product Training`, `Customer Success Follow-Up`, `Billing Assistance & Payment Recovery`, `Account Engagement Review`, `Priority Customer Success Intervention`) plus a healthy baseline. Recommendations are deduplicated, sorted by priority (`Critical` → `High` → `Medium` → `Low`), and paired with exact risk signals and rationales.

`src/evaluation/action_evaluation.py` evaluates 40 generated recommendations across 4 rubric dimensions (`1–5` each, `/20` total) with two independent reviewers (`data/sample/action_rubric.csv`):
- **Mean Usefulness Score:** `16.29 / 20` (`81.4%`) across Relevance (`4.26`), Feasibility (`4.10`), Business Impact (`4.10`), and Specificity (`3.83`).
- **Distinction:** Rubric scores measure subjective operational usefulness, *not* empirically measured churn reduction.

---

## 9. Setup & Launch Instructions

### Local Setup (Windows PowerShell)

```powershell
# 1. Navigate into the project directory
cd customer-health-predictor

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

### Launch the Interactive Dashboard

```powershell
streamlit run app.py
```

### Reproduce the Full ML & Evaluation Pipeline

```powershell
python -m src.data.generate_dataset      # Generate 5,000 synthetic customers
python -m src.data.validate_dataset      # Validate dataset & generate charts
python -m src.data.run_eda               # Generate all 9 EDA figures
python -m src.preprocessing.preprocessor # Create stratified splits & preprocessor.joblib
python -m src.models.train               # Tune, select & save churn_model.joblib
python -m src.evaluation.evaluate_model  # Calibration, error analysis & SHAP report
python -m src.evaluation.action_evaluation # Action-usefulness rubric report
ruff check src dashboard tests app.py    # Code quality check
pytest                                   # Run all 69 unit & integration tests
```

---

## 10. Visual Highlights & Dashboard Screenshots

### Key Analytical Charts (Generated in `reports/figures/`)

- **Validation ROC Comparison:** ![Model Comparison ROC](reports/figures/model_comparison_roc.png)
- **Model Calibration & Probability Distribution:** ![Calibration Curve](reports/figures/eval_calibration_curve.png)
- **Global SHAP & Permutation Importance:** ![Feature Importance](reports/figures/eval_feature_importance.png)

### Interactive Dashboard Screenshot Placeholders

Capture and place live UI screenshots in `docs/screenshots/` after launching `streamlit run app.py`:

- `docs/screenshots/01_overview.png` — *Executive Overview (6 KPIs, risk tier donut, health histogram, watchlist)*
- `docs/screenshots/02_customer_inspector.png` — *Individual Customer Health Inspector (7-component breakdown & recommendations)*
- `docs/screenshots/03_model_performance.png` — *Saved Model Performance & Confusion Matrix*

---

## 11. Limitations & Ethical Considerations

- **Synthetic Data Scope:** All metrics were measured on synthetic SaaS telemetry; real-world deployment requires retraining on historical production data, monitoring concept drift, and re-calibrating thresholds.
- **Correlation vs. Causation:** SHAP values, coefficients, and EDA correlations explain predictive associations inside the model—not causal mechanisms.
- **Unproven Intervention Lift:** Retention recommendations are heuristic playbooks; real churn reduction must be verified via controlled A/B or holdout experiments.
- **Privacy & Fairness:** The pipeline excludes `customer_id` from modeling, stores no PII or secrets, and uses behavioral usage/billing signals rather than demographic attributes. In production, access controls, data minimization, and regular bias audits across customer segments should be enforced.

---

## 12. Streamlit Community Cloud Deployment

See [`docs/demo_guide.md`](docs/demo_guide.md) for the step-by-step demonstration script and deployment checklist:
- **Repository Root:** `customer-health-predictor/`
- **Main File Path:** `app.py`
- **Python Version:** `3.12`
- **Dependencies:** `requirements.txt` (all standard PyPI wheels; zero OS-specific packages)
- **Secrets:** None required (`.streamlit/secrets.toml` and `.env` are gitignored)

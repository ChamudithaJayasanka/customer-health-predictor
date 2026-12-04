# Project Demonstration & Streamlit Cloud Deployment Guide

## 1. 5-Minute Portfolio Demo Walkthrough

1. **Start the App (`streamlit run app.py`):**
   - The app opens on **Overview** pre-loaded with `data/sample/sample_customers.csv` (100 SaaS accounts without a `churn` column).
   - Highlight the 6 executive KPIs (`Total Customers`, `Healthy`, `At Risk`, `Critical`, `Avg Health Score`, `Avg Churn Prob`), risk tier donut chart, health distribution histogram with `40` and `70` cutoffs, and the top-10 priority watchlist.
2. **Upload Customer Data:**
   - Show the required CSV schema (explicitly noting that `churn` is not required and is stripped if present to prevent leakage).
   - Demonstrate live validation by uploading `data/sample/sample_customers.csv` (or click **Load Full Synthetic Dataset (5,000)** to showcase fast batch scoring).
3. **Churn Predictions:**
   - Filter by `Critical` + `Starter` plan and adjust the minimum churn probability slider.
   - Click **Download Filtered Predictions (CSV)** to show clean CSV export.
4. **Customer Health & Account Inspector:**
   - Point out the scatter plot showing why the multi-factor **Health Score (0–100)** is distinct from raw **ML Churn Probability**.
   - Select a low-health `customer_id` to inspect its 7-component health breakdown bar chart, raw telemetry, triggered risk factors, and prioritized retention action cards.
5. **Retention Recommendations & Action Evaluation:**
   - Show prioritized playbooks with owner teams and rationales.
   - Open **Action Evaluation** to demonstrate MRR-at-risk exposure, team workload distribution, and the interactive hypothetical retention save-rate simulator (emphasizing that assumed save rates are planning scenarios, not causal proof).
6. **Model Performance:**
   - Show the saved held-out test metrics (`ROC-AUC = 0.9143`, confusion matrix, 3-model validation comparison, and top feature drivers), emphasizing leakage-free CV and synthetic-data disclaimers.

---

## 2. Streamlit Community Cloud Deployment Checklist

| Check | Status | Details |
| --- | --- | --- |
| `requirements.txt` | Ready | Clean PyPI packages (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `joblib`, `streamlit`, `plotly`, `matplotlib`, `seaborn`, `pytest`, `ruff`). |
| Relative paths (`pathlib`) | Ready | All paths resolved dynamically from `PROJECT_ROOT` in `src/config.py`; zero hardcoded local paths. |
| Model artifact loading | Ready | `artifacts/churn_model.joblib` (~6.3 KB) tracked in repo; cached via `@st.cache_resource` with graceful `FileNotFoundError` UI handling in `app.py`. |
| Data file handling | Ready | Default demo uses `data/sample/sample_customers.csv`; uploaded files are validated in memory via `load_and_validate_upload()`. |
| Secrets management | Ready | Zero API keys or credentials required; `.env` and `.streamlit/secrets.toml` are excluded in `.gitignore`. |
| Startup command | Ready | `streamlit run app.py` (set Main file path to `app.py` in Streamlit Community Cloud). |
| Application error handling | Ready | Invalid CSV schemas, bad data types, empty files, duplicate IDs, and missing artifacts surface clean `st.error` messages instead of tracebacks. |
| Code quality & tests | Ready | `ruff check src dashboard tests app.py` passes with 0 errors; `pytest` passes 69/69 tests. |

### Steps to Deploy on Streamlit Community Cloud

1. Push `customer-health-predictor/` to a public or private GitHub repository (verify `.venv/` is gitignored and `artifacts/churn_model.joblib`, `data/sample/sample_customers.csv`, and `reports/model_metrics.json` are committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch (`main`), and set **Main file path** to `app.py`.
4. Under **Advanced settings**, select **Python 3.12**.
5. Click **Deploy!** — Streamlit Cloud installs `requirements.txt` and launches `app.py` automatically.

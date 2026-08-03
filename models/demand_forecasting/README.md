# Demand Forecasting – ML Member Contribution
This folder contains the standalone demand‑forecasting work delivered by the ML team member.

- **Model:** XGBoost Regressor
- **Input:** `gold.daily_sales_by_category`
- **Output:** 12‑week recursive forecast per product category
- **Files:**
  - `feature_engineering.py` – feature engineering pipeline
  - `app.py` – standalone Streamlit dashboard
  - `trial_dashboard.py` – Kaggle launcher script
- **Note:** The trained model (`xgboost.pkl`) is stored on the cluster at `~/retail-intelligence-platform/data/`.

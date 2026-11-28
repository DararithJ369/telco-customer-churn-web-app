# Telco Customer Churn Prediction

An end-to-end machine learning system and interactive Streamlit dashboard for predicting telecom customer churn, explaining individual risk drivers, and recommending targeted retention actions.

## Project Structure

```text
tele_customer_churn/
├── app.py                                      # Streamlit prediction & analytics dashboard
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv    # IBM Telco Customer Churn dataset (7,043 rows)
├── models/
│   └── artifacts/
│       ├── churn_pipeline.joblib               # Unified sklearn Pipeline (features -> preprocessing -> model)
│       └── model_metadata.joblib               # Held-out test metrics and feature metadata
├── notebooks/
│   ├── eda_customer_churn.ipynb                # Exploratory Data Analysis & data quality audit
│   └── preprocessing_and_training.ipynb        # Leak-free pipeline, CV comparison, & evaluation
├── src/
│   └── features.py                             # Shared feature engineering transformer (train & serve)
├── tests/
│   └── test_pipeline.py                        # Unit & regression tests for feature engineering and inference
├── feedback_log.csv                            # Persisted user feedback from the dashboard
├── pyproject.toml                              # Project metadata & dependencies (uv)
└── requirements.txt                            # Pip-compatible dependency list
```

## Model Performance (Held-Out Test Set, `n = 1,409`)

Evaluated using a stratified 80/20 split with 5-fold Stratified Cross-Validation and zero data leakage:

| Model | ROC-AUC | Recall (Churn) | F1 (Churn) | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** *(Production)* | **84.14%** | **78.88%** | **60.95%** | **73.17%** |
| Random Forest (Balanced) | 84.30% | 78.07% | 63.14% | 75.80% |
| HistGradientBoosting (Balanced) | 84.00% | 78.61% | 62.75% | 75.23% |
| Logistic Regression (SMOTE) | 83.91% | 78.07% | 61.47% | 74.02% |
| Naive Baseline (Majority) | 50.00% | 0.00% | 0.00% | 73.46% |

> **Why Logistic Regression (Balanced)?** It matches tree-based ensembles within 95% bootstrap confidence intervals while providing transparent log-odds coefficients for customer-level risk explanations in the dashboard.

## Key Findings & Insights

### 1. Exploratory Data & Cohort Findings

- **Class Imbalance & Data Quality (`7,043` customers, `26.54%` churn rate):** Nearly three-quarters (`73.46%`) of customers stayed while `1,869` (`26.54%`) churned. Because of this imbalance, accuracy alone is misleading (a naive majority-class baseline scores `73.46%` accuracy with `0%` recall), so evaluation prioritizes ROC-AUC and Churn Recall. Additionally, `11` rows had blank `TotalCharges`, all corresponding to brand-new customers with `tenure = 0`; imputing these deterministically to `0.0` preserves data integrity without leakage.
- **Contract Commitment Is the Strongest Retention Lever:** Month-to-month customers churn at `42.71%`, compared to `11.27%` for one-year contracts and `2.83%` for two-year contracts. *Interpretation:* Customers without a long-term lock-in face zero switching friction, making contract migration the highest-leverage retention intervention.
- **Early-Tenure Vulnerability (`0–12` Months):** Customers in their first 12 months churn at `47.44%`, nearly triple the `17.13%` rate of customers past 12 months. Median tenure is `10` months for churned customers versus `38` months for retained customers. *Interpretation:* Churn risk is front-loaded during onboarding and early service experience; customers who survive their first year become substantially stickier.
- **Fiber Optic Pricing & Experience Gap:** Fiber optic subscribers churn at `41.89%`, more than double DSL subscribers (`18.96%`) and far above customers without internet (`7.40%`). Churned customers also pay a higher median monthly bill (`$79.65` vs. `$64.43`). *Interpretation:* High-tier fiber plans carry higher price sensitivity and potential service-expectation gaps unless paired with support and security value-adds.
- **Support & Security Add-Ons Reduce Churn:** Customers without `TechSupport` churn at `41.64%` versus `15.17%` with it; similarly, customers without `OnlineSecurity` churn at `41.77%` versus `14.61%` with it. *Interpretation:* Value-added protection and support services create switching costs and resolve issues before frustration leads to cancellation.
- **Payment & Billing Friction:** `Electronic check` users show the highest churn across payment methods (`45.29%` vs. `15.24%`–`19.11%` for automatic or mailed methods), and `PaperlessBilling = Yes` churns at `33.57%` vs. `16.33%`. *Interpretation:* Manual electronic check payments require active monthly renewal effort, whereas automatic bank/card payments correlate with passive retention.
- **Low-Impact vs. Demographic Signals:** `gender` (`26.92%` Female vs. `26.16%` Male) and `PhoneService` (`26.71%` Yes vs. `24.93%` No) show negligible churn separation and are excluded from the model, while customers with a `Partner` (`19.66%` vs. `32.96%`) or `Dependents` (`15.45%` vs. `31.28%`) churn significantly less due to household inertia.

### 2. Model Interpretability & Strategic Recommendations

Inspecting the standardized log-odds coefficients of the production Logistic Regression model confirms that the learned decision boundary aligns directly with business reality:

- **Top Positive Churn Drivers (Increase Risk):** `Contract_Month-to-month` (`+0.682`), `InternetService_Fiber optic` (`+0.547`), `PaperlessBilling_Yes` (`+0.342`), `PaymentMethod_Electronic check` (`+0.218`), and `OnlineSecurity_No` (`+0.194`).
- **Top Protective Factors (Reduce Risk):** `Contract_Two year` (`-0.861`), `tenure` (`-0.829`), `InternetService_DSL` (`-0.568`), and `tenure_group_12-24m` (`-0.383`).
- **Recommended Retention Actions:**
  1. Target `Month-to-month` + `Fiber optic` customers in their first `12` months with a step-up discount to a 1-year or 2-year contract.
  2. Bundle `TechSupport` and `OnlineSecurity` into high-bill fiber plans rather than selling them purely as unattached add-ons.
  3. Offer a small bill credit to migrate `Electronic check` customers onto automatic bank-transfer or credit-card autopay.

## Setup

Using `uv` (recommended):

```bash
uv sync
```

Or using `venv` + `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Dashboard

```bash
streamlit run app.py
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

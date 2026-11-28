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
| **Random Forest (Balanced)** *(Production)* | **84.30%** | **78.07%** | **63.14%** | **75.80%** |
| Logistic Regression (Balanced) | 84.14% | 78.88% | 60.95% | 73.17% |
| HistGradientBoosting (Balanced) | 84.00% | 78.61% | 62.75% | 75.23% |
| Logistic Regression (SMOTE) | 83.91% | 78.07% | 61.47% | 74.02% |
| Naive Baseline (Majority) | 50.00% | 0.00% | 0.00% | 73.46% |

> **Why Random Forest (Balanced)?** It leads all evaluated models on **ROC-AUC (84.30%)**, **F1 (63.14%)**, and **Accuracy (75.80%)** while maintaining **78.07% recall** on churners, and generalizes cleanly from 5-fold CV (`0.8474 ± 0.0097` ROC-AUC).

## Key Findings & Insights

### 1. Exploratory Data & Cohort Findings

- **Class Imbalance & Data Quality (`7,043` customers, `26.54%` churn rate):** Nearly three-quarters (`73.46%`) of customers stayed while `1,869` (`26.54%`) churned. Because of this imbalance, accuracy alone is misleading (a naive majority-class baseline scores `73.46%` accuracy with `0%` recall), so evaluation prioritizes ROC-AUC and Churn Recall. Additionally, `11` rows had blank `TotalCharges`, all corresponding to brand-new customers with `tenure = 0`; imputing these deterministically to `0.0` preserves data integrity without leakage.
- **Contract Commitment Is the Strongest Retention Lever:** Month-to-month customers churn at `42.71%`, compared to `11.27%` for one-year contracts and `2.83%` for two-year contracts. *Interpretation:* Customers without a long-term lock-in face zero switching friction, making contract migration the highest-leverage retention intervention.
- **Early-Tenure Vulnerability (`0–12` Months):** Customers in their first 12 months churn at `47.44%`, nearly triple the `17.13%` rate of customers past 12 months. Median tenure is `10` months for churned customers versus `38` months for retained customers. *Interpretation:* Churn risk is front-loaded during onboarding and early service experience; customers who survive their first year become substantially stickier.
- **Fiber Optic Pricing & Experience Gap:** Fiber optic subscribers churn at `41.89%`, more than double DSL subscribers (`18.96%`) and far above customers without internet (`7.40%`). Churned customers also pay a higher median monthly bill (`$79.65` vs. `$64.43`). *Interpretation:* High-tier fiber plans carry higher price sensitivity and potential service-expectation gaps unless paired with support and security value-adds.
- **Support & Security Add-Ons Reduce Churn:** Customers without `TechSupport` churn at `41.64%` versus `15.17%` with it; similarly, customers without `OnlineSecurity` churn at `41.77%` versus `14.61%` with it. *Interpretation:* Value-added protection and support services create switching costs and resolve issues before frustration leads to cancellation.
- **Payment & Billing Friction:** `Electronic check` users show the highest churn across payment methods (`45.29%` vs. `15.24%`–`19.11%` for automatic or mailed methods), and `PaperlessBilling = Yes` churns at `33.57%` vs. `16.33%`. *Interpretation:* Manual electronic check payments require active monthly renewal effort, whereas automatic bank/card payments correlate with passive retention.
- **Low-Impact vs. Demographic Signals:** `gender` (`26.92%` Female vs. `26.16%` Male) and `PhoneService` (`26.71%` Yes vs. `24.93%` No) show negligible churn separation and are excluded from the model, while customers with a `Partner` (`19.66%` vs. `32.96%`) or `Dependents` (`15.45%` vs. `31.28%`) churn significantly less due to household inertia.

### 2. Visual Analysis & Chart Interpretations

#### Target Class Distribution

![Customer Churn Distribution](docs/images/eda_churn_distribution.png)

*Interpretation:* Of the `7,043` customers, `5,174` (`73.5%`) stayed and `1,869` (`26.5%`) churned. Because of this roughly 3:1 class imbalance, a naive majority-class model achieves `73.5%` accuracy while catching `0%` of churners. This motivates stratified splitting, `class_weight="balanced"`, and evaluating with ROC-AUC and Churn Recall rather than accuracy alone.

#### Numerical Feature Distributions

![Numerical Distributions by Churn](docs/images/eda_numerical_distributions.png)

*Interpretation:*
- **Tenure:** Churn is heavily front-loaded in the first `0–12` months (median `10` months for churned customers vs. `38` months for retained customers). Once a customer passes the first year, retention stabilizes markedly.
- **MonthlyCharges:** Churned customers skew toward higher monthly bills (median `$79.65` vs. `$64.43`), reflecting price sensitivity on premium plans.
- **TotalCharges:** Strongly right-skewed because it is roughly `tenure * MonthlyCharges`; churned customers show lower cumulative spend simply because they leave earlier.

#### Numeric Feature Correlations

![Correlation Matrix](docs/images/eda_correlation_matrix.png)

*Interpretation:* `tenure` and `TotalCharges` are strongly correlated (`r = 0.83`), creating multicollinearity if both are used raw. `tenure` has the strongest negative correlation with churn (`r = -0.35`), while `MonthlyCharges` (`r = 0.19`) and `SeniorCitizen` (`r = 0.15`) correlate positively with churn. Engineering `avg_monthly_spend` and `charge_ratio` captures billing behavior without raw `TotalCharges` redundancy.

#### Churn Rates by Categorical Drivers

![Categorical Churn Rates](docs/images/eda_categorical_churn_rates.png)

*Interpretation:*
- **Contract Type:** `Month-to-month` (`42.7%`) churns at nearly 4x the rate of `One year` (`11.3%`) and 15x the rate of `Two year` (`2.8%`).
- **Internet Service:** `Fiber optic` (`41.9%`) churns at more than double `DSL` (`19.0%`).
- **Support & Security:** Customers lacking `TechSupport` (`41.6%`) or `OnlineSecurity` (`41.8%`) churn nearly 3x as often as subscribers with those add-ons (`15.2%` and `14.6%`).
- **Payment & Billing:** `Electronic check` (`45.3%`) and `PaperlessBilling = Yes` (`33.6%`) carry substantially higher churn than automatic payment methods (`15.2%–16.7%`).

#### Model ROC, Precision-Recall, and Calibration Curves

![ROC, PR, and Calibration Curves](docs/images/model_roc_pr_calibration.png)

*Interpretation:*
- **ROC & PR Curves:** All trained models cleanly outperform the random baseline (`AUC = 0.50`) and base-rate PR line (`0.265`), with **Random Forest (Balanced)** achieving `0.8430` ROC-AUC and `0.6469` PR-AUC on the held-out test set.
- **Calibration Curve:** Because `class_weight="balanced"` and `SMOTE` up-weight the minority churn class during training, all balanced models sit below the diagonal calibration line (outputting higher probabilities than the true empirical churn rate). In practice, this means a `0.50` threshold acts as an aggressive early-warning trigger (`78.07%` recall), and threshold tuning can be used if fewer false positives are desired.

#### Confusion Matrix & Random Forest Feature Importance

![Confusion Matrix and Feature Importance](docs/images/model_rf_confusion_and_importance.png)

*Interpretation:*
- **Confusion Matrix (`n = 1,409`):** Random Forest (Balanced) correctly identifies `292` of `374` churners (`78.07%` recall) and `776` of `1,035` retained customers (`74.98%` specificity), yielding the highest overall F1 (`63.14%`) and accuracy (`75.80%`).
- **Top Gini Feature Importances:** Tree splits rely most heavily on `Contract_Month-to-month` (`0.1623`), `tenure` (`0.1131`), `OnlineSecurity_No` (`0.0672`), `Contract_Two year` (`0.0650`), `TechSupport_No` (`0.0587`), `tenure_group_0-12m` (`0.0530`), `InternetService_Fiber optic` (`0.0520`), `avg_monthly_spend` (`0.0491`), `MonthlyCharges` (`0.0473`), and `PaymentMethod_Electronic check` (`0.0352`).

### 3. Strategic Recommendations

- Target `Month-to-month` + `Fiber optic` customers in their first `12` months with a step-up discount to a 1-year or 2-year contract.
- Bundle `TechSupport` and `OnlineSecurity` into high-bill fiber plans rather than selling them purely as unattached add-ons.
- Offer a small bill credit to migrate `Electronic check` customers onto automatic bank-transfer or credit-card autopay.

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

"""Shared feature engineering and preprocessing utilities for Telco Customer Churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "avg_monthly_spend",
    "charge_ratio",
    "num_addons",
]

CATEGORICAL_FEATURES = [
    "Partner",
    "Dependents",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]

RAW_INPUT_COLUMNS = [
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free, deterministic domain features from raw Telco customer records.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer records containing Telco churn schema columns.

    Returns
    -------
    pd.DataFrame
        Transformed DataFrame with engineered features and selected columns.
    """
    out = df.copy()

    # Coerce TotalCharges (dataset encodes tenure==0 as whitespace " ")
    total_charges = pd.to_numeric(out["TotalCharges"], errors="coerce")
    tenure = pd.to_numeric(out["tenure"], errors="coerce").fillna(0.0)
    monthly_charges = pd.to_numeric(out["MonthlyCharges"], errors="coerce").fillna(0.0)

    # Deterministic imputation: new customers (tenure==0) have $0 total charges;
    # otherwise fall back to tenure * monthly_charges.
    total_charges = total_charges.fillna(tenure * monthly_charges)

    # Normalize SeniorCitizen to 0/1 integer
    if out["SeniorCitizen"].dtype == object:
        out["SeniorCitizen"] = (
            out["SeniorCitizen"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0}).fillna(0)
        )
    out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    out["tenure"] = tenure
    out["MonthlyCharges"] = monthly_charges

    # Avoid 1e-5 division explosion when tenure == 0
    avg_spend = np.where(tenure > 0, total_charges / tenure, monthly_charges)
    out["avg_monthly_spend"] = avg_spend
    out["charge_ratio"] = np.where(avg_spend > 0, monthly_charges / avg_spend, 1.0)

    # Tenure lifecycle stage
    out["tenure_group"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, np.inf],
        labels=["0-12m", "12-24m", "24-48m", "48+m"],
    ).astype(str)

    # Count active internet add-on services
    out["num_addons"] = sum((out[col].astype(str).str.strip() == "Yes").astype(int) for col in ADDON_COLS)

    selected_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return out[selected_cols]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer wrapping `engineer_features`."""

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        return engineer_features(X)

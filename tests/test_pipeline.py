"""Unit and regression tests for feature engineering and the saved churn pipeline."""

import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS, engineer_features


def _sample_customer(**overrides) -> dict:
    base = {
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 1020.0,
    }
    base.update(overrides)
    return base


class TestChurnPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = joblib.load(PROJECT_ROOT / "models" / "artifacts" / "churn_pipeline.joblib")
        cls.metadata = joblib.load(PROJECT_ROOT / "models" / "artifacts" / "model_metadata.joblib")

    def test_engineer_features_handles_zero_tenure_and_blank_total_charges(self):
        df = pd.DataFrame([
            _sample_customer(tenure=0, MonthlyCharges=50.0, TotalCharges=" "),
            _sample_customer(tenure=24, MonthlyCharges=70.0, TotalCharges="1680.0"),
        ])
        out = engineer_features(df)
        self.assertEqual(list(out.columns), NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        self.assertFalse(out.isna().any().any())
        self.assertAlmostEqual(out.loc[0, "avg_monthly_spend"], 50.0)
        self.assertEqual(out.loc[0, "tenure_group"], "0-12m")
        self.assertEqual(out.loc[1, "num_addons"], 2)

    def test_single_row_inference_respects_categorical_features(self):
        """Regression test: single-row inference must not zero out one-hot categories."""
        high_risk = pd.DataFrame([_sample_customer(
            tenure=2,
            Contract="Month-to-month",
            InternetService="Fiber optic",
            TechSupport="No",
            OnlineSecurity="No",
            PaymentMethod="Electronic check",
            MonthlyCharges=95.0,
            TotalCharges=190.0,
        )])
        low_risk = pd.DataFrame([_sample_customer(
            tenure=60,
            Contract="Two year",
            InternetService="DSL",
            TechSupport="Yes",
            OnlineSecurity="Yes",
            PaymentMethod="Bank transfer (automatic)",
            MonthlyCharges=45.0,
            TotalCharges=2700.0,
        )])

        p_high = float(self.pipeline.predict_proba(high_risk[RAW_INPUT_COLUMNS])[0][1])
        p_low = float(self.pipeline.predict_proba(low_risk[RAW_INPUT_COLUMNS])[0][1])

        self.assertGreater(p_high, 0.70)
        self.assertLess(p_low, 0.25)
        self.assertGreater(p_high, p_low)

    def test_metadata_contains_valid_metrics(self):
        self.assertEqual(self.metadata["model_name"], "Random Forest (Balanced)")
        metrics = self.metadata["metrics"]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            self.assertIn(key, metrics)
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)
        self.assertGreaterEqual(len(self.metadata.get("model_comparison", [])), 4)

    def test_no_internet_service_addon_count_is_zero(self):
        df = pd.DataFrame([_sample_customer(
            InternetService="No",
            OnlineSecurity="No internet service",
            OnlineBackup="No internet service",
            DeviceProtection="No internet service",
            TechSupport="No internet service",
            StreamingTV="No internet service",
            StreamingMovies="No internet service",
            MonthlyCharges=20.0,
            TotalCharges=240.0,
        )])
        out = engineer_features(df)
        self.assertEqual(out.loc[0, "num_addons"], 0)
        prob = float(self.pipeline.predict_proba(df[RAW_INPUT_COLUMNS])[0][1])
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)


if __name__ == "__main__":
    unittest.main()

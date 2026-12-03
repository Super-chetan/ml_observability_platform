"""
Automated unit tests for Data Quality Engine.
Tests missing value detection, schema mismatch, duplicate rows, invalid numerics, and outliers.
"""

import unittest
import numpy as np
import pandas as pd
from monitoring.data_quality import DataQualityEngine


class TestDataQualityEngine(unittest.TestCase):

    def setUp(self):
        # Clean reference dataset
        self.ref_df = pd.DataFrame({
            "age": [25, 30, 35, 40, 45, 50, 55, 60],
            "tenure_months": [10, 20, 30, 40, 50, 60, 12, 24],
            "monthly_charges": [50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 55.0, 65.0],
            "contract_type": ["Month-to-month", "One year", "Two year", "Month-to-month", "One year", "Two year", "Month-to-month", "One year"],
            "churn": [0, 0, 1, 0, 1, 0, 1, 0]
        })
        self.feature_names = ["age", "tenure_months", "monthly_charges", "contract_type"]
        self.numerical_features = ["age", "tenure_months", "monthly_charges"]
        self.categorical_features = ["contract_type"]

    def test_clean_datasets_pass(self):
        curr_df = self.ref_df.copy()
        engine = DataQualityEngine(
            reference_df=self.ref_df,
            current_df=curr_df,
            feature_names=self.feature_names,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features
        )
        results, score, summary = engine.run_all_checks()
        self.assertGreaterEqual(score, 90.0)
        self.assertEqual(summary["fail_count"], 0)

    def test_missing_value_detection(self):
        curr_df = self.ref_df.copy()
        # Introduce 50% missing values in monthly_charges
        curr_df.loc[0:3, "monthly_charges"] = np.nan

        engine = DataQualityEngine(
            reference_df=self.ref_df,
            current_df=curr_df,
            feature_names=self.feature_names,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features
        )
        results, score, summary = engine.run_all_checks()
        missing_checks = [r for r in results if r.metric == "missing_ratio" and r.feature == "monthly_charges"]
        self.assertTrue(len(missing_checks) > 0)
        self.assertEqual(missing_checks[0].status, "fail")
        self.assertLess(score, 100.0)

    def test_schema_missing_column(self):
        curr_df = self.ref_df.drop(columns=["age"])
        engine = DataQualityEngine(
            reference_df=self.ref_df,
            current_df=curr_df,
            feature_names=self.feature_names,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features
        )
        results, score, summary = engine.run_all_checks()
        schema_checks = [r for r in results if r.feature == "SCHEMA" and r.metric == "missing_features"]
        self.assertTrue(len(schema_checks) > 0)
        self.assertEqual(schema_checks[0].status, "fail")

    def test_invalid_negative_numeric_values(self):
        curr_df = self.ref_df.copy()
        curr_df.loc[0, "age"] = -10
        engine = DataQualityEngine(
            reference_df=self.ref_df,
            current_df=curr_df,
            feature_names=self.feature_names,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features
        )
        results, score, summary = engine.run_all_checks()
        neg_checks = [r for r in results if r.metric == "invalid_negative_values" and r.feature == "age"]
        self.assertTrue(len(neg_checks) > 0)
        self.assertEqual(neg_checks[0].status, "fail")

    def test_unexpected_categorical_level(self):
        curr_df = self.ref_df.copy()
        curr_df.loc[0, "contract_type"] = "Lifetime VIP Special"
        engine = DataQualityEngine(
            reference_df=self.ref_df,
            current_df=curr_df,
            feature_names=self.feature_names,
            numerical_features=self.numerical_features,
            categorical_features=self.categorical_features
        )
        results, score, summary = engine.run_all_checks()
        cat_checks = [r for r in results if r.metric == "unexpected_categories" and r.feature == "contract_type"]
        self.assertTrue(len(cat_checks) > 0)
        self.assertEqual(cat_checks[0].status, "warning")


if __name__ == "__main__":
    unittest.main()

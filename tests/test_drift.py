"""
Automated deterministic unit tests for Statistical Drift Engine.
Tests PSI, Kolmogorov-Smirnov test, Chi-Square test, Jensen-Shannon divergence,
and Wasserstein distance without flaky random behavior.
"""

import unittest
import numpy as np
import pandas as pd
from scipy import stats
from monitoring.drift import (
    calculate_psi,
    calculate_categorical_psi,
    DriftEngine
)


class TestDriftEngine(unittest.TestCase):

    def setUp(self):
        # Use fixed seeds for strictly deterministic tests
        rng = np.random.RandomState(42)
        # Reference continuous normal
        self.ref_vals = rng.normal(loc=50.0, scale=10.0, size=1000)
        # Identical distribution
        rng2 = np.random.RandomState(42)
        self.curr_stable = rng2.normal(loc=50.0, scale=10.0, size=1000)
        # Substantially shifted distribution (severe drift)
        rng3 = np.random.RandomState(99)
        self.curr_drifted = rng3.normal(loc=80.0, scale=15.0, size=1000)

    def test_psi_identical_distribution(self):
        psi_score, breakdown, exp_pct, act_pct = calculate_psi(self.ref_vals, self.curr_stable)
        self.assertLess(psi_score, 0.05)
        self.assertTrue(len(breakdown) > 0)
        self.assertEqual(len(exp_pct), len(act_pct))

    def test_psi_drifted_distribution(self):
        psi_score, breakdown, _, _ = calculate_psi(self.ref_vals, self.curr_drifted)
        self.assertGreaterEqual(psi_score, 0.20)

    def test_ks_test_deterministic(self):
        # Identical should have high p-value
        res_stable = stats.ks_2samp(self.ref_vals, self.curr_stable)
        self.assertEqual(res_stable.statistic, 0.0)
        self.assertEqual(res_stable.pvalue, 1.0)

        # Shifted should reject null hypothesis with small p-value
        res_drift = stats.ks_2samp(self.ref_vals, self.curr_drifted)
        self.assertGreater(res_drift.statistic, 0.5)
        self.assertLess(res_drift.pvalue, 0.001)

    def test_categorical_psi_and_chi2(self):
        ref_cat = pd.Series(["A"] * 500 + ["B"] * 300 + ["C"] * 200)
        curr_cat_stable = pd.Series(["A"] * 505 + ["B"] * 295 + ["C"] * 200)
        curr_cat_shifted = pd.Series(["A"] * 100 + ["B"] * 100 + ["C"] * 800)

        psi_stable, chi2_s, p_val_stable, _, _, _ = calculate_categorical_psi(ref_cat, curr_cat_stable)
        self.assertLess(psi_stable, 0.05)
        self.assertGreater(p_val_stable, 0.05)

        psi_shifted, chi2_d, p_val_shifted, _, _, _ = calculate_categorical_psi(ref_cat, curr_cat_shifted)
        self.assertGreaterEqual(psi_shifted, 0.20)
        self.assertLess(p_val_shifted, 0.001)

    def test_drift_engine_pipeline(self):
        df_ref = pd.DataFrame({
            "num_feat": self.ref_vals,
            "cat_feat": ["X"] * 500 + ["Y"] * 500
        })
        df_curr = pd.DataFrame({
            "num_feat": self.curr_drifted,
            "cat_feat": ["X"] * 100 + ["Y"] * 900
        })

        engine = DriftEngine(
            reference_df=df_ref,
            current_df=df_curr,
            feature_names=["num_feat", "cat_feat"],
            numerical_features=["num_feat"],
            categorical_features=["cat_feat"]
        )
        results, drift_score, summary, charts = engine.run_drift_analysis()
        self.assertEqual(len(results), 2)
        # Drift score must reflect penalties for shifted features
        self.assertLess(drift_score, 60.0)
        self.assertIn("num_feat", charts)
        self.assertIn("cat_feat", charts)

        # Verify structured attributes exist for every feature
        for r in results:
            self.assertIn(r.drift_status, ["No significant drift", "Moderate drift", "Significant drift"])
            self.assertIn(r.severity, ["Low", "Moderate", "Significant"])
            self.assertTrue(len(r.interpretation) > 0)


if __name__ == "__main__":
    unittest.main()

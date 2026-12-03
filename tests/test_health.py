"""
Automated unit tests for Health Score Engine and Diagnosis Engine.
Tests multi-factor weighting, weight normalization, penalties, thresholds, and root-cause synthesis.
"""

import unittest
from intelligence.health_score import HealthScoreEngine
from intelligence.diagnosis import DiagnosisEngine
from core.schemas import (
    HealthScoreResult,
    QualityCheckResult,
    FeatureDriftResult,
    PredictionDriftResult,
    PerformanceResult,
    ConfidenceResult,
)


class TestHealthScoreEngine(unittest.TestCase):

    def test_optimal_healthy_model(self):
        res = HealthScoreEngine.calculate_health_score(
            quality_score=100.0,
            drift_score=100.0,
            prediction_drift_score=100.0,
            confidence_score=100.0,
            performance_score=100.0
        )
        self.assertEqual(res.overall_score, 100.0)
        self.assertEqual(res.status, "HEALTHY")
        self.assertEqual(len(res.penalties), 0)
        self.assertTrue(len(res.calculation_explanation) > 0)
        self.assertIn("Data Quality", res.component_weights)
        self.assertIn("Feature Drift", res.component_weights)

    def test_unsupervised_weighting(self):
        # In unsupervised mode, performance_score is None, weights renormalize to 100%
        res = HealthScoreEngine.calculate_health_score(
            quality_score=90.0,
            drift_score=90.0,
            prediction_drift_score=90.0,
            confidence_score=90.0,
            performance_score=None
        )
        self.assertAlmostEqual(res.overall_score, 90.0, delta=1.0)
        self.assertEqual(res.status, "HEALTHY")
        self.assertNotIn("Performance", res.component_scores)
        self.assertAlmostEqual(sum(res.component_weights.values()), 100.0, delta=0.5)

    def test_no_probabilities_weighting(self):
        # When model has no predict_proba, confidence is None, weights renormalize
        res = HealthScoreEngine.calculate_health_score(
            quality_score=80.0,
            drift_score=80.0,
            prediction_drift_score=80.0,
            confidence_score=None,
            performance_score=80.0
        )
        self.assertAlmostEqual(res.overall_score, 80.0, delta=1.0)
        self.assertNotIn("Confidence", res.component_scores)
        self.assertAlmostEqual(sum(res.component_weights.values()), 100.0, delta=0.5)

    def test_critical_penalties(self):
        # 2 critical quality failures + 3 severe drift features
        res = HealthScoreEngine.calculate_health_score(
            quality_score=50.0,
            drift_score=40.0,
            prediction_drift_score=50.0,
            confidence_score=60.0,
            performance_score=50.0,
            critical_quality_failures=2,
            severe_drift_features=3
        )
        self.assertLess(res.overall_score, 65.0)
        self.assertEqual(res.status, "CRITICAL")
        self.assertGreaterEqual(len(res.penalties), 2)

    def test_diagnosis_synthesis(self):
        health = HealthScoreEngine.calculate_health_score(
            quality_score=40.0,
            drift_score=70.0,
            prediction_drift_score=85.0,
            confidence_score=80.0,
            performance_score=None,
            critical_quality_failures=1
        )
        q_results = [
            QualityCheckResult(
                feature="monthly_charges",
                metric="missing_ratio",
                reference_value=0.0,
                current_value=0.15,
                severity="critical",
                status="fail",
                message="15% missing"
            )
        ]
        drift_results = [
            FeatureDriftResult(
                feature="monthly_charges",
                feature_type="numerical",
                drift_metric="PSI & KS Test",
                metric_value=0.35,
                p_value=0.001,
                severity="Significant",
                interpretation="Severe drift",
                drift_status="Significant drift",
                psi_score=0.35,
                is_drifted=True,
                drift_level="severe",
                message="Shifted"
            )
        ]
        pred_drift = PredictionDriftResult(
            task_type="classification",
            drift_status="No significant drift",
            severity="Low",
            interpretation="Stable",
            prediction_psi=0.05,
            probability_psi=0.05,
            ks_statistic=0.1,
            ks_p_value=0.2,
            reference_mean=0.3,
            current_mean=0.32,
            is_drifted=False,
            drift_level="none",
            message="Stable"
        )
        conf = ConfidenceResult(
            is_supported=True,
            reference_mean_confidence=0.85,
            current_mean_confidence=0.82,
            confidence_delta=-0.03,
            low_confidence_ratio=0.05,
            mean_entropy=0.3,
            confidence_ks_p_value=0.4,
            is_drifted=False,
            status="pass",
            message="Stable"
        )
        perf = PerformanceResult(task_type="classification", has_ground_truth=False)

        diag = DiagnosisEngine.diagnose(
            health_result=health,
            quality_results=q_results,
            drift_results=drift_results,
            pred_drift_result=pred_drift,
            confidence_result=conf,
            performance_result=perf
        )

        self.assertEqual(diag["primary_driver"], "Data Quality")
        self.assertIn("monthly_charges", diag["culprit_features"])
        self.assertTrue(len(diag["narrative"]) > 0)


if __name__ == "__main__":
    unittest.main()

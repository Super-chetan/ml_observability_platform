"""
Automated deterministic unit tests for Prediction Drift, Performance Monitoring,
Confidence Monitoring, and SQLite Monitoring History persistence.
No random or flaky tests.
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import numpy as np

from monitoring.prediction_monitor import PredictionMonitor
from monitoring.performance import PerformanceEngine
from monitoring.confidence import ConfidenceEngine
from core.database import DatabaseManager
from core.schemas import MonitoringRun, Alert


class TestMonitoringEngines(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_history.db"
        self.db = DatabaseManager(self.db_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ========================================================
    # 1. PREDICTION DRIFT TESTS
    # ========================================================
    def test_classification_prediction_drift_stable(self):
        ref_preds = np.array([0] * 700 + [1] * 300)
        curr_preds = np.array([0] * 695 + [1] * 305)
        ref_probs = np.linspace(0.1, 0.9, 1000)
        curr_probs = np.linspace(0.1, 0.9, 1000)

        pm = PredictionMonitor(
            ref_predictions=ref_preds,
            curr_predictions=curr_preds,
            ref_probabilities=ref_probs,
            curr_probabilities=curr_probs,
            task_type="classification"
        )
        res, score, details = pm.analyze_prediction_drift()
        self.assertEqual(res.drift_status, "No significant drift")
        self.assertEqual(res.severity, "Low")
        self.assertFalse(res.is_drifted)
        self.assertEqual(score, 100.0)
        self.assertIn("0", res.class_distribution)
        self.assertIn("1", res.class_distribution)

    def test_classification_prediction_drift_shifted(self):
        ref_preds = np.array([0] * 700 + [1] * 300)
        curr_preds = np.array([0] * 150 + [1] * 850)
        ref_probs = np.array([0.2] * 700 + [0.8] * 300)
        curr_probs = np.array([0.2] * 150 + [0.9] * 850)

        pm = PredictionMonitor(
            ref_predictions=ref_preds,
            curr_predictions=curr_preds,
            ref_probabilities=ref_probs,
            curr_probabilities=curr_probs,
            task_type="classification"
        )
        res, score, details = pm.analyze_prediction_drift()
        self.assertEqual(res.drift_status, "Significant drift")
        self.assertEqual(res.severity, "Significant")
        self.assertTrue(res.is_drifted)
        self.assertLess(score, 60.0)

    def test_regression_prediction_drift(self):
        ref_preds = np.linspace(10.0, 50.0, 500)
        curr_stable = np.linspace(10.0, 50.0, 500)
        curr_shifted = np.linspace(50.0, 150.0, 500)

        pm_stable = PredictionMonitor(
            ref_predictions=ref_preds,
            curr_predictions=curr_stable,
            task_type="regression"
        )
        res_s, score_s, _ = pm_stable.analyze_prediction_drift()
        self.assertEqual(res_s.drift_status, "No significant drift")
        self.assertEqual(score_s, 100.0)

        pm_shifted = PredictionMonitor(
            ref_predictions=ref_preds,
            curr_predictions=curr_shifted,
            task_type="regression"
        )
        res_d, score_d, _ = pm_shifted.analyze_prediction_drift()
        self.assertEqual(res_d.drift_status, "Significant drift")
        self.assertLess(score_d, 60.0)

    # ========================================================
    # 2. MODEL PERFORMANCE TESTS
    # ========================================================
    def test_classification_performance_supervised(self):
        y_true_ref = np.array([0] * 50 + [1] * 50)
        y_pred_ref = np.array([0] * 45 + [1] * 5 + [0] * 5 + [1] * 45)  # 90% acc
        y_proba_ref = np.array([0.1] * 50 + [0.9] * 50)

        y_true_curr = np.array([0] * 50 + [1] * 50)
        y_pred_curr = np.array([0] * 30 + [1] * 20 + [0] * 20 + [1] * 30)  # 60% acc
        y_proba_curr = np.array([0.3] * 50 + [0.7] * 50)

        engine = PerformanceEngine(
            ref_y_true=y_true_ref,
            ref_y_pred=y_pred_ref,
            curr_y_true=y_true_curr,
            curr_y_pred=y_pred_curr,
            ref_y_proba=y_proba_ref,
            curr_y_proba=y_proba_curr,
            task_type="classification"
        )
        res, score = engine.evaluate_performance()
        self.assertTrue(res.has_ground_truth)
        self.assertEqual(res.reference_metrics["accuracy"], 0.90)
        self.assertEqual(res.current_metrics["accuracy"], 0.60)
        self.assertEqual(res.metric_deltas["accuracy"], -0.30)
        self.assertIn("accuracy", res.metric_pct_changes)
        self.assertIn("accuracy", res.metric_statuses)
        self.assertEqual(res.metric_statuses["accuracy"], "Critically Degraded")
        self.assertIsNotNone(res.confusion_matrix_ref)
        self.assertIsNotNone(res.confusion_matrix_curr)
        self.assertLess(score, 60.0)

    def test_performance_unsupervised_mode(self):
        y_true_ref = np.array([0, 1, 0, 1])
        y_pred_ref = np.array([0, 1, 0, 1])
        y_pred_curr = np.array([0, 1, 0, 1])

        # Current dataset lacks ground truth (None)
        engine = PerformanceEngine(
            ref_y_true=y_true_ref,
            ref_y_pred=y_pred_ref,
            curr_y_true=None,
            curr_y_pred=y_pred_curr,
            task_type="classification"
        )
        res, score = engine.evaluate_performance()
        self.assertFalse(res.has_ground_truth)
        self.assertIsNone(score)
        self.assertEqual(
            res.message,
            "Performance cannot currently be evaluated because ground-truth labels are unavailable."
        )

    def test_regression_performance(self):
        y_true_ref = np.array([10.0, 20.0, 30.0, 40.0])
        y_pred_ref = np.array([10.5, 19.5, 30.2, 39.8])

        y_true_curr = np.array([10.0, 20.0, 30.0, 40.0])
        y_pred_curr = np.array([15.0, 28.0, 18.0, 55.0])

        engine = PerformanceEngine(
            ref_y_true=y_true_ref,
            ref_y_pred=y_pred_ref,
            curr_y_true=y_true_curr,
            curr_y_pred=y_pred_curr,
            task_type="regression"
        )
        res, score = engine.evaluate_performance()
        self.assertTrue(res.has_ground_truth)
        self.assertIn("mae", res.current_metrics)
        self.assertIn("rmse", res.current_metrics)
        self.assertIn("r2", res.current_metrics)
        self.assertGreater(res.current_metrics["mae"], res.reference_metrics["mae"])

    # ========================================================
    # 3. CONFIDENCE MONITORING TESTS
    # ========================================================
    def test_confidence_supported(self):
        ref_conf = np.array([0.95, 0.90, 0.88, 0.92, 0.85] * 20)
        curr_conf_stable = np.array([0.95, 0.90, 0.88, 0.92, 0.85] * 20)

        ce_stable = ConfidenceEngine(
            ref_confidences=ref_conf,
            curr_confidences=curr_conf_stable,
            has_probabilities=True
        )
        res_s, score_s, details_s = ce_stable.evaluate_confidence()
        self.assertTrue(res_s.is_supported)
        self.assertEqual(res_s.status, "pass")
        self.assertAlmostEqual(res_s.current_mean_confidence, 0.89, delta=0.02)
        self.assertIn("confidence_distribution_buckets", details_s)

        # Degraded confidences
        curr_conf_bad = np.array([0.51, 0.53, 0.55, 0.52, 0.58] * 20)
        ce_bad = ConfidenceEngine(
            ref_confidences=ref_conf,
            curr_confidences=curr_conf_bad,
            has_probabilities=True
        )
        res_b, score_b, details_b = ce_bad.evaluate_confidence()
        self.assertEqual(res_b.status, "fail")
        self.assertGreaterEqual(res_b.low_confidence_ratio, 0.90)
        self.assertLess(score_b, 60.0)

    def test_confidence_disabled_gracefully(self):
        ce_disabled = ConfidenceEngine(
            ref_confidences=None,
            curr_confidences=None,
            has_probabilities=False
        )
        res, score, details = ce_disabled.evaluate_confidence()
        self.assertFalse(res.is_supported)
        self.assertIsNone(score)
        self.assertIn("predict_proba", res.unsupported_reason)

    # ========================================================
    # 4. MONITORING HISTORY STORAGE & RETRIEVAL
    # ========================================================
    def test_monitoring_history_storage(self):
        run = MonitoringRun(
            id="run_hist_test_001",
            model_id="model_churn_v1",
            reference_dataset_id="ref_ds_001",
            current_dataset_id="curr_ds_001",
            timestamp="2026-10-10T15:00:00",
            health_score=87.5,
            health_status="HEALTHY",
            quality_score=95.0,
            drift_score=85.0,
            performance_score=88.0,
            confidence_score=92.0,
            details_json={
                "model_metadata": {"name": "Churn Classifier", "version": "1.0"},
                "reference_dataset": {"name": "Baseline", "version": "reference_v1"},
                "current_dataset": {"name": "Production W1", "version": "current_v1"},
                "quality_summary": {"fail_count": 0, "pass_count": 10},
                "drift_summary": {"drifted_features_count": 1, "overall_drift_status": "Moderate drift"},
                "performance": {"has_ground_truth": True, "current_metrics": {"f1": 0.88}},
                "confidence": {"is_supported": True, "current_mean_confidence": 0.91},
                "alert_count": 1
            }
        )
        alert = Alert(
            id="alert_001",
            run_id="run_hist_test_001",
            model_id="model_churn_v1",
            timestamp="2026-10-10T15:00:00",
            severity="WARNING",
            category="DRIFT",
            title="Moderate Drift in Tenure",
            description="Tenure PSI exceeded moderate threshold",
            recommendation="Monitor next batch"
        )

        # Save to SQLite
        success = self.db.save_monitoring_run(run, [alert])
        self.assertTrue(success)

        # Retrieve and verify
        saved_run = self.db.get_monitoring_run("run_hist_test_001")
        self.assertIsNotNone(saved_run)
        self.assertEqual(saved_run.health_score, 87.5)
        self.assertEqual(saved_run.health_status, "HEALTHY")
        self.assertEqual(saved_run.quality_score, 95.0)
        self.assertEqual(saved_run.drift_score, 85.0)
        self.assertEqual(saved_run.performance_score, 88.0)
        self.assertEqual(saved_run.confidence_score, 92.0)

        # Verify JSON details contain required summaries
        details = saved_run.details_json
        self.assertEqual(details["model_metadata"]["version"], "1.0")
        self.assertEqual(details["reference_dataset"]["version"], "reference_v1")
        self.assertEqual(details["current_dataset"]["version"], "current_v1")
        self.assertEqual(details["quality_summary"]["fail_count"], 0)
        self.assertEqual(details["drift_summary"]["drifted_features_count"], 1)
        self.assertEqual(details["alert_count"], 1)

        # Verify alerts retrieval
        alerts = self.db.list_alerts(run_id="run_hist_test_001")
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].category, "DRIFT")


if __name__ == "__main__":
    unittest.main()

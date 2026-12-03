"""
Monitoring Orchestrator: Coordinates end-to-end observability runs,
linking models, data pipelines, statistical engines, explainability, and database persistence.
"""

import uuid
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from config.settings import DATABASE_PATH
from core.database import DatabaseManager
from core.registry import DatasetRegistry, ModelRegistry
from core.schemas import MonitoringRun
from ml.model_loader import ModelLoader
from ml.predictor import Predictor
from monitoring.data_quality import DataQualityEngine
from monitoring.drift import DriftEngine
from monitoring.prediction_monitor import PredictionMonitor
from monitoring.performance import PerformanceEngine
from monitoring.confidence import ConfidenceEngine
from explainability.shap_engine import ShapEngine
from intelligence.health_score import HealthScoreEngine
from intelligence.diagnosis import DiagnosisEngine
from intelligence.recommendations import RecommendationsEngine


class MonitoringOrchestrator:
    """End-to-end execution coordinator for model observability audits."""

    def __init__(self, db: Optional[DatabaseManager] = None):
        self.db = db or DatabaseManager(DATABASE_PATH)
        self.dataset_reg = DatasetRegistry(self.db)
        self.model_reg = ModelRegistry(self.db)

    def execute_audit(
        self,
        model_id: Optional[str] = None,
        reference_dataset_id: Optional[str] = None,
        current_dataset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a comprehensive observability audit across all dimensions and persists the results.
        """
        # 1. Resolve Model
        if model_id:
            model_meta = self.db.get_model(model_id)
        else:
            model_meta = self.db.get_active_model()

        if not model_meta:
            raise ValueError("No active model found in registry. Please register or select an active model.")

        # 2. Resolve Datasets
        if reference_dataset_id:
            ref_meta = self.db.get_dataset(reference_dataset_id)
        else:
            ref_meta = self.db.get_active_dataset("reference")

        if not ref_meta:
            raise ValueError("No active reference dataset found. Please select or upload an active reference baseline.")

        if current_dataset_id:
            curr_meta = self.db.get_dataset(current_dataset_id)
        else:
            curr_meta = self.db.get_active_dataset("current")

        if not curr_meta:
            raise ValueError("No active current dataset found. Please select or upload an active production dataset.")

        # 3. Load Datasets from disk
        ref_df = self.dataset_reg.load_dataset(ref_meta.id)
        curr_df = self.dataset_reg.load_dataset(curr_meta.id)

        # 4. Load Model
        model = ModelLoader.load_model(model_meta.model_file_path)

        # 5. Model Inference on both datasets
        predictor = Predictor(
            model=model,
            feature_names=model_meta.feature_names,
            target_column=model_meta.target_column
        )

        ref_preds = predictor.predict(ref_df)
        curr_preds = predictor.predict(curr_df)
        has_probabilities = ref_preds.get("has_probabilities", False) and (model_meta.task_type == "classification")

        # 6. Data Quality Engine
        quality_engine = DataQualityEngine(
            reference_df=ref_df,
            current_df=curr_df,
            feature_names=model_meta.feature_names,
            numerical_features=ref_meta.numerical_features,
            categorical_features=ref_meta.categorical_features
        )
        quality_results, quality_score, quality_summary = quality_engine.run_all_checks()

        # 7. Drift Engine
        drift_engine = DriftEngine(
            reference_df=ref_df,
            current_df=curr_df,
            feature_names=model_meta.feature_names,
            numerical_features=ref_meta.numerical_features,
            categorical_features=ref_meta.categorical_features
        )
        drift_results, drift_score, drift_summary, drift_charts = drift_engine.run_drift_analysis()

        # 8. Prediction Drift Monitor
        pred_monitor = PredictionMonitor(
            ref_predictions=ref_preds["predictions"],
            curr_predictions=curr_preds["predictions"],
            ref_probabilities=ref_preds["probabilities"] if has_probabilities else None,
            curr_probabilities=curr_preds["probabilities"] if has_probabilities else None,
            task_type=model_meta.task_type
        )
        pred_drift_result, pred_drift_score, pred_details = pred_monitor.analyze_prediction_drift()

        # 9. Performance Engine
        curr_y_true = curr_df[model_meta.target_column].values if (
            model_meta.target_column and model_meta.target_column in curr_df.columns
        ) else None

        ref_y_true = ref_df[model_meta.target_column].values if (
            model_meta.target_column and model_meta.target_column in ref_df.columns
        ) else np.zeros(len(ref_df))

        perf_engine = PerformanceEngine(
            ref_y_true=ref_y_true,
            ref_y_pred=ref_preds["predictions"],
            curr_y_true=curr_y_true,
            curr_y_pred=curr_preds["predictions"],
            ref_y_proba=ref_preds["probabilities"] if has_probabilities else None,
            curr_y_proba=curr_preds["probabilities"] if has_probabilities else None,
            task_type=model_meta.task_type
        )
        perf_result, perf_score = perf_engine.evaluate_performance()

        # 10. Confidence Engine
        conf_engine = ConfidenceEngine(
            ref_confidences=ref_preds["confidences"] if has_probabilities else None,
            curr_confidences=curr_preds["confidences"] if has_probabilities else None,
            curr_entropies=curr_preds.get("entropy") if has_probabilities else None,
            has_probabilities=has_probabilities
        )
        conf_result, conf_score, conf_details = conf_engine.evaluate_confidence()

        # 11. Explainability & Risk Matrix
        shap_engine = ShapEngine(
            model_pipeline=model,
            feature_names=model_meta.feature_names,
            background_df=ref_df
        )
        global_importance, shap_details = shap_engine.compute_global_importance(curr_df)
        risk_matrix = shap_engine.correlate_drift_with_importance(drift_results, global_importance)

        # 12. Health Score Engine
        critical_quality_fails = sum(1 for q in quality_results if q.status == "fail" and q.severity == "critical")
        severe_drift_count = sum(1 for d in drift_results if d.drift_level == "severe")

        health_result = HealthScoreEngine.calculate_health_score(
            quality_score=quality_score,
            drift_score=drift_score,
            prediction_drift_score=pred_drift_score,
            confidence_score=conf_score,
            performance_score=perf_score,
            critical_quality_failures=critical_quality_fails,
            severe_drift_features=severe_drift_count,
        )

        # 13. Root Cause Diagnosis Engine
        diagnosis = DiagnosisEngine.diagnose(
            health_result=health_result,
            quality_results=quality_results,
            drift_results=drift_results,
            pred_drift_result=pred_drift_result,
            confidence_result=conf_result,
            performance_result=perf_result,
            risk_matrix=risk_matrix
        )

        # 14. Recommendations & Alerting
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now_str = datetime.now().isoformat()

        alerts, action_cards = RecommendationsEngine.generate_alerts_and_recommendations(
            run_id=run_id,
            model_id=model_meta.id,
            health_result=health_result,
            quality_results=quality_results,
            drift_results=drift_results,
            pred_drift_result=pred_drift_result,
            confidence_result=conf_result,
            performance_result=perf_result,
            diagnosis=diagnosis
        )

        # 15. Package complete monitoring payload
        details_json = {
            "model_metadata": model_meta.to_dict(),
            "reference_dataset": ref_meta.to_dict(),
            "current_dataset": curr_meta.to_dict(),
            "quality_results": [q.to_dict() for q in quality_results],
            "quality_summary": quality_summary,
            "drift_results": [d.to_dict() for d in drift_results],
            "drift_summary": drift_summary,
            "drift_charts": drift_charts,
            "prediction_drift": pred_drift_result.to_dict(),
            "prediction_details": pred_details,
            "performance": perf_result.to_dict(),
            "confidence": conf_result.to_dict(),
            "confidence_details": conf_details,
            "global_importance": global_importance,
            "shap_details": shap_details,
            "risk_matrix": risk_matrix,
            "health_score_details": health_result.to_dict(),
            "diagnosis": diagnosis,
            "action_cards": action_cards,
            "alerts": [a.to_dict() for a in alerts],
            "alert_count": len(alerts),
        }

        monitoring_run = MonitoringRun(
            id=run_id,
            model_id=model_meta.id,
            reference_dataset_id=ref_meta.id,
            current_dataset_id=curr_meta.id,
            timestamp=now_str,
            health_score=health_result.overall_score,
            health_status=health_result.status,
            quality_score=quality_score,
            drift_score=drift_score,
            performance_score=perf_score,
            confidence_score=conf_score if conf_score is not None else 100.0,
            details_json=details_json
        )

        # 16. Persist run and alerts to SQLite
        self.db.save_monitoring_run(monitoring_run, alerts)

        return details_json

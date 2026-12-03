"""
Evidence-based Recommendations and Automated Alerting Engine.
Maps statistical diagnostics and health degradations to actionable engineering and ML interventions.
"""

import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from core.schemas import (
    Alert,
    QualityCheckResult,
    FeatureDriftResult,
    PredictionDriftResult,
    PerformanceResult,
    ConfidenceResult,
    HealthScoreResult,
)


class RecommendationsEngine:
    """Generates structured alerts and actionable remediation playbooks."""

    @staticmethod
    def generate_alerts_and_recommendations(
        run_id: str,
        model_id: str,
        health_result: HealthScoreResult,
        quality_results: List[QualityCheckResult],
        drift_results: List[FeatureDriftResult],
        pred_drift_result: PredictionDriftResult,
        confidence_result: ConfidenceResult,
        performance_result: PerformanceResult,
        diagnosis: Dict[str, Any],
    ) -> Tuple[List[Alert], List[Dict[str, Any]]]:
        """
        Creates alerts and prioritized recommendations based on evidence.
        """
        alerts: List[Alert] = []
        action_cards: List[Dict[str, Any]] = []
        now = datetime.now().isoformat()

        # 1. Critical Health Alert
        if health_result.status == "CRITICAL":
            alerts.append(Alert(
                id=f"alert_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                model_id=model_id,
                timestamp=now,
                severity="CRITICAL",
                category="HEALTH",
                title="Model Operational Health in Critical State",
                description=f"Overall health score dropped to {health_result.overall_score}/100. Primary degradation factor: {diagnosis.get('primary_driver', 'unknown')}.",
                recommendation="Investigate root cause immediately. Evaluate fallback to heuristic baseline or recent checkpoint."
            ))
            action_cards.append({
                "priority": "HIGH",
                "category": "Model Governance",
                "title": "Trigger Incident Response & Fallback Review",
                "rationale": f"Health score is {health_result.overall_score}/100.",
                "action": "Notify on-call ML Engineer and inspect recent data pipeline batches before serving further high-stakes inferences."
            })

        # 2. Data Quality Alerts
        critical_quality = [q for q in quality_results if q.status == "fail"]
        for q in critical_quality:
            alerts.append(Alert(
                id=f"alert_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                model_id=model_id,
                timestamp=now,
                severity="CRITICAL",
                category="DATA_QUALITY",
                title=f"Data Quality Failure in {q.feature}",
                description=q.message,
                recommendation=f"Add schema validation and upstream null/bounds guards for feature '{q.feature}'."
            ))

        if critical_quality:
            action_cards.append({
                "priority": "HIGH",
                "category": "Data Engineering",
                "title": "Fix Upstream Data Quality Deficiencies",
                "rationale": f"{len(critical_quality)} data quality checks failed.",
                "action": "Review feature store ingestion pipelines and ETL transformations to prevent corrupted, null, or out-of-range values from reaching model inference."
            })

        # 3. Feature Drift Alerts
        severe_drift = [d for d in drift_results if d.drift_level == "severe"]
        for d in severe_drift:
            alerts.append(Alert(
                id=f"alert_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                model_id=model_id,
                timestamp=now,
                severity="CRITICAL",
                category="DRIFT",
                title=f"Severe Feature Drift: {d.feature}",
                description=f"{d.feature} drifted severely with PSI={d.psi_score:.3f}.",
                recommendation=f"Feature distribution has shifted substantially from reference baseline. Retrain or recalibrate."
            ))

        if severe_drift:
            drifted_names = ", ".join([d.feature for d in severe_drift[:3]])
            action_cards.append({
                "priority": "MEDIUM",
                "category": "Machine Learning",
                "title": "Schedule Model Retraining on Recent Data Cohort",
                "rationale": f"Severe covariate drift observed in features: {drifted_names}.",
                "action": "Gather the most recent labeled customer cohort and retrain the model. Verify if feature distributions have permanently shifted or represent seasonal variance."
            })

        # 4. Performance Degradation Alerts
        if performance_result.has_ground_truth and performance_result.degraded_metrics:
            alerts.append(Alert(
                id=f"alert_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                model_id=model_id,
                timestamp=now,
                severity="CRITICAL",
                category="PERFORMANCE",
                title="Model Performance Metric Degradation",
                description=f"Degraded metrics: {'; '.join(performance_result.degraded_metrics)}.",
                recommendation="Performance has degraded below operational baseline. Compare feature distributions and trigger retraining."
            ))

        # 5. Prediction Drift Alerts
        if pred_drift_result.is_drifted:
            alerts.append(Alert(
                id=f"alert_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                model_id=model_id,
                timestamp=now,
                severity="WARNING" if pred_drift_result.drift_level == "moderate" else "CRITICAL",
                category="DRIFT",
                title="Model Prediction Output Shift",
                description=pred_drift_result.message,
                recommendation="Review classification decision threshold. Recalibrate output probabilities using Platt scaling or isotonic regression."
            ))
            p_psi = pred_drift_result.probability_psi if pred_drift_result.probability_psi is not None else pred_drift_result.prediction_psi
            action_cards.append({
                "priority": "MEDIUM",
                "category": "Decision Science",
                "title": "Recalibrate Decision Thresholds",
                "rationale": f"Prediction output distribution shifted with PSI = {p_psi:.3f}.",
                "action": "Adjust the decision boundary or calibration curve to align with current business costs and precision/recall trade-offs."
            })

        # 6. Confidence Alerts
        if confidence_result.status in ["warning", "fail"]:
            alerts.append(Alert(
                id=f"alert_{uuid.uuid4().hex[:10]}",
                run_id=run_id,
                model_id=model_id,
                timestamp=now,
                severity="WARNING" if confidence_result.status == "warning" else "CRITICAL",
                category="CONFIDENCE",
                title="Prediction Confidence Degradation",
                description=confidence_result.message,
                recommendation="High proportion of predictions near decision boundary. Flag uncertain samples for human-in-the-loop review."
            ))
            action_cards.append({
                "priority": "LOW",
                "category": "Human-in-the-loop",
                "title": "Route Ambiguous Inferences to Expert Review",
                "rationale": f"{confidence_result.low_confidence_ratio * 100:.1f}% of current inferences fall below the 60% confidence threshold.",
                "action": "Route low-confidence predictions to human verification before automated business actions are taken."
            })

        # Default healthy card if empty
        if not action_cards:
            action_cards.append({
                "priority": "LOW",
                "category": "System Maintenance",
                "title": "Maintain Routine Monitoring Schedule",
                "rationale": "All operational metrics within standard tolerances.",
                "action": "Continue regular monitoring runs. No immediate corrective intervention required."
            })

        return alerts, action_cards

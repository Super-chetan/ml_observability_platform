"""
Root-Cause Diagnosis Engine: Isolates primary drivers of model degradation
and connects data quality failures with statistical drift.
"""

from typing import Dict, Any, List, Optional
from core.schemas import (
    QualityCheckResult,
    FeatureDriftResult,
    PredictionDriftResult,
    PerformanceResult,
    ConfidenceResult,
    HealthScoreResult,
)


class DiagnosisEngine:
    """Performs automated root cause analysis on monitoring artifacts."""

    @staticmethod
    def diagnose(
        health_result: HealthScoreResult,
        quality_results: List[QualityCheckResult],
        drift_results: List[FeatureDriftResult],
        pred_drift_result: PredictionDriftResult,
        confidence_result: ConfidenceResult,
        performance_result: PerformanceResult,
        risk_matrix: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes diagnostics across all monitoring dimensions.
        """
        culprit_features = []
        findings = []

        # 1. Identify worst sub-score
        lowest_comp = min(health_result.component_scores.items(), key=lambda x: x[1])
        primary_driver = lowest_comp[0]

        # 2. Extract critical data quality defects
        critical_quality = [q for q in quality_results if q.status in ["warning", "fail"]]
        if critical_quality:
            for q in critical_quality:
                findings.append({
                    "dimension": "Data Quality",
                    "severity": q.severity,
                    "target": q.feature,
                    "issue": q.message
                })
                if q.feature not in ["SCHEMA", "DATASET"] and q.feature not in culprit_features:
                    culprit_features.append(q.feature)

        # 3. Extract severe and moderate drift features
        drifted_feats = [d for d in drift_results if d.is_drifted]
        if drifted_feats:
            for d in drifted_feats:
                findings.append({
                    "dimension": "Feature Drift",
                    "severity": "critical" if d.drift_level == "severe" else "warning",
                    "target": d.feature,
                    "issue": f"{d.feature_type.capitalize()} drift with PSI={d.psi_score:.3f}. {d.message}"
                })
                if d.feature not in culprit_features:
                    culprit_features.append(d.feature)

        # 4. Check high risk SHAP features (Drift * Importance)
        if risk_matrix:
            top_risks = [r for r in risk_matrix if r["risk_index"] > 0.02 or r["drift_level"] == "severe"]
            for r in top_risks:
                findings.append({
                    "dimension": "Explainability Risk",
                    "severity": "critical" if r["drift_level"] == "severe" else "warning",
                    "target": r["feature"],
                    "issue": f"Feature '{r['feature']}' accounts for {r['importance']*100:.1f}% of model predictions and has drifted (PSI={r['psi_score']:.3f})."
                })

        # 5. Prediction drift
        if pred_drift_result.is_drifted:
            p_psi = pred_drift_result.probability_psi if pred_drift_result.probability_psi is not None else pred_drift_result.prediction_psi
            findings.append({
                "dimension": "Prediction Drift",
                "severity": "critical" if pred_drift_result.drift_level == "severe" else "warning",
                "target": "Model Predictions",
                "issue": f"Predicted output distribution has shifted (PSI={p_psi:.3f}, Current mean={pred_drift_result.current_mean:.3f})."
            })

        # 6. Performance degradation
        if performance_result.has_ground_truth and performance_result.degraded_metrics:
            for deg in performance_result.degraded_metrics:
                findings.append({
                    "dimension": "Model Performance",
                    "severity": "critical" if "CRITICAL" in deg else "warning",
                    "target": "Evaluation Metrics",
                    "issue": f"Observed metric drop: {deg}"
                })

        # Generate human-readable narrative
        if health_result.status == "HEALTHY":
            narrative = (
                "All monitoring signals indicate normal, healthy model operation. "
                "Feature distributions remain consistent with the training baseline, "
                "and prediction confidences are stable."
            )
        elif health_result.status == "WARNING":
            narrative = (
                f"Model health is moderately degraded, with the primary bottleneck being "
                f"'{primary_driver.replace('_', ' ').title()}' (score: {lowest_comp[1]:.1f}/100). "
                f"Key features requiring attention: {', '.join(culprit_features[:3]) if culprit_features else 'None'}."
            )
        else:
            narrative = (
                f"CRITICAL MODEL ANOMALY DETECTED. The model is under-performing or receiving distorted inputs, "
                f"primarily driven by '{primary_driver.replace('_', ' ').title()}' (score: {lowest_comp[1]:.1f}/100). "
                f"High-impact features exhibiting failure: {', '.join(culprit_features[:4]) if culprit_features else 'Systemic'}."
            )

        return {
            "primary_driver": primary_driver,
            "primary_driver_score": lowest_comp[1],
            "culprit_features": culprit_features,
            "findings": findings,
            "narrative": narrative
        }

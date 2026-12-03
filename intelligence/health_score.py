"""
Transparent Composite Model Health Score Engine.
Computes an objective 0-100 model health rating from quality, drift, performance, and confidence components.
Provides transparent documented formulas, dynamic weight normalization, and component-wise contributions.
"""

from typing import Dict, Any, List, Optional
from core.schemas import HealthScoreResult
from config.settings import (
    HEALTH_WEIGHTS_SUPERVISED,
    HEALTH_WEIGHTS_UNSUPERVISED,
    HEALTH_WEIGHTS_NO_PROBABILITIES,
    HEALTH_WEIGHTS_UNSUPERVISED_NO_PROB,
    HEALTH_SCORE_HEALTHY,
    HEALTH_SCORE_WARNING,
)


class HealthScoreEngine:
    """Calculates weighted model health scores and assesses operational integrity."""

    @staticmethod
    def calculate_health_score(
        quality_score: float,
        drift_score: float,
        prediction_drift_score: float,
        confidence_score: Optional[float] = None,
        performance_score: Optional[float] = None,
        critical_quality_failures: int = 0,
        severe_drift_features: int = 0,
    ) -> HealthScoreResult:
        """
        Calculates composite score, normalizes weights for missing components,
        applies operational penalties, and explains the calculation step-by-step.
        """
        has_perf = performance_score is not None
        has_conf = confidence_score is not None

        # Select appropriate weight configuration
        if has_perf and has_conf:
            raw_weights = HEALTH_WEIGHTS_SUPERVISED
        elif not has_perf and has_conf:
            raw_weights = HEALTH_WEIGHTS_UNSUPERVISED
        elif has_perf and not has_conf:
            raw_weights = HEALTH_WEIGHTS_NO_PROBABILITIES
        else:
            raw_weights = HEALTH_WEIGHTS_UNSUPERVISED_NO_PROB

        # Map component scores
        scores = {
            "Data Quality": float(quality_score),
            "Feature Drift": float(drift_score),
            "Prediction Drift": float(prediction_drift_score),
        }
        if has_perf:
            scores["Performance"] = float(performance_score)
        if has_conf:
            scores["Confidence"] = float(confidence_score)

        # Normalize weights so they sum exactly to 1.0
        weight_map = {
            "Data Quality": raw_weights["data_quality"],
            "Feature Drift": raw_weights["feature_drift"],
            "Prediction Drift": raw_weights["prediction_drift"],
        }
        if has_perf:
            weight_map["Performance"] = raw_weights["performance"]
        if has_conf:
            weight_map["Confidence"] = raw_weights["confidence"]

        total_w = sum(weight_map.values())
        normalized_weights = {k: v / total_w for k, v in weight_map.items()}

        # Compute weighted contributions
        weighted_contributions = {}
        base_score = 0.0
        calc_steps = []

        for comp, score in scores.items():
            w = normalized_weights[comp]
            contrib = score * w
            weighted_contributions[comp] = round(contrib, 2)
            base_score += contrib
            calc_steps.append(f"({score:.1f} × {w*100:.0f}%) = {contrib:.2f}")

        base_score = round(base_score, 2)

        # Penalties for critical operational hazards
        penalties: List[Dict[str, Any]] = []
        penalty_deduction = 0.0

        if critical_quality_failures > 0:
            deduction = min(25.0, critical_quality_failures * 15.0)
            penalties.append({
                "rule": "Critical Data Quality Defect",
                "deduction": deduction,
                "reason": f"{critical_quality_failures} critical data quality check(s) failed."
            })
            penalty_deduction += deduction

        if severe_drift_features >= 3:
            deduction = 10.0
            penalties.append({
                "rule": "Systemic Multi-Feature Drift",
                "deduction": deduction,
                "reason": f"{severe_drift_features} features exhibit significant distribution drift."
            })
            penalty_deduction += deduction

        if has_perf and performance_score < 70.0:
            deduction = 15.0
            penalties.append({
                "rule": "Severe Performance Degradation",
                "deduction": deduction,
                "reason": f"Ground-truth performance score is critically low ({performance_score:.1f}/100)."
            })
            penalty_deduction += deduction

        final_score = max(0.0, min(100.0, base_score - penalty_deduction))
        final_score = round(float(final_score), 1)

        # Status categorization
        if final_score >= HEALTH_SCORE_HEALTHY:
            status = "HEALTHY"
            summary = "Model health is optimal. The system is operating securely within historical baseline parameters."
        elif final_score >= HEALTH_SCORE_WARNING:
            status = "WARNING"
            summary = "Model health is degraded. Noticeable drift or quality anomalies have been detected. Active investigation recommended."
        else:
            status = "CRITICAL"
            summary = "CRITICAL OPERATIONAL RISK. Severe distribution drift, data corruption, or performance collapse observed. Remediation required."

        # Documented explanation string
        explanation = (
            f"Base Score = {' + '.join(calc_steps)} = {base_score:.2f} pts. "
        )
        if penalty_deduction > 0:
            explanation += f"Deducted {penalty_deduction:.1f} pts in operational penalties. "
        explanation += f"Final Overall Health Score = {final_score}/100."

        return HealthScoreResult(
            overall_score=final_score,
            status=status,
            component_scores={k: round(v, 1) for k, v in scores.items()},
            component_weights={k: round(v * 100, 1) for k, v in normalized_weights.items()},
            weighted_contributions=weighted_contributions,
            penalties=penalties,
            calculation_explanation=explanation,
            summary=summary
        )

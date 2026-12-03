"""
Prediction Drift Monitor for tracking shifts in model predictions and output probability distributions.
Supports both classification (class & probability shifts) and regression (continuous prediction shifts).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from scipy import stats
from core.schemas import PredictionDriftResult
from monitoring.drift import calculate_psi, calculate_categorical_psi
from config.settings import (
    PSI_MODERATE_THRESHOLD,
    PSI_SEVERE_THRESHOLD,
    KS_P_VALUE_THRESHOLD,
    STATUS_NO_DRIFT,
    STATUS_MODERATE_DRIFT,
    STATUS_SIGNIFICANT_DRIFT,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    SEVERITY_SIGNIFICANT,
)


class PredictionMonitor:
    """Detects shifts in predicted classes, probabilities, or continuous regression outputs."""

    def __init__(
        self,
        ref_predictions: np.ndarray,
        curr_predictions: np.ndarray,
        ref_probabilities: Optional[np.ndarray] = None,
        curr_probabilities: Optional[np.ndarray] = None,
        task_type: str = "classification",
    ):
        self.ref_preds = np.array(ref_predictions)
        self.curr_preds = np.array(curr_predictions)
        self.ref_probs = np.array(ref_probabilities) if ref_probabilities is not None else None
        self.curr_probs = np.array(curr_probabilities) if curr_probabilities is not None else None
        self.task_type = task_type.lower()

    def analyze_prediction_drift(self) -> Tuple[PredictionDriftResult, float, Dict[str, Any]]:
        """
        Calculates prediction drift metrics and returns structured result and score (0-100).
        """
        if self.task_type == "regression":
            return self._analyze_regression_drift()
        else:
            return self._analyze_classification_drift()

    def _analyze_classification_drift(self) -> Tuple[PredictionDriftResult, float, Dict[str, Any]]:
        # 1. Output class label drift via categorical PSI & Chi-Square
        pred_psi, chi2_stat, chi2_pval, pred_buckets, _, _ = calculate_categorical_psi(
            pd.Series(self.ref_preds),
            pd.Series(self.curr_preds)
        )

        # 2. Probability distribution drift if predict_proba is available
        has_probs = self.ref_probs is not None and self.curr_probs is not None and len(self.ref_probs) > 0

        if has_probs:
            prob_psi, prob_buckets, _, _ = calculate_psi(self.ref_probs, self.curr_probs, num_buckets=10)
            ks_res = stats.ks_2samp(self.ref_probs, self.curr_probs)
            ks_stat = round(float(ks_res.statistic), 4)
            ks_pval = round(float(ks_res.pvalue), 5)

            ref_mean = round(float(np.mean(self.ref_probs)), 4)
            curr_mean = round(float(np.mean(self.curr_probs)), 4)
            ref_median = round(float(np.median(self.ref_probs)), 4)
            curr_median = round(float(np.median(self.curr_probs)), 4)
            ref_std = round(float(np.std(self.ref_probs)), 4)
            curr_std = round(float(np.std(self.curr_probs)), 4)
        else:
            prob_psi = None
            prob_buckets = []
            ks_stat = None
            ks_pval = None
            ref_mean = round(float(np.mean(self.ref_preds)), 4)
            curr_mean = round(float(np.mean(self.curr_preds)), 4)
            ref_median = round(float(np.median(self.ref_preds)), 4)
            curr_median = round(float(np.median(self.curr_preds)), 4)
            ref_std = round(float(np.std(self.ref_preds)), 4)
            curr_std = round(float(np.std(self.curr_preds)), 4)

        mean_abs_change = round(abs(curr_mean - ref_mean), 4)
        mean_pct_change = round(((curr_mean - ref_mean) / ref_mean * 100) if ref_mean != 0 else 0.0, 2)

        # Determine drift status and severity
        active_psi = max(prob_psi if prob_psi is not None else 0.0, pred_psi)

        if (
            active_psi >= PSI_SEVERE_THRESHOLD
            or pred_psi >= PSI_SEVERE_THRESHOLD
            or (ks_pval is not None and ks_pval < KS_P_VALUE_THRESHOLD and active_psi >= PSI_MODERATE_THRESHOLD)
        ):
            drift_status = STATUS_SIGNIFICANT_DRIFT
            severity = SEVERITY_SIGNIFICANT
            drift_level = "severe"
            is_drifted = True
            interpretation = (
                f"Significant prediction drift detected. Predicted probability/class PSI is {active_psi:.4f} "
                f"(>= {PSI_SEVERE_THRESHOLD}). The model output distribution has shifted substantially."
            )
        elif (
            active_psi >= PSI_MODERATE_THRESHOLD
            or pred_psi >= PSI_MODERATE_THRESHOLD
            or (ks_pval is not None and ks_pval < KS_P_VALUE_THRESHOLD)
        ):
            drift_status = STATUS_MODERATE_DRIFT
            severity = SEVERITY_MODERATE
            drift_level = "moderate"
            is_drifted = True
            interpretation = (
                f"Moderate prediction drift observed (PSI={active_psi:.4f}). "
                f"The distribution of predicted outcomes shows noticeable deviation from baseline."
            )
        else:
            drift_status = STATUS_NO_DRIFT
            severity = SEVERITY_LOW
            drift_level = "none"
            is_drifted = False
            interpretation = (
                f"No significant prediction drift (PSI={active_psi:.4f} < {PSI_MODERATE_THRESHOLD}). "
                f"Prediction output distribution aligns with baseline performance."
            )

        # Class-wise distribution changes
        unique_classes = sorted(list(set(self.ref_preds).union(set(self.curr_preds))))
        class_distribution = {}
        for c in unique_classes:
            ref_cnt = int(np.sum(self.ref_preds == c))
            curr_cnt = int(np.sum(self.curr_preds == c))
            ref_ratio = round(ref_cnt / len(self.ref_preds), 4) if len(self.ref_preds) > 0 else 0.0
            curr_ratio = round(curr_cnt / len(self.curr_preds), 4) if len(self.curr_preds) > 0 else 0.0
            class_distribution[str(c)] = {
                "reference_count": ref_cnt,
                "current_count": curr_cnt,
                "reference_pct": round(ref_ratio * 100, 2),
                "current_pct": round(curr_ratio * 100, 2),
                "pct_change": round((curr_ratio - ref_ratio) * 100, 2),
            }

        # Calculate score (0-100)
        if drift_level == "severe":
            pred_score = max(20.0, 100.0 - (active_psi * 150.0))
        elif drift_level == "moderate":
            pred_score = max(60.0, 100.0 - (active_psi * 100.0))
        else:
            pred_score = 100.0

        pred_score = round(float(pred_score), 1)

        result = PredictionDriftResult(
            task_type="classification",
            drift_status=drift_status,
            severity=severity,
            interpretation=interpretation,
            prediction_psi=pred_psi,
            probability_psi=prob_psi,
            ks_statistic=ks_stat,
            ks_p_value=ks_pval,
            reference_mean=ref_mean,
            current_mean=curr_mean,
            reference_median=ref_median,
            current_median=curr_median,
            reference_std=ref_std,
            current_std=curr_std,
            mean_abs_change=mean_abs_change,
            mean_pct_change=mean_pct_change,
            is_drifted=is_drifted,
            drift_level=drift_level,
            message=interpretation,
            class_distribution=class_distribution
        )

        details = {
            "task_type": "classification",
            "has_probabilities": has_probs,
            "ref_mean_probability": ref_mean,
            "curr_mean_probability": curr_mean,
            "ref_positive_ratio": round(float(np.mean(self.ref_preds == 1)), 4) if 1 in unique_classes else 0.0,
            "curr_positive_ratio": round(float(np.mean(self.curr_preds == 1)), 4) if 1 in unique_classes else 0.0,
            "probability_buckets": prob_buckets,
            "class_buckets": pred_buckets,
            "class_distribution": class_distribution,
        }

        return result, pred_score, details

    def _analyze_regression_drift(self) -> Tuple[PredictionDriftResult, float, Dict[str, Any]]:
        # For continuous regression predictions
        pred_psi, pred_buckets, _, _ = calculate_psi(self.ref_preds, self.curr_preds, num_buckets=10)
        ks_res = stats.ks_2samp(self.ref_preds, self.curr_preds)
        ks_stat = round(float(ks_res.statistic), 4)
        ks_pval = round(float(ks_res.pvalue), 5)

        ref_mean = round(float(np.mean(self.ref_preds)), 4)
        curr_mean = round(float(np.mean(self.curr_preds)), 4)
        ref_median = round(float(np.median(self.ref_preds)), 4)
        curr_median = round(float(np.median(self.curr_preds)), 4)
        ref_std = round(float(np.std(self.ref_preds)), 4)
        curr_std = round(float(np.std(self.curr_preds)), 4)

        mean_abs_change = round(abs(curr_mean - ref_mean), 4)
        mean_pct_change = round(((curr_mean - ref_mean) / ref_mean * 100) if ref_mean != 0 else 0.0, 2)

        if pred_psi >= PSI_SEVERE_THRESHOLD or (ks_pval < KS_P_VALUE_THRESHOLD and pred_psi >= PSI_MODERATE_THRESHOLD):
            drift_status = STATUS_SIGNIFICANT_DRIFT
            severity = SEVERITY_SIGNIFICANT
            drift_level = "severe"
            is_drifted = True
            interpretation = (
                f"Significant regression prediction drift detected (PSI={pred_psi:.4f}, KS p={ks_pval:.4e}). "
                f"Continuous prediction distribution has shifted materially from baseline."
            )
            pred_score = max(20.0, 100.0 - (pred_psi * 150.0))
        elif pred_psi >= PSI_MODERATE_THRESHOLD or ks_pval < KS_P_VALUE_THRESHOLD:
            drift_status = STATUS_MODERATE_DRIFT
            severity = SEVERITY_MODERATE
            drift_level = "moderate"
            is_drifted = True
            interpretation = (
                f"Moderate regression prediction drift detected (PSI={pred_psi:.4f}, KS p={ks_pval:.4f}). "
                f"Predictions show noticeable variation from baseline."
            )
            pred_score = max(60.0, 100.0 - (pred_psi * 100.0))
        else:
            drift_status = STATUS_NO_DRIFT
            severity = SEVERITY_LOW
            drift_level = "none"
            is_drifted = False
            interpretation = (
                f"No significant prediction drift (PSI={pred_psi:.4f} < {PSI_MODERATE_THRESHOLD}). "
                f"Regression predictions conform with baseline."
            )
            pred_score = 100.0

        pred_score = round(float(pred_score), 1)

        result = PredictionDriftResult(
            task_type="regression",
            drift_status=drift_status,
            severity=severity,
            interpretation=interpretation,
            prediction_psi=pred_psi,
            probability_psi=None,
            ks_statistic=ks_stat,
            ks_p_value=ks_pval,
            reference_mean=ref_mean,
            current_mean=curr_mean,
            reference_median=ref_median,
            current_median=curr_median,
            reference_std=ref_std,
            current_std=curr_std,
            mean_abs_change=mean_abs_change,
            mean_pct_change=mean_pct_change,
            is_drifted=is_drifted,
            drift_level=drift_level,
            message=interpretation,
            class_distribution={}
        )

        details = {
            "task_type": "regression",
            "has_probabilities": False,
            "ref_mean": ref_mean,
            "curr_mean": curr_mean,
            "ref_median": ref_median,
            "curr_median": curr_median,
            "ref_std": ref_std,
            "curr_std": curr_std,
            "mean_abs_change": mean_abs_change,
            "mean_pct_change": mean_pct_change,
            "prediction_buckets": pred_buckets,
        }

        return result, pred_score, details

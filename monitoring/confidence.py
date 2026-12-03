"""
Confidence and Uncertainty Monitor: Analyzes shifts in prediction confidence,
probability margins, median confidence, low-confidence ratios, and Shannon entropy.
Gracefully disables when models lack predict_proba support.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional
from scipy import stats
from core.schemas import ConfidenceResult
from config.settings import (
    LOW_CONFIDENCE_PROB_THRESHOLD,
    LOW_CONFIDENCE_RATIO_WARNING,
    CONFIDENCE_DROP_WARNING,
    KS_P_VALUE_THRESHOLD,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    SEVERITY_SIGNIFICANT,
)


class ConfidenceEngine:
    """Monitors model confidence stability and predictive uncertainty."""

    def __init__(
        self,
        ref_confidences: Optional[np.ndarray],
        curr_confidences: Optional[np.ndarray],
        curr_entropies: Optional[np.ndarray] = None,
        has_probabilities: bool = True,
    ):
        self.ref_conf = np.array(ref_confidences) if ref_confidences is not None else None
        self.curr_conf = np.array(curr_confidences) if curr_confidences is not None else None
        self.curr_ent = np.array(curr_entropies) if curr_entropies is not None else None
        self.has_probabilities = has_probabilities and (self.ref_conf is not None) and (len(self.ref_conf) > 0)

    def evaluate_confidence(self) -> Tuple[ConfidenceResult, Optional[float], Dict[str, Any]]:
        """
        Evaluates confidence degradation, median shifts, and KS distribution shift.
        Returns:
        - ConfidenceResult
        - confidence_score (0 - 100 if supported, None if unsupported)
        - details dict for charts
        """
        if not self.has_probabilities or self.curr_conf is None or len(self.curr_conf) == 0:
            # Gracefully disabled
            result = ConfidenceResult(
                is_supported=False,
                unsupported_reason=(
                    "The active model does not support calibrated prediction probabilities (predict_proba). "
                    "Confidence and uncertainty monitoring is gracefully disabled."
                ),
                message="Confidence monitoring is disabled because predict_proba is not supported."
            )
            return result, None, {
                "is_supported": False,
                "reason": "Model does not output probabilities."
            }

        ref_mean_conf = round(float(np.mean(self.ref_conf)), 4)
        curr_mean_conf = round(float(np.mean(self.curr_conf)), 4)
        ref_median_conf = round(float(np.median(self.ref_conf)), 4)
        curr_median_conf = round(float(np.median(self.curr_conf)), 4)
        conf_delta = round(curr_mean_conf - ref_mean_conf, 4)

        # Percentage of low confidence predictions (< 0.60)
        low_conf_mask = self.curr_conf < LOW_CONFIDENCE_PROB_THRESHOLD
        low_conf_ratio = round(float(np.mean(low_conf_mask)), 4)

        # Mean entropy (uncertainty)
        mean_entropy = round(float(np.mean(self.curr_ent)), 4) if self.curr_ent is not None else 0.0

        # Distribution shift via 2-sample KS test
        ks_res = stats.ks_2samp(self.ref_conf, self.curr_conf)
        ks_pval = round(float(ks_res.pvalue), 5)

        is_drifted = (ks_pval < KS_P_VALUE_THRESHOLD and conf_delta <= -0.02) or conf_delta <= -CONFIDENCE_DROP_WARNING

        # Status and score calculation
        if conf_delta <= -0.10 or low_conf_ratio >= 0.25:
            status = "fail"
            severity = SEVERITY_SIGNIFICANT
            msg = (
                f"Significant erosion in prediction confidence ({conf_delta:+.3f}) and elevated uncertainty. "
                f"{low_conf_ratio * 100:.1f}% of current inferences fall below the {LOW_CONFIDENCE_PROB_THRESHOLD*100:.0f}% confidence cutoff."
            )
            score = max(30.0, 100.0 - (abs(conf_delta) * 300.0) - (low_conf_ratio * 100.0))
        elif conf_delta <= -CONFIDENCE_DROP_WARNING or low_conf_ratio >= LOW_CONFIDENCE_RATIO_WARNING or is_drifted:
            status = "warning"
            severity = SEVERITY_MODERATE
            msg = (
                f"Moderate decline in model confidence detected ({conf_delta:+.3f}, low-conf ratio: {low_conf_ratio * 100:.1f}%). "
                f"KS test p-value: {ks_pval:.4f}."
            )
            score = max(60.0, 100.0 - (abs(conf_delta) * 150.0) - (low_conf_ratio * 50.0))
        else:
            status = "pass"
            severity = SEVERITY_LOW
            msg = (
                f"Model prediction confidence remains robust (current mean={curr_mean_conf:.3f}, "
                f"baseline mean={ref_mean_conf:.3f}, delta={conf_delta:+.3f})."
            )
            score = 100.0

        score = round(float(max(0.0, min(100.0, score))), 1)

        # Confidence Distribution Bins (Deciles for visual histogram)
        bins = np.linspace(0.5, 1.0, 6)
        ref_hist, _ = np.histogram(self.ref_conf, bins=bins)
        curr_hist, _ = np.histogram(self.curr_conf, bins=bins)

        dist_buckets = []
        for i in range(len(ref_hist)):
            dist_buckets.append({
                "range": f"[{bins[i]:.2f}, {bins[i+1]:.2f})",
                "reference_pct": round(float(ref_hist[i] / len(self.ref_conf) * 100), 2),
                "current_pct": round(float(curr_hist[i] / len(self.curr_conf) * 100), 2),
            })

        result = ConfidenceResult(
            is_supported=True,
            reference_mean_confidence=ref_mean_conf,
            current_mean_confidence=curr_mean_conf,
            reference_median_confidence=ref_median_conf,
            current_median_confidence=curr_median_conf,
            confidence_delta=conf_delta,
            low_confidence_ratio=low_conf_ratio,
            mean_entropy=mean_entropy,
            confidence_ks_p_value=ks_pval,
            is_drifted=is_drifted,
            status=status,
            severity=severity,
            message=msg
        )

        details = {
            "is_supported": True,
            "ref_mean_confidence": ref_mean_conf,
            "curr_mean_confidence": curr_mean_conf,
            "ref_median_confidence": ref_median_conf,
            "curr_median_confidence": curr_median_conf,
            "low_confidence_ratio": low_conf_ratio,
            "low_confidence_count": int(np.sum(low_conf_mask)),
            "low_confidence_threshold": LOW_CONFIDENCE_PROB_THRESHOLD,
            "mean_entropy": mean_entropy,
            "ks_p_value": ks_pval,
            "confidence_distribution_buckets": dist_buckets,
        }

        return result, score, details

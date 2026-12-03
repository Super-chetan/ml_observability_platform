"""
Model Performance Monitoring Engine: Evaluates classification and regression metrics
against baseline reference metrics. Detects degradation, calculates absolute and percentage
changes, and gracefully flags unsupervised mode when ground truth is unavailable.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from core.schemas import PerformanceResult
from config.settings import (
    PERFORMANCE_DEGRADATION_WARNING,
    PERFORMANCE_DEGRADATION_CRITICAL,
    REGRESSION_MAE_REL_WARNING,
    REGRESSION_MAE_REL_CRITICAL,
    REGRESSION_R2_DROP_WARNING,
    REGRESSION_R2_DROP_CRITICAL,
)


class PerformanceEngine:
    """Calculates ground truth metrics and evaluates degradation against reference baseline."""

    def __init__(
        self,
        ref_y_true: np.ndarray,
        ref_y_pred: np.ndarray,
        curr_y_true: Optional[np.ndarray],
        curr_y_pred: np.ndarray,
        ref_y_proba: Optional[np.ndarray] = None,
        curr_y_proba: Optional[np.ndarray] = None,
        task_type: str = "classification",
    ):
        self.ref_y_true = np.array(ref_y_true)
        self.ref_y_pred = np.array(ref_y_pred)
        self.curr_y_true = np.array(curr_y_true) if curr_y_true is not None else None
        self.curr_y_pred = np.array(curr_y_pred)
        self.ref_y_proba = np.array(ref_y_proba) if ref_y_proba is not None else None
        self.curr_y_proba = np.array(curr_y_proba) if curr_y_proba is not None else None
        self.task_type = task_type.lower()

    def evaluate_performance(self) -> Tuple[PerformanceResult, Optional[float]]:
        """
        Calculates performance metrics and degradation.
        Returns:
        - PerformanceResult schema object
        - performance_score (float 0-100 if supervised, None if unsupervised)
        """
        if self.task_type == "regression":
            return self._evaluate_regression()
        else:
            return self._evaluate_classification()

    def _evaluate_classification(self) -> Tuple[PerformanceResult, Optional[float]]:
        ref_metrics = self._compute_classification_metrics(self.ref_y_true, self.ref_y_pred, self.ref_y_proba)
        try:
            ref_cm = confusion_matrix(self.ref_y_true, self.ref_y_pred).tolist()
        except Exception:
            ref_cm = None

        if self.curr_y_true is None:
            # Unsupervised Mode: Ground truth unavailable
            result = PerformanceResult(
                task_type="classification",
                has_ground_truth=False,
                reference_metrics=ref_metrics,
                current_metrics={},
                metric_deltas={},
                metric_pct_changes={},
                metric_statuses={},
                degraded_metrics=[],
                confusion_matrix_ref=ref_cm,
                confusion_matrix_curr=None,
                message="Performance cannot currently be evaluated because ground-truth labels are unavailable."
            )
            return result, None

        # Clean valid mask
        valid_mask = ~pd.isnull(self.curr_y_true)
        if not np.any(valid_mask):
            result = PerformanceResult(
                task_type="classification",
                has_ground_truth=False,
                reference_metrics=ref_metrics,
                current_metrics={},
                metric_deltas={},
                metric_pct_changes={},
                metric_statuses={},
                degraded_metrics=[],
                confusion_matrix_ref=ref_cm,
                confusion_matrix_curr=None,
                message="Performance cannot currently be evaluated because ground-truth labels are unavailable."
            )
            return result, None

        y_true_clean = self.curr_y_true[valid_mask].astype(int)
        y_pred_clean = self.curr_y_pred[valid_mask]
        y_proba_clean = self.curr_y_proba[valid_mask] if self.curr_y_proba is not None else None

        curr_metrics = self._compute_classification_metrics(y_true_clean, y_pred_clean, y_proba_clean)
        try:
            curr_cm = confusion_matrix(y_true_clean, y_pred_clean).tolist()
        except Exception:
            curr_cm = None

        # Compute metric deltas, percentage changes, and statuses
        deltas = {}
        pct_changes = {}
        statuses = {}
        degraded = []

        for key in ["accuracy", "f1", "precision", "recall", "roc_auc"]:
            ref_val = ref_metrics.get(key, 0.0)
            curr_val = curr_metrics.get(key, 0.0)

            delta = round(curr_val - ref_val, 4)
            pct = round(((curr_val - ref_val) / abs(ref_val) * 100) if ref_val != 0 else 0.0, 2)

            deltas[key] = delta
            pct_changes[key] = pct

            if delta <= -PERFORMANCE_DEGRADATION_CRITICAL:
                statuses[key] = "Critically Degraded"
                degraded.append(f"{key.upper()} (CRITICAL: drop of {abs(delta):.3f} / {pct:.1f}%)")
            elif delta <= -PERFORMANCE_DEGRADATION_WARNING:
                statuses[key] = "Moderately Degraded"
                degraded.append(f"{key.upper()} (WARNING: drop of {abs(delta):.3f} / {pct:.1f}%)")
            elif delta >= 0.02:
                statuses[key] = "Improved"
            else:
                statuses[key] = "Stable"

        # Performance score (0-100)
        f1_drop = max(0.0, ref_metrics["f1"] - curr_metrics["f1"])
        acc_drop = max(0.0, ref_metrics["accuracy"] - curr_metrics["accuracy"])
        auc_drop = max(0.0, ref_metrics.get("roc_auc", 0.5) - curr_metrics.get("roc_auc", 0.5))

        penalty = (f1_drop * 150.0) + (acc_drop * 100.0) + (auc_drop * 80.0)
        perf_score = max(0.0, min(100.0, round(100.0 - penalty, 1)))

        msg = (
            f"Supervised evaluation across {len(y_true_clean)} labeled instances. "
            f"F1 delta: {deltas['f1']:+.4f} ({pct_changes['f1']:+.2f}%), "
            f"Accuracy delta: {deltas['accuracy']:+.4f} ({pct_changes['accuracy']:+.2f}%)."
        )

        result = PerformanceResult(
            task_type="classification",
            has_ground_truth=True,
            reference_metrics=ref_metrics,
            current_metrics=curr_metrics,
            metric_deltas=deltas,
            metric_pct_changes=pct_changes,
            metric_statuses=statuses,
            degraded_metrics=degraded,
            confusion_matrix_ref=ref_cm,
            confusion_matrix_curr=curr_cm,
            message=msg
        )

        return result, perf_score

    def _evaluate_regression(self) -> Tuple[PerformanceResult, Optional[float]]:
        ref_metrics = self._compute_regression_metrics(self.ref_y_true, self.ref_y_pred)

        if self.curr_y_true is None:
            result = PerformanceResult(
                task_type="regression",
                has_ground_truth=False,
                reference_metrics=ref_metrics,
                current_metrics={},
                metric_deltas={},
                metric_pct_changes={},
                metric_statuses={},
                degraded_metrics=[],
                message="Performance cannot currently be evaluated because ground-truth labels are unavailable."
            )
            return result, None

        valid_mask = ~pd.isnull(self.curr_y_true)
        if not np.any(valid_mask):
            result = PerformanceResult(
                task_type="regression",
                has_ground_truth=False,
                reference_metrics=ref_metrics,
                current_metrics={},
                metric_deltas={},
                metric_pct_changes={},
                metric_statuses={},
                degraded_metrics=[],
                message="Performance cannot currently be evaluated because ground-truth labels are unavailable."
            )
            return result, None

        y_true_clean = self.curr_y_true[valid_mask].astype(float)
        y_pred_clean = self.curr_y_pred[valid_mask].astype(float)

        curr_metrics = self._compute_regression_metrics(y_true_clean, y_pred_clean)

        deltas = {}
        pct_changes = {}
        statuses = {}
        degraded = []

        for key in ["mae", "rmse", "r2"]:
            ref_val = ref_metrics.get(key, 0.0)
            curr_val = curr_metrics.get(key, 0.0)

            delta = round(curr_val - ref_val, 4)
            pct = round(((curr_val - ref_val) / abs(ref_val) * 100) if ref_val != 0 else 0.0, 2)

            deltas[key] = delta
            pct_changes[key] = pct

            if key in ["mae", "rmse"]:
                # Error increase is degradation
                if pct >= REGRESSION_MAE_REL_CRITICAL * 100:
                    statuses[key] = "Critically Degraded"
                    degraded.append(f"{key.upper()} (CRITICAL: increase of {delta:+.3f} / {pct:+.1f}%)")
                elif pct >= REGRESSION_MAE_REL_WARNING * 100:
                    statuses[key] = "Moderately Degraded"
                    degraded.append(f"{key.upper()} (WARNING: increase of {delta:+.3f} / {pct:+.1f}%)")
                elif pct <= -2.0:
                    statuses[key] = "Improved"
                else:
                    statuses[key] = "Stable"
            else:
                # R² drop is degradation
                if delta <= -REGRESSION_R2_DROP_CRITICAL:
                    statuses[key] = "Critically Degraded"
                    degraded.append(f"R² (CRITICAL: drop of {abs(delta):.3f})")
                elif delta <= -REGRESSION_R2_DROP_WARNING:
                    statuses[key] = "Moderately Degraded"
                    degraded.append(f"R² (WARNING: drop of {abs(delta):.3f})")
                elif delta >= 0.02:
                    statuses[key] = "Improved"
                else:
                    statuses[key] = "Stable"

        # Regression score calculation (0-100)
        r2_drop = max(0.0, ref_metrics["r2"] - curr_metrics["r2"])
        mae_increase = max(0.0, (curr_metrics["mae"] - ref_metrics["mae"]) / max(ref_metrics["mae"], 1e-6))
        penalty = (r2_drop * 100.0) + (mae_increase * 80.0)
        perf_score = max(0.0, min(100.0, round(100.0 - penalty, 1)))

        msg = (
            f"Supervised regression evaluation across {len(y_true_clean)} instances. "
            f"MAE delta: {deltas['mae']:+.3f} ({pct_changes['mae']:+.2f}%), "
            f"R² delta: {deltas['r2']:+.3f}."
        )

        result = PerformanceResult(
            task_type="regression",
            has_ground_truth=True,
            reference_metrics=ref_metrics,
            current_metrics=curr_metrics,
            metric_deltas=deltas,
            metric_pct_changes=pct_changes,
            metric_statuses=statuses,
            degraded_metrics=degraded,
            message=msg
        )

        return result, perf_score

    def _compute_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        if y_proba is not None and len(y_proba) == len(y_true):
            try:
                auc = float(roc_auc_score(y_true, y_proba))
            except Exception:
                auc = 0.5
            try:
                brier = float(brier_score_loss(y_true, y_proba))
            except Exception:
                brier = 0.5
        else:
            auc = 0.5
            brier = 0.5

        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "brier_score": round(brier, 4),
        }

    def _compute_regression_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred))

        return {
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        }

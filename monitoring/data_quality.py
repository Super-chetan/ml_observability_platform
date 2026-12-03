"""
Data Quality Engine for schema, missing values, duplicates, invalid values, outliers, and type checks.
All metrics are derived from actual calculations.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from core.schemas import QualityCheckResult
from config.settings import (
    MISSING_VALUE_WARNING_RATIO,
    MISSING_VALUE_CRITICAL_RATIO,
    DUPLICATE_ROW_WARNING_RATIO,
    OUTLIER_IQR_MULTIPLIER,
    OUTLIER_RATIO_WARNING,
)


class DataQualityEngine:
    """Performs rigorous data quality audits comparing Reference vs Current datasets."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_names: List[str],
        numerical_features: List[str],
        categorical_features: List[str],
        non_negative_features: Optional[List[str]] = None,
    ):
        self.ref_df = reference_df
        self.curr_df = current_df
        self.feature_names = feature_names
        self.numerical_features = [f for f in numerical_features if f in feature_names]
        self.categorical_features = [f for f in categorical_features if f in feature_names]
        self.non_negative_features = non_negative_features or [
            f for f in self.numerical_features if "age" in f.lower() or "charge" in f.lower() or "tenure" in f.lower() or "ticket" in f.lower()
        ]

    def run_all_checks(self) -> Tuple[List[QualityCheckResult], float, Dict[str, Any]]:
        """
        Executes all data quality checks and computes an overall quality score (0 to 100).
        """
        results: List[QualityCheckResult] = []

        # 1. Schema check
        results.extend(self._check_schema())

        # 2. Missing values check
        results.extend(self._check_missing_values())

        # 3. Duplicate rows check
        results.extend(self._check_duplicates())

        # 4. Infinite values check
        results.extend(self._check_infinite_values())

        # 5. Invalid numeric values (e.g. negative values in non-negative domains)
        results.extend(self._check_invalid_numerics())

        # 6. Numeric outliers (IQR)
        results.extend(self._check_outliers())

        # 7. Unexpected categorical values
        results.extend(self._check_unexpected_categories())

        # 8. Compute composite data quality score
        quality_score, summary_stats = self._compute_quality_score(results)

        return results, quality_score, summary_stats

    def _check_schema(self) -> List[QualityCheckResult]:
        results = []
        curr_cols = set(self.curr_df.columns)
        ref_cols = set(self.ref_df.columns)

        missing_features = [f for f in self.feature_names if f not in curr_cols]
        if missing_features:
            results.append(QualityCheckResult(
                feature="SCHEMA",
                metric="missing_features",
                reference_value=0,
                current_value=len(missing_features),
                severity="critical",
                status="fail",
                message=f"Current dataset is missing required features: {', '.join(missing_features)}"
            ))
        else:
            results.append(QualityCheckResult(
                feature="SCHEMA",
                metric="missing_features",
                reference_value=0,
                current_value=0,
                severity="low",
                status="pass",
                message="All required model features are present."
            ))

        extra_features = [c for c in curr_cols if c not in ref_cols]
        if extra_features:
            results.append(QualityCheckResult(
                feature="SCHEMA",
                metric="unexpected_columns",
                reference_value=0,
                current_value=len(extra_features),
                severity="medium",
                status="warning",
                message=f"Detected unexpected additional columns: {', '.join(extra_features[:5])}"
            ))

        return results

    def _check_missing_values(self) -> List[QualityCheckResult]:
        results = []
        n_ref = len(self.ref_df)
        n_curr = len(self.curr_df)

        for feat in self.feature_names:
            if feat not in self.curr_df.columns:
                continue

            ref_nulls = int(self.ref_df[feat].isnull().sum()) if feat in self.ref_df.columns else 0
            curr_nulls = int(self.curr_df[feat].isnull().sum())

            ref_ratio = ref_nulls / n_ref if n_ref > 0 else 0.0
            curr_ratio = curr_nulls / n_curr if n_curr > 0 else 0.0

            if curr_ratio >= MISSING_VALUE_CRITICAL_RATIO:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="missing_ratio",
                    reference_value=round(ref_ratio, 4),
                    current_value=round(curr_ratio, 4),
                    severity="critical",
                    status="fail",
                    message=f"{feat} has critical missing rate: {curr_ratio * 100:.2f}% ({curr_nulls} nulls)."
                ))
            elif curr_ratio >= MISSING_VALUE_WARNING_RATIO:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="missing_ratio",
                    reference_value=round(ref_ratio, 4),
                    current_value=round(curr_ratio, 4),
                    severity="high",
                    status="warning",
                    message=f"{feat} has elevated missing rate: {curr_ratio * 100:.2f}%."
                ))
            else:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="missing_ratio",
                    reference_value=round(ref_ratio, 4),
                    current_value=round(curr_ratio, 4),
                    severity="low",
                    status="pass",
                    message=f"{feat} missing rate is acceptable ({curr_ratio * 100:.2f}%)."
                ))
        return results

    def _check_duplicates(self) -> List[QualityCheckResult]:
        n_ref = len(self.ref_df)
        n_curr = len(self.curr_df)

        ref_dups = int(self.ref_df.duplicated().sum())
        curr_dups = int(self.curr_df.duplicated().sum())

        ref_dup_ratio = ref_dups / n_ref if n_ref > 0 else 0.0
        curr_dup_ratio = curr_dups / n_curr if n_curr > 0 else 0.0

        if curr_dup_ratio >= DUPLICATE_ROW_WARNING_RATIO:
            return [QualityCheckResult(
                feature="DATASET",
                metric="duplicate_ratio",
                reference_value=round(ref_dup_ratio, 4),
                current_value=round(curr_dup_ratio, 4),
                severity="medium",
                status="warning",
                message=f"Current dataset contains {curr_dups} duplicate rows ({curr_dup_ratio * 100:.2f}%)."
            )]
        else:
            return [QualityCheckResult(
                feature="DATASET",
                metric="duplicate_ratio",
                reference_value=round(ref_dup_ratio, 4),
                current_value=round(curr_dup_ratio, 4),
                severity="low",
                status="pass",
                message=f"Duplicate row count ({curr_dups}) is within acceptable parameters."
            )]

    def _check_infinite_values(self) -> List[QualityCheckResult]:
        results = []
        for feat in self.numerical_features:
            if feat not in self.curr_df.columns:
                continue

            series = pd.to_numeric(self.curr_df[feat], errors="coerce")
            inf_count = int(np.isinf(series).sum())

            if inf_count > 0:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="infinite_values",
                    reference_value=0,
                    current_value=inf_count,
                    severity="critical",
                    status="fail",
                    message=f"{feat} contains {inf_count} infinite values (inf/-inf)."
                ))
        return results

    def _check_invalid_numerics(self) -> List[QualityCheckResult]:
        results = []
        for feat in self.non_negative_features:
            if feat not in self.curr_df.columns:
                continue

            series = pd.to_numeric(self.curr_df[feat], errors="coerce").dropna()
            negative_count = int((series < 0).sum())

            if negative_count > 0:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="invalid_negative_values",
                    reference_value=0,
                    current_value=negative_count,
                    severity="high",
                    status="fail",
                    message=f"{feat} has {negative_count} invalid negative values in a non-negative domain."
                ))
        return results

    def _check_outliers(self) -> List[QualityCheckResult]:
        results = []
        n_curr = len(self.curr_df)

        for feat in self.numerical_features:
            if feat not in self.curr_df.columns or feat not in self.ref_df.columns:
                continue

            ref_series = pd.to_numeric(self.ref_df[feat], errors="coerce").dropna()
            curr_series = pd.to_numeric(self.curr_df[feat], errors="coerce").dropna()

            if len(ref_series) == 0 or len(curr_series) == 0:
                continue

            # Compute IQR on Reference distribution as benchmark baseline
            q1 = float(ref_series.quantile(0.25))
            q3 = float(ref_series.quantile(0.75))
            iqr = q3 - q1
            lower_bound = q1 - OUTLIER_IQR_MULTIPLIER * iqr
            upper_bound = q3 + OUTLIER_IQR_MULTIPLIER * iqr

            outliers_count = int(((curr_series < lower_bound) | (curr_series > upper_bound)).sum())
            outlier_ratio = outliers_count / n_curr if n_curr > 0 else 0.0

            ref_outliers = int(((ref_series < lower_bound) | (ref_series > upper_bound)).sum())
            ref_outlier_ratio = ref_outliers / len(ref_series) if len(ref_series) > 0 else 0.0

            if outlier_ratio >= OUTLIER_RATIO_WARNING:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="outlier_ratio",
                    reference_value=round(ref_outlier_ratio, 4),
                    current_value=round(outlier_ratio, 4),
                    severity="medium",
                    status="warning",
                    message=f"{feat} has {outliers_count} outliers ({outlier_ratio * 100:.2f}%) outside bounds [{lower_bound:.2f}, {upper_bound:.2f}]."
                ))
            else:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="outlier_ratio",
                    reference_value=round(ref_outlier_ratio, 4),
                    current_value=round(outlier_ratio, 4),
                    severity="low",
                    status="pass",
                    message=f"{feat} outlier rate is within expected normal variance ({outlier_ratio * 100:.2f}%)."
                ))
        return results

    def _check_unexpected_categories(self) -> List[QualityCheckResult]:
        results = []
        for feat in self.categorical_features:
            if feat not in self.curr_df.columns or feat not in self.ref_df.columns:
                continue

            ref_cats = set(self.ref_df[feat].dropna().unique())
            curr_cats = set(self.curr_df[feat].dropna().unique())

            unseen_cats = curr_cats - ref_cats
            if unseen_cats:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="unexpected_categories",
                    reference_value=list(ref_cats),
                    current_value=list(unseen_cats),
                    severity="high",
                    status="warning",
                    message=f"{feat} contains unseen categorical levels: {', '.join([str(c) for c in unseen_cats])}."
                ))
            else:
                results.append(QualityCheckResult(
                    feature=feat,
                    metric="unexpected_categories",
                    reference_value=len(ref_cats),
                    current_value=0,
                    severity="low",
                    status="pass",
                    message=f"{feat} categorical categories match reference baseline."
                ))
        return results

    def _compute_quality_score(self, results: List[QualityCheckResult]) -> Tuple[float, Dict[str, Any]]:
        """
        Deducts points for quality issues:
        - Critical fail: -25 pts
        - High fail / warning: -10 pts
        - Medium warning: -5 pts
        """
        score = 100.0
        pass_count = 0
        warn_count = 0
        fail_count = 0

        for r in results:
            if r.status == "pass":
                pass_count += 1
            elif r.status == "warning":
                warn_count += 1
                if r.severity == "high":
                    score -= 10.0
                elif r.severity == "medium":
                    score -= 5.0
                else:
                    score -= 2.0
            elif r.status == "fail":
                fail_count += 1
                if r.severity == "critical":
                    score -= 25.0
                elif r.severity == "high":
                    score -= 15.0
                else:
                    score -= 10.0

        score = max(0.0, min(100.0, round(score, 1)))

        summary = {
            "total_checks": len(results),
            "pass_count": pass_count,
            "warning_count": warn_count,
            "fail_count": fail_count,
            "quality_score": score
        }
        return score, summary

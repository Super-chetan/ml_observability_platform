"""
Statistical Feature Drift Engine using Kolmogorov-Smirnov, Population Stability Index (PSI),
Jensen-Shannon Divergence, Chi-Square, and Wasserstein distance.
Provides configurable thresholds, robust statistical checks, and detailed interpretations.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from scipy import stats
from scipy.spatial.distance import jensenshannon

from core.schemas import FeatureDriftResult
from config.settings import (
    PSI_MODERATE_THRESHOLD,
    PSI_SEVERE_THRESHOLD,
    KS_P_VALUE_THRESHOLD,
    CHI2_P_VALUE_THRESHOLD,
    JS_MODERATE_THRESHOLD,
    JS_SEVERE_THRESHOLD,
    STATUS_NO_DRIFT,
    STATUS_MODERATE_DRIFT,
    STATUS_SIGNIFICANT_DRIFT,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    SEVERITY_SIGNIFICANT,
)


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_buckets: int = 10,
    epsilon: float = 1e-4
) -> Tuple[float, List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """
    Computes Population Stability Index (PSI) between expected (reference) and actual (current).
    Uses reference quantiles for bin edges. Returns PSI, bucket details, expected_pct, and actual_pct.
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0, [], np.array([]), np.array([])

    unique_vals = np.unique(expected)
    if len(unique_vals) <= 2:
        num_buckets = max(2, len(unique_vals))

    quantiles = np.linspace(0, 100, num_buckets + 1)
    try:
        bin_edges = np.percentile(expected, quantiles)
    except Exception:
        bin_edges = np.linspace(np.min(expected), np.max(expected), num_buckets + 1)

    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        min_val = float(np.min(expected))
        max_val = float(np.max(expected))
        if min_val == max_val:
            return 0.0, [], np.array([]), np.array([])
        bin_edges = np.linspace(min_val, max_val, num_buckets + 1)
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            return 0.0, [], np.array([]), np.array([])

    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.clip(expected_pct, epsilon, None)
    actual_pct = np.clip(actual_pct, epsilon, None)

    expected_pct = expected_pct / np.sum(expected_pct)
    actual_pct = actual_pct / np.sum(actual_pct)

    bucket_psi = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    total_psi = float(np.sum(bucket_psi))

    breakdown = []
    for i in range(len(expected_counts)):
        low_label = "-inf" if bin_edges[i] == -np.inf else f"{bin_edges[i]:.2f}"
        high_label = "inf" if bin_edges[i+1] == np.inf else f"{bin_edges[i+1]:.2f}"
        breakdown.append({
            "bucket": f"[{low_label}, {high_label})",
            "expected_pct": round(float(expected_pct[i] * 100), 2),
            "actual_pct": round(float(actual_pct[i] * 100), 2),
            "psi": round(float(bucket_psi[i]), 4),
        })

    return round(total_psi, 4), breakdown, expected_pct, actual_pct


def calculate_categorical_psi(
    expected_series: pd.Series,
    actual_series: pd.Series,
    epsilon: float = 1e-4
) -> Tuple[float, float, float, List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """
    Computes PSI, Chi-Square test, and Jensen-Shannon Divergence for categorical series.
    Returns: (total_psi, chi2_stat, chi2_pval, breakdown, expected_probs, actual_probs)
    """
    ref_clean = expected_series.dropna().astype(str)
    curr_clean = actual_series.dropna().astype(str)

    if len(ref_clean) == 0 or len(curr_clean) == 0:
        return 0.0, 0.0, 1.0, [], np.array([]), np.array([])

    categories = sorted(list(set(ref_clean.unique()).union(set(curr_clean.unique()))))

    ref_counts = ref_clean.value_counts()
    curr_counts = curr_clean.value_counts()

    n_ref = len(ref_clean)
    n_curr = len(curr_clean)

    expected_probs = []
    actual_probs = []
    breakdown = []

    for cat in categories:
        e_cnt = ref_counts.get(cat, 0)
        a_cnt = curr_counts.get(cat, 0)

        e_pct = max(e_cnt / n_ref, epsilon)
        a_pct = max(a_cnt / n_curr, epsilon)

        expected_probs.append(e_pct)
        actual_probs.append(a_pct)

    expected_probs = np.array(expected_probs) / np.sum(expected_probs)
    actual_probs = np.array(actual_probs) / np.sum(actual_probs)

    bucket_psi = (actual_probs - expected_probs) * np.log(actual_probs / expected_probs)
    total_psi = float(np.sum(bucket_psi))

    for i, cat in enumerate(categories):
        breakdown.append({
            "category": str(cat),
            "expected_count": int(ref_counts.get(cat, 0)),
            "actual_count": int(curr_counts.get(cat, 0)),
            "expected_pct": round(float(expected_probs[i] * 100), 2),
            "actual_pct": round(float(actual_probs[i] * 100), 2),
            "psi": round(float(bucket_psi[i]), 4),
        })

    f_obs = np.array([curr_counts.get(cat, 0) for cat in categories])
    f_exp = expected_probs * n_curr
    f_exp = np.clip(f_exp, 1e-3, None)

    try:
        chi2_stat, p_val = stats.chisquare(f_obs=f_obs, f_exp=f_exp)
    except Exception:
        chi2_stat, p_val = 0.0, 1.0

    return (
        round(total_psi, 4),
        round(float(chi2_stat), 4),
        round(float(p_val), 5),
        breakdown,
        expected_probs,
        actual_probs
    )


class DriftEngine:
    """Evaluates multivariate feature drift between reference baseline and current dataset."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        feature_names: List[str],
        numerical_features: List[str],
        categorical_features: List[str],
    ):
        self.ref_df = reference_df
        self.curr_df = current_df
        self.feature_names = feature_names
        self.numerical_features = [f for f in numerical_features if f in feature_names]
        self.categorical_features = [f for f in categorical_features if f in feature_names]

    def run_drift_analysis(self) -> Tuple[List[FeatureDriftResult], float, Dict[str, Any], Dict[str, Any]]:
        """
        Runs drift algorithms across all features.
        Returns:
        - List of FeatureDriftResult
        - Aggregate feature drift score (0-100)
        - Summary dictionary
        - Detailed distribution charts data & statistics
        """
        results: List[FeatureDriftResult] = []
        chart_data: Dict[str, Any] = {}

        for feat in self.numerical_features:
            if feat not in self.ref_df.columns or feat not in self.curr_df.columns:
                continue

            ref_vals = pd.to_numeric(self.ref_df[feat], errors="coerce").dropna().values
            curr_vals = pd.to_numeric(self.curr_df[feat], errors="coerce").dropna().values

            if len(ref_vals) == 0 or len(curr_vals) == 0:
                continue

            # 1. Population Stability Index (PSI)
            psi_score, buckets, exp_pct, act_pct = calculate_psi(ref_vals, curr_vals, num_buckets=10)

            # 2. Kolmogorov-Smirnov 2-sample test
            ks_res = stats.ks_2samp(ref_vals, curr_vals)
            ks_stat = round(float(ks_res.statistic), 4)
            ks_pval = round(float(ks_res.pvalue), 5)

            # 3. Jensen-Shannon Divergence
            if len(exp_pct) > 0 and len(act_pct) > 0:
                js_div = round(float(jensenshannon(exp_pct, act_pct, base=2) ** 2), 4)
            else:
                js_div = 0.0

            # 4. Wasserstein Distance
            w_dist = round(float(stats.wasserstein_distance(ref_vals, curr_vals)), 4)

            # Determine Drift Status & Severity using Configurable Heuristics
            if (
                psi_score >= PSI_SEVERE_THRESHOLD
                or (ks_pval < KS_P_VALUE_THRESHOLD and psi_score >= PSI_MODERATE_THRESHOLD)
                or js_div >= JS_SEVERE_THRESHOLD
            ):
                drift_status = STATUS_SIGNIFICANT_DRIFT
                severity = SEVERITY_SIGNIFICANT
                drift_level = "severe"
                is_drifted = True
                interpretation = (
                    f"Significant distributional shift detected. PSI is {psi_score:.4f} (>= {PSI_SEVERE_THRESHOLD}) "
                    f"and KS test p-value is {ks_pval:.4e} (< {KS_P_VALUE_THRESHOLD}), indicating that the production "
                    f"feature density has diverged materially from the reference training baseline."
                )
            elif (
                psi_score >= PSI_MODERATE_THRESHOLD
                or ks_pval < KS_P_VALUE_THRESHOLD
                or js_div >= JS_MODERATE_THRESHOLD
            ):
                drift_status = STATUS_MODERATE_DRIFT
                severity = SEVERITY_MODERATE
                drift_level = "moderate"
                is_drifted = True
                interpretation = (
                    f"Moderate distributional shift observed (PSI={psi_score:.4f}, KS p={ks_pval:.4f}, JS={js_div:.4f}). "
                    f"The feature exhibits noticeable variance compared to baseline, which may warrant monitoring."
                )
            else:
                drift_status = STATUS_NO_DRIFT
                severity = SEVERITY_LOW
                drift_level = "none"
                is_drifted = False
                interpretation = (
                    f"No significant drift detected (PSI={psi_score:.4f} < {PSI_MODERATE_THRESHOLD}, "
                    f"KS p={ks_pval:.4f} >= {KS_P_VALUE_THRESHOLD}). Distribution conforms to baseline parameters."
                )

            # Granular Statistics for visual inspection
            ref_stats = {
                "mean": round(float(np.mean(ref_vals)), 2),
                "std": round(float(np.std(ref_vals)), 2),
                "median": round(float(np.median(ref_vals)), 2),
                "min": round(float(np.min(ref_vals)), 2),
                "q25": round(float(np.percentile(ref_vals, 25)), 2),
                "q75": round(float(np.percentile(ref_vals, 75)), 2),
                "max": round(float(np.max(ref_vals)), 2),
            }
            curr_stats = {
                "mean": round(float(np.mean(curr_vals)), 2),
                "std": round(float(np.std(curr_vals)), 2),
                "median": round(float(np.median(curr_vals)), 2),
                "min": round(float(np.min(curr_vals)), 2),
                "q25": round(float(np.percentile(curr_vals, 25)), 2),
                "q75": round(float(np.percentile(curr_vals, 75)), 2),
                "max": round(float(np.max(curr_vals)), 2),
            }

            res = FeatureDriftResult(
                feature=feat,
                feature_type="numerical",
                drift_metric="PSI & KS Test",
                metric_value=psi_score,
                p_value=ks_pval,
                severity=severity,
                interpretation=interpretation,
                drift_status=drift_status,
                psi_score=psi_score,
                ks_statistic=ks_stat,
                ks_p_value=ks_pval,
                js_divergence=js_div,
                wasserstein_distance=w_dist,
                is_drifted=is_drifted,
                drift_level=drift_level,
                message=interpretation
            )
            results.append(res)

            chart_data[feat] = {
                "type": "numerical",
                "psi_buckets": buckets,
                "ref_values": ref_vals[:500].tolist(),  # sample for boxplots/histograms
                "curr_values": curr_vals[:500].tolist(),
                "ref_stats": ref_stats,
                "curr_stats": curr_stats,
                "psi_score": psi_score,
                "ks_stat": ks_stat,
                "ks_pval": ks_pval,
                "js_div": js_div,
                "w_dist": w_dist,
            }

        for feat in self.categorical_features:
            if feat not in self.ref_df.columns or feat not in self.curr_df.columns:
                continue

            ref_series = self.ref_df[feat].dropna()
            curr_series = self.curr_df[feat].dropna()

            if len(ref_series) == 0 or len(curr_series) == 0:
                continue

            psi_score, chi2_stat, chi2_p, buckets, exp_probs, act_probs = calculate_categorical_psi(
                ref_series, curr_series
            )

            # Jensen-Shannon Divergence
            if len(exp_probs) > 0 and len(act_probs) > 0:
                js_div = round(float(jensenshannon(exp_probs, act_probs, base=2) ** 2), 4)
            else:
                js_div = 0.0

            # Determine Drift Status & Severity
            if (
                psi_score >= PSI_SEVERE_THRESHOLD
                or (chi2_p < CHI2_P_VALUE_THRESHOLD and psi_score >= PSI_MODERATE_THRESHOLD)
                or js_div >= JS_SEVERE_THRESHOLD
            ):
                drift_status = STATUS_SIGNIFICANT_DRIFT
                severity = SEVERITY_SIGNIFICANT
                drift_level = "severe"
                is_drifted = True
                interpretation = (
                    f"Significant categorical drift detected (PSI={psi_score:.4f} >= {PSI_SEVERE_THRESHOLD}, "
                    f"Chi2 p={chi2_p:.4e}, JS={js_div:.4f}). Category distributions have changed substantially."
                )
            elif (
                psi_score >= PSI_MODERATE_THRESHOLD
                or chi2_p < CHI2_P_VALUE_THRESHOLD
                or js_div >= JS_MODERATE_THRESHOLD
            ):
                drift_status = STATUS_MODERATE_DRIFT
                severity = SEVERITY_MODERATE
                drift_level = "moderate"
                is_drifted = True
                interpretation = (
                    f"Moderate categorical shift observed (PSI={psi_score:.4f}, Chi2 p={chi2_p:.4f}, JS={js_div:.4f}). "
                    f"Distribution exhibits noticeable variation compared to reference baseline."
                )
            else:
                drift_status = STATUS_NO_DRIFT
                severity = SEVERITY_LOW
                drift_level = "none"
                is_drifted = False
                interpretation = (
                    f"No significant drift detected (PSI={psi_score:.4f} < {PSI_MODERATE_THRESHOLD}, "
                    f"Chi2 p={chi2_p:.4f} >= {CHI2_P_VALUE_THRESHOLD}). Categorical frequencies align with baseline."
                )

            res = FeatureDriftResult(
                feature=feat,
                feature_type="categorical",
                drift_metric="PSI & Chi-Square",
                metric_value=psi_score,
                p_value=chi2_p,
                severity=severity,
                interpretation=interpretation,
                drift_status=drift_status,
                psi_score=psi_score,
                chi2_statistic=chi2_stat,
                chi2_p_value=chi2_p,
                js_divergence=js_div,
                is_drifted=is_drifted,
                drift_level=drift_level,
                message=interpretation
            )
            results.append(res)

            chart_data[feat] = {
                "type": "categorical",
                "categories": buckets,
                "psi_score": psi_score,
                "chi2_stat": chi2_stat,
                "chi2_p": chi2_p,
                "js_div": js_div,
            }

        # Calculate composite Feature Drift Score (0 - 100)
        total_feats = len(results)
        if total_feats == 0:
            return results, 100.0, {}, chart_data

        drift_score = 100.0
        significant_count = sum(1 for r in results if r.drift_status == STATUS_SIGNIFICANT_DRIFT)
        moderate_count = sum(1 for r in results if r.drift_status == STATUS_MODERATE_DRIFT)

        penalty = (significant_count * 25.0 + moderate_count * 12.0) * (8.0 / max(total_feats, 1))
        drift_score = max(0.0, min(100.0, round(100.0 - penalty, 1)))

        summary = {
            "total_features_evaluated": total_feats,
            "drifted_features_count": significant_count + moderate_count,
            "severe_drift_count": significant_count,
            "moderate_drift_count": moderate_count,
            "stable_features_count": total_feats - (significant_count + moderate_count),
            "feature_drift_score": drift_score,
            "overall_drift_status": (
                STATUS_SIGNIFICANT_DRIFT if significant_count > 0
                else (STATUS_MODERATE_DRIFT if moderate_count > 0 else STATUS_NO_DRIFT)
            )
        }

        return results, drift_score, summary, chart_data

"""
Explainability Engine using SHAP (SHapley Additive exPlanations).
Generates global feature importance, SHAP summary plot distributions,
local instance explanations, and correlates drift severity with feature importance.
Gracefully handles unsupported models with transparent explanations.
"""

import numpy as np
import pandas as pd
import shap
from typing import Dict, Any, List, Optional, Tuple
from core.schemas import FeatureDriftResult


class ShapEngine:
    """Manages SHAP explanations for tree-based and tabular scikit-learn models."""

    def __init__(self, model_pipeline: Any, feature_names: List[str], background_df: pd.DataFrame):
        self.pipeline = model_pipeline
        self.feature_names = feature_names
        self.background_df = background_df

    def _prepare_data(self, df: pd.DataFrame, sample_size: int = 150) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
        """Preprocesses a data sample and retrieves transformed feature names."""
        sample_df = df[self.feature_names].dropna().copy()
        if len(sample_df) > sample_size:
            sample_df = sample_df.sample(n=sample_size, random_state=42)

        if hasattr(self.pipeline, "named_steps") and "preprocessor" in self.pipeline.named_steps:
            preprocessor = self.pipeline.named_steps["preprocessor"]
            X_trans = preprocessor.transform(sample_df)
            try:
                feature_names_out = list(preprocessor.get_feature_names_out())
            except Exception:
                feature_names_out = [f"feat_{i}" for i in range(X_trans.shape[1])]
        else:
            X_trans = sample_df.values
            feature_names_out = self.feature_names

        return X_trans, feature_names_out, sample_df

    def compute_global_importance(
        self,
        test_df: pd.DataFrame,
        sample_size: int = 150
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        Calculates mean absolute SHAP values, SHAP summary plot data, and feature rankings.
        """
        X_test, trans_feat_names, raw_sample_df = self._prepare_data(test_df, sample_size=sample_size)
        classifier = self.pipeline.named_steps.get("classifier", self.pipeline) if hasattr(self.pipeline, "named_steps") else self.pipeline

        try:
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_test)

            # Handle binary classification shapes (list of arrays or 3D array)
            if isinstance(shap_values, list):
                sv = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                sv = shap_values[:, :, 1]
            else:
                sv = shap_values

            # Mean absolute SHAP per transformed feature
            mean_abs = np.mean(np.abs(sv), axis=0)

            # Aggregate transformed one-hot features back to original feature names
            aggregated_importance: Dict[str, float] = {f: 0.0 for f in self.feature_names}
            summary_points: List[Dict[str, Any]] = []

            for idx, trans_name in enumerate(trans_feat_names):
                matched_orig = None
                for orig_feat in self.feature_names:
                    if orig_feat in trans_name:
                        aggregated_importance[orig_feat] += float(mean_abs[idx])
                        matched_orig = orig_feat
                        break

                if not matched_orig and idx < len(self.feature_names):
                    matched_orig = self.feature_names[idx]
                    aggregated_importance[matched_orig] += float(mean_abs[idx])

                # Sample up to 60 points per transformed feature for the summary scatter plot
                if matched_orig:
                    step = max(1, len(X_test) // 50)
                    for sample_i in range(0, len(X_test), step):
                        summary_points.append({
                            "feature": matched_orig,
                            "shap_value": round(float(sv[sample_i, idx]), 4),
                            "sample_index": sample_i,
                        })

            # Normalize to relative importance (sum to 1.0)
            total_imp = sum(aggregated_importance.values())
            if total_imp > 0:
                normalized_importance = {
                    k: round(v / total_imp, 4) for k, v in aggregated_importance.items()
                }
            else:
                normalized_importance = {k: 0.0 for k in self.feature_names}

            sorted_imp = dict(sorted(normalized_importance.items(), key=lambda item: item[1], reverse=True))

            details = {
                "is_supported": True,
                "raw_mean_abs_shap": {k: round(v, 4) for k, v in aggregated_importance.items()},
                "transformed_feature_names": trans_feat_names,
                "sample_evaluated": len(X_test),
                "summary_points": summary_points[:300],  # bounded payload for visualization
            }

            return sorted_imp, details

        except Exception as e:
            # Check if model has standard feature_importances_ as a fallback or return unsupported
            if hasattr(classifier, "feature_importances_"):
                fi = classifier.feature_importances_
                fallback_imp = {}
                for idx, orig_feat in enumerate(self.feature_names):
                    fallback_imp[orig_feat] = round(float(fi[idx]) if idx < len(fi) else 0.0, 4)
                sorted_fallback = dict(sorted(fallback_imp.items(), key=lambda item: item[1], reverse=True))
                return sorted_fallback, {
                    "is_supported": False,
                    "explanation": f"TreeExplainer not directly supported for this estimator: {str(e)}. Displaying Scikit-Learn tree Gini importance as reference.",
                    "summary_points": []
                }
            else:
                return {}, {
                    "is_supported": False,
                    "explanation": f"SHAP TreeExplainer requires tree ensemble models (RandomForest, GradientBoosting, XGBoost). Current model: {type(classifier).__name__}.",
                    "summary_points": []
                }

    def compute_local_explanation(
        self,
        instance_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Calculates local SHAP attribution for an individual prediction instance.
        """
        X_inst, trans_feat_names, _ = self._prepare_data(instance_df, sample_size=1)
        classifier = self.pipeline.named_steps.get("classifier", self.pipeline) if hasattr(self.pipeline, "named_steps") else self.pipeline

        try:
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer.shap_values(X_inst)

            if isinstance(shap_values, list):
                sv = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                base_value = float(explainer.expected_value[1] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value)
            elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                sv = shap_values[0, :, 1]
                base_value = float(explainer.expected_value[1] if hasattr(explainer.expected_value, "__len__") else explainer.expected_value)
            else:
                sv = shap_values[0]
                base_value = float(explainer.expected_value)

            feature_contributions = []
            for name, val in zip(trans_feat_names, sv):
                feature_contributions.append({
                    "feature": name,
                    "shap_value": round(float(val), 4),
                    "impact": "Pushes Prediction Higher" if val > 0 else "Pushes Prediction Lower"
                })

            feature_contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

            return {
                "is_supported": True,
                "base_value": round(base_value, 4),
                "contributions": feature_contributions[:10]
            }
        except Exception as e:
            return {
                "is_supported": False,
                "error": f"Local SHAP explanation could not be computed: {str(e)}"
            }

    @staticmethod
    def correlate_drift_with_importance(
        drift_results: List[FeatureDriftResult],
        importance_dict: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Cross-references feature drift severity with SHAP model importance to identify
        which drifted features represent high-risk threats to model performance.
        """
        quadrant_data = []

        for dr in drift_results:
            feat = dr.feature
            importance = importance_dict.get(feat, 0.0)
            psi = dr.psi_score

            risk_index = round(float(importance * psi), 4)

            is_high_importance = importance >= 0.12
            is_high_drift = psi >= 0.10

            if is_high_importance and is_high_drift:
                quadrant = "CRITICAL RISK (High Drift & High Importance)"
                action = "Urgent: Model relies heavily on this feature which has drifted significantly."
            elif is_high_drift and not is_high_importance:
                quadrant = "LOW IMPACT DRIFT (High Drift & Low Importance)"
                action = "Monitor: Feature has drifted, but model importance is low."
            elif is_high_importance and not is_high_drift:
                quadrant = "KEY STABLE DRIVER (Low Drift & High Importance)"
                action = "Stable: Top predictive feature is operating safely."
            else:
                quadrant = "BENIGN (Low Drift & Low Importance)"
                action = "Safe: Feature is stable and low impact."

            quadrant_data.append({
                "feature": feat,
                "importance": importance,
                "psi_score": psi,
                "risk_index": risk_index,
                "drift_level": dr.drift_level,
                "drift_status": dr.drift_status,
                "severity": dr.severity,
                "quadrant": quadrant,
                "action": action
            })

        quadrant_data.sort(key=lambda x: x["risk_index"], reverse=True)
        return quadrant_data

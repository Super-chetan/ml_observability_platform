"""
Prediction engine for inference, probability calculation, and confidence extraction.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple


class Predictor:
    """Manages inference and extraction of predictions, probabilities, and confidence scores."""

    def __init__(self, model: Any, feature_names: List[str], target_column: Optional[str] = None):
        self.model = model
        self.feature_names = feature_names
        self.target_column = target_column

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts and prepares expected features for the model."""
        missing = [f for f in self.feature_names if f not in df.columns]
        if missing:
            raise ValueError(f"Input data is missing required model features: {', '.join(missing)}")

        X = df[self.feature_names].copy()

        # Handle NaNs for model inference without crashing if model pipeline doesn't have an internal imputer
        for col in X.columns:
            if X[col].isnull().any():
                if np.issubdtype(X[col].dtype, np.number):
                    fill_val = X[col].median()
                    if pd.isnull(fill_val):
                        fill_val = 0.0
                    X[col] = X[col].fillna(fill_val)
                else:
                    mode_val = X[col].mode()
                    fill_val = mode_val.iloc[0] if not mode_val.empty else "Missing"
                    X[col] = X[col].fillna(fill_val)

        return X

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Runs predictions and extracts:
        - predictions (classes)
        - probabilities (positive class probability or array)
        - confidences (max class probability)
        - entropy (prediction uncertainty)
        """
        X = self._prepare_features(df)

        try:
            raw_preds = self.model.predict(X)
        except Exception as e:
            raise RuntimeError(f"Model prediction failed: {str(e)}")

        has_proba = hasattr(self.model, "predict_proba")
        if has_proba:
            try:
                proba_matrix = self.model.predict_proba(X)
                # For binary classification, positive class probability is column 1
                if proba_matrix.shape[1] == 2:
                    prob_pos = proba_matrix[:, 1]
                    confidences = np.max(proba_matrix, axis=1)
                else:
                    prob_pos = proba_matrix[:, 0]
                    confidences = np.max(proba_matrix, axis=1)

                # Shannon Entropy: -sum(p * log(p)) with eps
                eps = 1e-12
                clipped_probs = np.clip(proba_matrix, eps, 1.0)
                entropy = -np.sum(clipped_probs * np.log(clipped_probs), axis=1)
            except Exception:
                has_proba = False
                prob_pos = np.array(raw_preds, dtype=float)
                confidences = np.ones(len(raw_preds))
                entropy = np.zeros(len(raw_preds))
        else:
            prob_pos = np.array(raw_preds, dtype=float)
            confidences = np.ones(len(raw_preds))
            entropy = np.zeros(len(raw_preds))

        return {
            "predictions": np.array(raw_preds),
            "probabilities": np.array(prob_pos),
            "confidences": np.array(confidences),
            "entropy": np.array(entropy),
            "has_probabilities": has_proba,
        }

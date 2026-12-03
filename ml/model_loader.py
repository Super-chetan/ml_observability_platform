"""
Safe model loader for scikit-learn models and pipelines (.joblib or .pkl).
"""

import joblib
from pathlib import Path
from typing import Any, Dict


class ModelLoader:
    """Handles loading and caching of ML models."""

    _cache: Dict[str, Any] = {}

    @classmethod
    def load_model(cls, model_path: str) -> Any:
        """Loads a model from disk with in-memory caching."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file does not exist at path: {model_path}")

        key = str(path.resolve())
        if key in cls._cache:
            return cls._cache[key]

        try:
            model = joblib.load(path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model file '{path.name}': {str(e)}")

        # Verify required methods
        if not hasattr(model, "predict"):
            raise ValueError(f"Loaded object from '{path.name}' does not implement the scikit-learn .predict() method.")

        cls._cache[key] = model
        return model

    @classmethod
    def clear_cache(cls):
        cls._cache.clear()

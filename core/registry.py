"""
Model and Dataset Registry management logic.
"""

import uuid
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from config.settings import REFERENCE_DATA_DIR, CURRENT_DATA_DIR
from core.database import DatabaseManager
from core.schemas import ModelMetadata, DatasetMetadata


class DatasetValidationResult:
    """Encapsulates results of dataset validation."""

    def __init__(self, is_valid: bool, errors: List[str] = None, warnings: List[str] = None, stats: Dict[str, Any] = None):
        self.is_valid = is_valid
        self.errors = errors or []
        self.warnings = warnings or []
        self.stats = stats or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }


class DatasetRegistry:
    """Manages dataset validation, versioning, storage, and lifecycle."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        expected_features: Optional[List[str]] = None,
        target_column: Optional[str] = None,
        allow_missing_target: bool = True
    ) -> DatasetValidationResult:
        """
        Validates DataFrame schema, features, missing values, duplicates, and types.
        """
        errors = []
        warnings = []
        stats = {}

        # 1. Row count check
        row_count = len(df)
        col_count = len(df.columns)
        stats["row_count"] = row_count
        stats["column_count"] = col_count

        if row_count == 0:
            errors.append("Dataset contains 0 rows. A valid dataset must have at least 1 row.")
            return DatasetValidationResult(is_valid=False, errors=errors, warnings=warnings, stats=stats)

        # 2. Check for duplicate column names
        if len(df.columns) != len(set(df.columns)):
            errors.append("Dataset contains duplicate column names.")

        # 3. Missing values summary
        total_missing = int(df.isnull().sum().sum())
        stats["missing_count"] = total_missing
        missing_pct = (total_missing / (row_count * col_count)) * 100 if row_count * col_count > 0 else 0
        stats["missing_percentage"] = round(missing_pct, 2)

        if missing_pct > 20.0:
            warnings.append(f"High missing value rate detected: {missing_pct:.1f}% of total cells are null.")

        # 4. Duplicate rows
        dup_rows = int(df.duplicated().sum())
        stats["duplicate_rows"] = dup_rows
        if dup_rows > 0:
            warnings.append(f"Dataset contains {dup_rows} duplicate rows.")

        # 5. Schema and expected features compatibility
        if expected_features:
            missing_features = [f for f in expected_features if f not in df.columns]
            if missing_features:
                errors.append(f"Missing required model features: {', '.join(missing_features)}")

            unexpected_features = [c for c in df.columns if c not in expected_features and c != target_column]
            if unexpected_features:
                warnings.append(f"Contains unexpected extra columns: {', '.join(unexpected_features)}")

        # 6. Target column check
        if target_column:
            if target_column in df.columns:
                stats["has_target"] = True
                stats["target_classes"] = df[target_column].dropna().unique().tolist()[:10]
            else:
                stats["has_target"] = False
                if not allow_missing_target:
                    errors.append(f"Target column '{target_column}' is missing from the dataset.")
                else:
                    warnings.append(f"Target column '{target_column}' is not present. Dataset will operate in Unsupervised Monitoring mode.")
        else:
            stats["has_target"] = False

        # Identify numerical and categorical features
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        if target_column:
            if target_column in num_cols:
                num_cols.remove(target_column)
            if target_column in cat_cols:
                cat_cols.remove(target_column)

        stats["numerical_features"] = num_cols
        stats["categorical_features"] = cat_cols

        is_valid = len(errors) == 0
        return DatasetValidationResult(is_valid=is_valid, errors=errors, warnings=warnings, stats=stats)

    def get_next_version(self, dataset_type: str) -> str:
        """Determines the next sequential version name (e.g. reference_v2)."""
        existing = self.db.list_datasets(dataset_type)
        prefix = f"{dataset_type}_v"
        max_v = 0
        for ds in existing:
            if ds.version.startswith(prefix):
                try:
                    num_part = int(ds.version[len(prefix):])
                    if num_part > max_v:
                        max_v = num_part
                except ValueError:
                    pass
        return f"{prefix}{max_v + 1}"

    def register_dataset_from_df(
        self,
        df: pd.DataFrame,
        name: str,
        filename: str,
        dataset_type: str,  # "reference" or "current"
        target_column: Optional[str] = None,
        is_active: bool = False,
        is_demo: bool = False,
        custom_version: Optional[str] = None
    ) -> DatasetMetadata:
        """Saves DataFrame as CSV and registers it in the database."""
        version = custom_version or self.get_next_version(dataset_type)
        dataset_id = f"ds_{uuid.uuid4().hex[:10]}"

        # Storage directory
        target_dir = REFERENCE_DATA_DIR if dataset_type == "reference" else CURRENT_DATA_DIR
        file_path = target_dir / f"{version}_{filename}"
        df.to_csv(file_path, index=False)

        # Extract features
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        if target_column:
            if target_column in num_cols:
                num_cols.remove(target_column)
            if target_column in cat_cols:
                cat_cols.remove(target_column)

        feature_names = [c for c in df.columns if c != target_column]

        metadata = DatasetMetadata(
            id=dataset_id,
            name=name,
            filename=filename,
            dataset_type=dataset_type,
            version=version,
            file_path=str(file_path),
            row_count=len(df),
            column_count=len(df.columns),
            feature_names=feature_names,
            numerical_features=num_cols,
            categorical_features=cat_cols,
            target_column=target_column if target_column in df.columns else None,
            missing_count=int(df.isnull().sum().sum()),
            is_active=is_active,
            is_demo=is_demo
        )

        self.db.register_dataset(metadata)
        if is_active:
            self.db.set_active_dataset(dataset_id, dataset_type)

        return metadata

    def load_dataset(self, dataset_id: str) -> pd.DataFrame:
        """Loads the dataset DataFrame from disk."""
        meta = self.db.get_dataset(dataset_id)
        if not meta:
            raise ValueError(f"Dataset with ID '{dataset_id}' not found in registry.")
        path = Path(meta.file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file '{path}' is missing on disk.")
        return pd.read_csv(path)

    def replace_active_dataset(self, dataset_id: str, dataset_type: str) -> bool:
        """Switches the active dataset for reference or current."""
        meta = self.db.get_dataset(dataset_id)
        if not meta:
            raise ValueError(f"Dataset '{dataset_id}' does not exist.")
        if meta.dataset_type != dataset_type:
            raise ValueError(f"Dataset '{dataset_id}' is a {meta.dataset_type} dataset, not {dataset_type}.")
        return self.db.set_active_dataset(dataset_id, dataset_type)

    def delete_dataset(self, dataset_id: str) -> Tuple[bool, str]:
        """
        Deletes a dataset. Historical monitoring runs are NOT deleted.
        """
        meta = self.db.get_dataset(dataset_id)
        if not meta:
            return False, f"Dataset '{dataset_id}' not found."

        if meta.is_active:
            return False, f"Cannot delete dataset '{meta.name}' ({meta.version}) because it is currently ACTIVE. Switch to another active dataset first."

        success = self.db.delete_dataset(dataset_id)
        if success:
            return True, f"Dataset '{meta.name}' ({meta.version}) successfully removed. Historical monitoring results have been preserved."
        return False, "Failed to delete dataset from registry."


class ModelRegistry:
    """Manages model metadata registration and retrieval."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def register_model(
        self,
        name: str,
        model_type: str,
        task_type: str,
        version: str,
        description: str,
        model_file_path: str,
        feature_names: List[str],
        target_column: Optional[str] = None,
        reference_dataset_id: Optional[str] = None,
        baseline_metrics: Optional[Dict[str, Any]] = None,
    ) -> ModelMetadata:
        model_id = f"model_{uuid.uuid4().hex[:10]}"
        model = ModelMetadata(
            id=model_id,
            name=name,
            model_type=model_type,
            task_type=task_type,
            version=version,
            description=description,
            model_file_path=model_file_path,
            feature_names=feature_names,
            target_column=target_column,
            reference_dataset_id=reference_dataset_id,
            baseline_metrics=baseline_metrics or {},
            status="active"
        )
        self.db.register_model(model)
        return model

    def get_model(self, model_id: str) -> Optional[ModelMetadata]:
        return self.db.get_model(model_id)

    def get_active_model(self) -> Optional[ModelMetadata]:
        return self.db.get_active_model()

    def list_models(self) -> List[ModelMetadata]:
        return self.db.list_models()

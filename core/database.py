"""
SQLite persistence layer for models, datasets, monitoring runs, and alerts.
"""

import sqlite3
import json
from typing import List, Optional, Dict, Any
from pathlib import Path
from config.settings import DATABASE_PATH
from core.schemas import ModelMetadata, DatasetMetadata, MonitoringRun, Alert


class DatabaseManager:
    """Manages SQLite connections and tables."""

    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = str(db_path)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        """Initializes tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Models table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                task_type TEXT NOT NULL,
                version TEXT NOT NULL,
                description TEXT,
                model_file_path TEXT NOT NULL,
                feature_names TEXT NOT NULL,
                target_column TEXT,
                reference_dataset_id TEXT,
                baseline_metrics TEXT,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
            );
            """)

            # Datasets table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                dataset_type TEXT NOT NULL,
                version TEXT NOT NULL,
                file_path TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                feature_names TEXT NOT NULL,
                numerical_features TEXT NOT NULL,
                categorical_features TEXT NOT NULL,
                target_column TEXT,
                missing_count INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            """)

            # Monitoring Runs table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                reference_dataset_id TEXT NOT NULL,
                current_dataset_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                health_score REAL NOT NULL,
                health_status TEXT NOT NULL,
                quality_score REAL NOT NULL,
                drift_score REAL NOT NULL,
                performance_score REAL,
                confidence_score REAL NOT NULL,
                details_json TEXT NOT NULL
            );
            """)

            # Alerts table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                severity TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                recommendation TEXT NOT NULL
            );
            """)

            conn.commit()

    # ========================================================
    # MODEL CRUD
    # ========================================================

    def register_model(self, model: ModelMetadata) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO models (
                id, name, model_type, task_type, version, description,
                model_file_path, feature_names, target_column,
                reference_dataset_id, baseline_metrics, created_at, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                model.id,
                model.name,
                model.model_type,
                model.task_type,
                model.version,
                model.description,
                model.model_file_path,
                json.dumps(model.feature_names),
                model.target_column,
                model.reference_dataset_id,
                json.dumps(model.baseline_metrics),
                model.created_at,
                model.status
            ))
            conn.commit()
            return True

    def get_model(self, model_id: str) -> Optional[ModelMetadata]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM models WHERE id = ?", (model_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_model(row)

    def get_active_model(self) -> Optional[ModelMetadata]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM models WHERE status = 'active' ORDER BY created_at DESC LIMIT 1")
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_model(row)

    def list_models(self) -> List[ModelMetadata]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM models ORDER BY created_at DESC")
            return [self._row_to_model(row) for row in cursor.fetchall()]

    def delete_model(self, model_id: str) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM models WHERE id = ?", (model_id,))
            conn.commit()
            return True

    def _row_to_model(self, row: sqlite3.Row) -> ModelMetadata:
        return ModelMetadata(
            id=row["id"],
            name=row["name"],
            model_type=row["model_type"],
            task_type=row["task_type"],
            version=row["version"],
            description=row["description"],
            model_file_path=row["model_file_path"],
            feature_names=json.loads(row["feature_names"]),
            target_column=row["target_column"],
            reference_dataset_id=row["reference_dataset_id"],
            baseline_metrics=json.loads(row["baseline_metrics"]) if row["baseline_metrics"] else {},
            created_at=row["created_at"],
            status=row["status"]
        )

    # ========================================================
    # DATASET CRUD
    # ========================================================

    def register_dataset(self, dataset: DatasetMetadata) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO datasets (
                id, name, filename, dataset_type, version, file_path,
                row_count, column_count, feature_names, numerical_features,
                categorical_features, target_column, missing_count,
                is_active, is_demo, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                dataset.id,
                dataset.name,
                dataset.filename,
                dataset.dataset_type,
                dataset.version,
                dataset.file_path,
                dataset.row_count,
                dataset.column_count,
                json.dumps(dataset.feature_names),
                json.dumps(dataset.numerical_features),
                json.dumps(dataset.categorical_features),
                dataset.target_column,
                dataset.missing_count,
                1 if dataset.is_active else 0,
                1 if dataset.is_demo else 0,
                dataset.created_at
            ))
            conn.commit()
            return True

    def get_dataset(self, dataset_id: str) -> Optional[DatasetMetadata]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_dataset(row)

    def get_active_dataset(self, dataset_type: str) -> Optional[DatasetMetadata]:
        """Returns the currently active dataset for given type ('reference' or 'current')."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM datasets WHERE dataset_type = ? AND is_active = 1 LIMIT 1",
                (dataset_type,)
            )
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_dataset(row)

    def set_active_dataset(self, dataset_id: str, dataset_type: str) -> bool:
        """Sets a dataset as active, deactivating any other of that type."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Deactivate all of this type
            cursor.execute(
                "UPDATE datasets SET is_active = 0 WHERE dataset_type = ?",
                (dataset_type,)
            )
            # Activate target
            cursor.execute(
                "UPDATE datasets SET is_active = 1 WHERE id = ?",
                (dataset_id,)
            )
            conn.commit()
            return True

    def list_datasets(self, dataset_type: Optional[str] = None) -> List[DatasetMetadata]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if dataset_type:
                cursor.execute("SELECT * FROM datasets WHERE dataset_type = ? ORDER BY created_at DESC", (dataset_type,))
            else:
                cursor.execute("SELECT * FROM datasets ORDER BY created_at DESC")
            return [self._row_to_dataset(row) for row in cursor.fetchall()]

    def delete_dataset(self, dataset_id: str) -> bool:
        """
        Deletes a dataset entry.
        IMPORTANT: Historical monitoring runs are strictly preserved!
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Retrieve file path first so caller can clean up if desired
            cursor.execute("SELECT file_path FROM datasets WHERE id = ?", (dataset_id,))
            row = cursor.fetchone()
            if row:
                file_path = row["file_path"]
                try:
                    p = Path(file_path)
                    if p.exists() and "demo" not in p.parts:
                        p.unlink()
                except Exception:
                    pass
            cursor.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            conn.commit()
            return True

    def _row_to_dataset(self, row: sqlite3.Row) -> DatasetMetadata:
        return DatasetMetadata(
            id=row["id"],
            name=row["name"],
            filename=row["filename"],
            dataset_type=row["dataset_type"],
            version=row["version"],
            file_path=row["file_path"],
            row_count=row["row_count"],
            column_count=row["column_count"],
            feature_names=json.loads(row["feature_names"]),
            numerical_features=json.loads(row["numerical_features"]),
            categorical_features=json.loads(row["categorical_features"]),
            target_column=row["target_column"],
            missing_count=row["missing_count"],
            is_active=bool(row["is_active"]),
            is_demo=bool(row["is_demo"]),
            created_at=row["created_at"]
        )

    # ========================================================
    # MONITORING RUNS & ALERTS
    # ========================================================

    def save_monitoring_run(self, run: MonitoringRun, alerts: List[Alert]) -> bool:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO monitoring_runs (
                id, model_id, reference_dataset_id, current_dataset_id,
                timestamp, health_score, health_status, quality_score,
                drift_score, performance_score, confidence_score, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run.id,
                run.model_id,
                run.reference_dataset_id,
                run.current_dataset_id,
                run.timestamp,
                run.health_score,
                run.health_status,
                run.quality_score,
                run.drift_score,
                run.performance_score,
                run.confidence_score,
                json.dumps(run.details_json)
            ))

            for alert in alerts:
                cursor.execute("""
                INSERT OR REPLACE INTO alerts (
                    id, run_id, model_id, timestamp, severity,
                    category, title, description, recommendation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    alert.id,
                    alert.run_id,
                    alert.model_id,
                    alert.timestamp,
                    alert.severity,
                    alert.category,
                    alert.title,
                    alert.description,
                    alert.recommendation
                ))

            conn.commit()
            return True

    def list_monitoring_runs(self, model_id: Optional[str] = None, limit: int = 50) -> List[MonitoringRun]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if model_id:
                cursor.execute(
                    "SELECT * FROM monitoring_runs WHERE model_id = ? ORDER BY timestamp DESC LIMIT ?",
                    (model_id, limit)
                )
            else:
                cursor.execute(
                    "SELECT * FROM monitoring_runs ORDER BY timestamp DESC LIMIT ?",
                    (limit,)
                )
            return [self._row_to_run(row) for row in cursor.fetchall()]

    def get_latest_monitoring_run(self, model_id: Optional[str] = None) -> Optional[MonitoringRun]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if model_id:
                cursor.execute(
                    "SELECT * FROM monitoring_runs WHERE model_id = ? ORDER BY timestamp DESC LIMIT 1",
                    (model_id,)
                )
            else:
                cursor.execute("SELECT * FROM monitoring_runs ORDER BY timestamp DESC LIMIT 1")
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_run(row)

    def get_monitoring_run(self, run_id: str) -> Optional[MonitoringRun]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM monitoring_runs WHERE id = ?", (run_id,))
            row = cursor.fetchone()
            if not row:
                return None
            return self._row_to_run(row)

    def list_alerts(self, run_id: Optional[str] = None, severity: Optional[str] = None) -> List[Alert]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM alerts WHERE 1=1"
            params: List[Any] = []
            if run_id:
                query += " AND run_id = ?"
                params.append(run_id)
            if severity:
                query += " AND severity = ?"
                params.append(severity)
            query += " ORDER BY timestamp DESC"
            cursor.execute(query, tuple(params))
            return [self._row_to_alert(row) for row in cursor.fetchall()]

    def _row_to_run(self, row: sqlite3.Row) -> MonitoringRun:
        return MonitoringRun(
            id=row["id"],
            model_id=row["model_id"],
            reference_dataset_id=row["reference_dataset_id"],
            current_dataset_id=row["current_dataset_id"],
            timestamp=row["timestamp"],
            health_score=row["health_score"],
            health_status=row["health_status"],
            quality_score=row["quality_score"],
            drift_score=row["drift_score"],
            performance_score=row["performance_score"],
            confidence_score=row["confidence_score"],
            details_json=json.loads(row["details_json"])
        )

    def _row_to_alert(self, row: sqlite3.Row) -> Alert:
        return Alert(
            id=row["id"],
            run_id=row["run_id"],
            model_id=row["model_id"],
            timestamp=row["timestamp"],
            severity=row["severity"],
            category=row["category"],
            title=row["title"],
            description=row["description"],
            recommendation=row["recommendation"]
        )

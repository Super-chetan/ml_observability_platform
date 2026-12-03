"""
Automated unit tests for Dataset Management and Model Registry.
Tests dataset validation, registration, versioning, replacement, and safe deletion.
Verifies historical monitoring records are preserved upon dataset deletion.
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import pandas as pd
from core.database import DatabaseManager
from core.registry import DatasetRegistry, ModelRegistry
from core.schemas import MonitoringRun, Alert


class TestRegistryAndPersistence(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.temp_dir) / "test_observability.db"
        self.db = DatabaseManager(self.db_path)
        self.dataset_reg = DatasetRegistry(self.db)
        self.model_reg = ModelRegistry(self.db)

        self.df = pd.DataFrame({
            "age": [20, 30, 40, 50],
            "tenure_months": [1, 12, 24, 36],
            "monthly_charges": [50.0, 75.0, 90.0, 110.0],
            "churn": [0, 1, 0, 1]
        })

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_dataset_validation(self):
        val = self.dataset_reg.validate_dataframe(
            df=self.df,
            expected_features=["age", "tenure_months", "monthly_charges"],
            target_column="churn"
        )
        self.assertTrue(val.is_valid)
        self.assertEqual(len(val.errors), 0)

        # Missing feature validation
        val_bad = self.dataset_reg.validate_dataframe(
            df=self.df,
            expected_features=["age", "unseen_feature"],
            target_column="churn"
        )
        self.assertFalse(val_bad.is_valid)
        self.assertTrue(any("unseen_feature" in err for err in val_bad.errors))

    def test_dataset_registration_and_versioning(self):
        ds1 = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Baseline 1",
            filename="data1.csv",
            dataset_type="reference",
            is_active=True
        )
        self.assertEqual(ds1.version, "reference_v1")
        self.assertTrue(ds1.is_active)

        ds2 = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Baseline 2",
            filename="data2.csv",
            dataset_type="reference",
            is_active=False
        )
        self.assertEqual(ds2.version, "reference_v2")
        self.assertFalse(ds2.is_active)

    def test_dataset_replacement(self):
        ds1 = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Production 1",
            filename="curr1.csv",
            dataset_type="current",
            is_active=True
        )
        ds2 = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Production 2",
            filename="curr2.csv",
            dataset_type="current",
            is_active=False
        )

        active = self.db.get_active_dataset("current")
        self.assertEqual(active.id, ds1.id)

        # Replace active dataset
        self.dataset_reg.replace_active_dataset(ds2.id, "current")
        new_active = self.db.get_active_dataset("current")
        self.assertEqual(new_active.id, ds2.id)

    def test_dataset_deletion_preserves_historical_runs(self):
        ds_ref = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Ref",
            filename="ref.csv",
            dataset_type="reference",
            is_active=True
        )
        ds_curr1 = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Curr 1",
            filename="curr1.csv",
            dataset_type="current",
            is_active=True
        )
        ds_curr2 = self.dataset_reg.register_dataset_from_df(
            df=self.df,
            name="Curr 2",
            filename="curr2.csv",
            dataset_type="current",
            is_active=False
        )

        # Record a monitoring run associated with ds_curr2
        run = MonitoringRun(
            id="run_test_123",
            model_id="model_dummy",
            reference_dataset_id=ds_ref.id,
            current_dataset_id=ds_curr2.id,
            timestamp="2026-10-10T20:00:00",
            health_score=88.5,
            health_status="HEALTHY",
            quality_score=95.0,
            drift_score=85.0,
            performance_score=90.0,
            confidence_score=92.0,
            details_json={"notes": "historical baseline test"}
        )
        self.db.save_monitoring_run(run, [])

        # Verify run exists
        saved_run = self.db.get_monitoring_run("run_test_123")
        self.assertIsNotNone(saved_run)

        # Try deleting active dataset -> should be rejected
        ok, msg = self.dataset_reg.delete_dataset(ds_curr1.id)
        self.assertFalse(ok)

        # Delete inactive dataset ds_curr2
        ok2, msg2 = self.dataset_reg.delete_dataset(ds_curr2.id)
        self.assertTrue(ok2)

        # Dataset is gone from registry
        self.assertIsNone(self.db.get_dataset(ds_curr2.id))

        # IMPORTANT: Historical monitoring run is STILL completely intact!
        hist_run = self.db.get_monitoring_run("run_test_123")
        self.assertIsNotNone(hist_run)
        self.assertEqual(hist_run.health_score, 88.5)
        self.assertEqual(hist_run.current_dataset_id, ds_curr2.id)


if __name__ == "__main__":
    unittest.main()

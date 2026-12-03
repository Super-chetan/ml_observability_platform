"""
Deterministic demonstration datasets and models for Customer Churn classification.
All data generation and model training is deterministic and produces real calculated metrics.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)

from config.settings import DEMO_DATA_DIR, REFERENCE_DATA_DIR, CURRENT_DATA_DIR
from core.database import DatabaseManager
from core.registry import DatasetRegistry, ModelRegistry


NUMERICAL_FEATURES = ["age", "tenure_months", "monthly_charges", "total_charges", "support_tickets"]
CATEGORICAL_FEATURES = ["contract_type", "payment_method", "paperless_billing"]
FEATURE_NAMES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "churn"


def generate_reference_data(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates deterministic reference dataset representing production baseline.
    """
    rng = np.random.RandomState(seed)

    age = rng.randint(18, 72, size=n_samples)
    tenure = rng.randint(1, 60, size=n_samples)
    monthly_charges = np.round(rng.uniform(25.0, 95.0, size=n_samples), 2)
    total_charges = np.round(tenure * monthly_charges + rng.normal(0, 15, size=n_samples), 2)
    total_charges = np.clip(total_charges, 20.0, None)
    support_tickets = rng.poisson(lam=1.5, size=n_samples)
    support_tickets = np.clip(support_tickets, 0, 8)

    contracts = rng.choice(["Month-to-month", "One year", "Two year"], p=[0.55, 0.25, 0.20], size=n_samples)
    payments = rng.choice(["Electronic check", "Credit card", "Bank transfer"], p=[0.40, 0.35, 0.25], size=n_samples)
    paperless = rng.choice(["Yes", "No"], p=[0.60, 0.40], size=n_samples)

    # Realistic churn log-odds formula
    contract_weight = np.where(contracts == "Month-to-month", 1.2, np.where(contracts == "One year", -0.4, -1.2))
    payment_weight = np.where(payments == "Electronic check", 0.6, -0.3)
    paperless_weight = np.where(paperless == "Yes", 0.3, -0.2)

    log_odds = (
        -2.0
        + 0.02 * (monthly_charges - 60.0)
        - 0.04 * (tenure - 25.0)
        + 0.45 * (support_tickets - 1.5)
        + contract_weight
        + payment_weight
        + paperless_weight
        + rng.normal(0, 0.4, size=n_samples)
    )

    probs = 1.0 / (1.0 + np.exp(-log_odds))
    churn = (rng.uniform(0, 1, size=n_samples) < probs).astype(int)

    df = pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_tickets": support_tickets,
        "contract_type": contracts,
        "payment_method": payments,
        "paperless_billing": paperless,
        "churn": churn
    })
    return df


def generate_current_v1_normal(n_samples: int = 1000, seed: int = 101) -> pd.DataFrame:
    """
    Week 1 production data: minimal drift, model operates normally.
    """
    rng = np.random.RandomState(seed)

    age = rng.randint(18, 72, size=n_samples)
    tenure = rng.randint(1, 60, size=n_samples)
    monthly_charges = np.round(rng.uniform(25.0, 95.0, size=n_samples), 2)
    total_charges = np.round(tenure * monthly_charges + rng.normal(0, 15, size=n_samples), 2)
    total_charges = np.clip(total_charges, 20.0, None)
    support_tickets = rng.poisson(lam=1.5, size=n_samples)
    support_tickets = np.clip(support_tickets, 0, 8)

    contracts = rng.choice(["Month-to-month", "One year", "Two year"], p=[0.54, 0.26, 0.20], size=n_samples)
    payments = rng.choice(["Electronic check", "Credit card", "Bank transfer"], p=[0.39, 0.36, 0.25], size=n_samples)
    paperless = rng.choice(["Yes", "No"], p=[0.61, 0.39], size=n_samples)

    contract_weight = np.where(contracts == "Month-to-month", 1.2, np.where(contracts == "One year", -0.4, -1.2))
    payment_weight = np.where(payments == "Electronic check", 0.6, -0.3)
    paperless_weight = np.where(paperless == "Yes", 0.3, -0.2)

    log_odds = (
        -2.0
        + 0.02 * (monthly_charges - 60.0)
        - 0.04 * (tenure - 25.0)
        + 0.45 * (support_tickets - 1.5)
        + contract_weight
        + payment_weight
        + paperless_weight
        + rng.normal(0, 0.4, size=n_samples)
    )

    probs = 1.0 / (1.0 + np.exp(-log_odds))
    churn = (rng.uniform(0, 1, size=n_samples) < probs).astype(int)

    return pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_tickets": support_tickets,
        "contract_type": contracts,
        "payment_method": payments,
        "paperless_billing": paperless,
        "churn": churn
    })


def generate_current_v2_drifted(n_samples: int = 1000, seed: int = 202) -> pd.DataFrame:
    """
    Month 3 production data: significant feature drift and prediction drift.
    - Pricing increase (+30% monthly charges)
    - Service degradation (+support tickets)
    - Contract shift (80% month-to-month)
    """
    rng = np.random.RandomState(seed)

    age = rng.randint(18, 72, size=n_samples)
    tenure = rng.randint(1, 45, size=n_samples)  # Newer customer cohort
    # Inflation / price hike: shifted from (25-95) to (55-135)
    monthly_charges = np.round(rng.uniform(55.0, 135.0, size=n_samples), 2)
    total_charges = np.round(tenure * monthly_charges + rng.normal(0, 20, size=n_samples), 2)
    total_charges = np.clip(total_charges, 30.0, None)
    # Higher ticket frequency due to outages
    support_tickets = rng.poisson(lam=3.8, size=n_samples)
    support_tickets = np.clip(support_tickets, 0, 10)

    # Shifted to high Month-to-month
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], p=[0.80, 0.12, 0.08], size=n_samples)
    payments = rng.choice(["Electronic check", "Credit card", "Bank transfer"], p=[0.55, 0.25, 0.20], size=n_samples)
    paperless = rng.choice(["Yes", "No"], p=[0.75, 0.25], size=n_samples)

    contract_weight = np.where(contracts == "Month-to-month", 1.2, np.where(contracts == "One year", -0.4, -1.2))
    payment_weight = np.where(payments == "Electronic check", 0.6, -0.3)
    paperless_weight = np.where(paperless == "Yes", 0.3, -0.2)

    log_odds = (
        -1.8
        + 0.025 * (monthly_charges - 60.0)
        - 0.035 * (tenure - 25.0)
        + 0.50 * (support_tickets - 1.5)
        + contract_weight
        + payment_weight
        + paperless_weight
        + rng.normal(0, 0.5, size=n_samples)
    )

    probs = 1.0 / (1.0 + np.exp(-log_odds))
    churn = (rng.uniform(0, 1, size=n_samples) < probs).astype(int)

    return pd.DataFrame({
        "age": age,
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_tickets": support_tickets,
        "contract_type": contracts,
        "payment_method": payments,
        "paperless_billing": paperless,
        "churn": churn
    })


def generate_current_v3_corrupted(n_samples: int = 1000, seed: int = 303) -> pd.DataFrame:
    """
    Month 6 production data: Data quality defects, schema noise, and extreme degradation.
    - 8% missing values in monthly_charges and total_charges
    - Outlier spikes in age (140, 999) and negative monthly charges (-45.0)
    - Unseen category in contract_type ('Lifetime VIP')
    """
    rng = np.random.RandomState(seed)
    df = generate_current_v2_drifted(n_samples, seed=seed)

    # 1. Inject missing values
    missing_indices_1 = rng.choice(n_samples, size=int(0.08 * n_samples), replace=False)
    df.loc[missing_indices_1, "monthly_charges"] = np.nan

    missing_indices_2 = rng.choice(n_samples, size=int(0.06 * n_samples), replace=False)
    df.loc[missing_indices_2, "total_charges"] = np.nan

    # 2. Inject extreme numeric outliers & invalid values
    outlier_indices = rng.choice(n_samples, size=15, replace=False)
    df.loc[outlier_indices[:8], "age"] = 999
    df.loc[outlier_indices[8:], "monthly_charges"] = -45.0

    # 3. Inject unseen categorical values
    cat_indices = rng.choice(n_samples, size=25, replace=False)
    df.loc[cat_indices, "contract_type"] = "Lifetime VIP"

    return df


def train_and_save_demo_model(ref_df: pd.DataFrame, model_path: Path) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Trains a real scikit-learn RandomForest pipeline and computes actual baseline metrics.
    """
    X = ref_df[FEATURE_NAMES]
    y = ref_df[TARGET_COLUMN]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])

    pipeline.fit(X, y)

    # Real baseline calculations
    y_pred = pipeline.predict(X)
    y_proba = pipeline.predict_proba(X)[:, 1]

    baseline_metrics = {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "sample_count": len(y),
        "positive_class_ratio": round(float(np.mean(y)), 4)
    }

    joblib.dump(pipeline, model_path)
    return pipeline, baseline_metrics


def setup_demo_environment(db: DatabaseManager) -> None:
    """
    Initializes demo datasets and demo model in database if not already present.
    """
    dataset_reg = DatasetRegistry(db)
    model_reg = ModelRegistry(db)

    # 1. Generate & save Reference Dataset
    ref_df = generate_reference_data(n_samples=2000, seed=42)
    ref_file = DEMO_DATA_DIR / "reference_v1_churn_baseline.csv"
    ref_df.to_csv(ref_file, index=False)

    # Check if reference dataset is registered
    existing_ref = [d for d in db.list_datasets("reference") if d.is_demo]
    if not existing_ref:
        ref_meta = dataset_reg.register_dataset_from_df(
            df=ref_df,
            name="Customer Churn Baseline (Reference)",
            filename="reference_v1_churn_baseline.csv",
            dataset_type="reference",
            target_column=TARGET_COLUMN,
            is_active=True,
            is_demo=True,
            custom_version="reference_v1"
        )
    else:
        ref_meta = existing_ref[0]

    # 2. Train and save model
    model_path = DEMO_DATA_DIR / "churn_random_forest.joblib"
    if not model_path.exists():
        _, baseline_metrics = train_and_save_demo_model(ref_df, model_path)
    else:
        # Load and compute baseline metrics
        model = joblib.load(model_path)
        X = ref_df[FEATURE_NAMES]
        y = ref_df[TARGET_COLUMN]
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]
        baseline_metrics = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y, y_proba)), 4),
            "brier_score": round(float(brier_score_loss(y, y_proba)), 4),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
            "sample_count": len(y),
            "positive_class_ratio": round(float(np.mean(y)), 4)
        }

    # Register model if not present
    existing_models = [m for m in db.list_models() if m.name == "Customer Churn Random Forest"]
    if not existing_models:
        model_reg.register_model(
            name="Customer Churn Random Forest",
            model_type="RandomForestClassifier (Scikit-Learn Pipeline)",
            task_type="classification",
            version="1.0.0",
            description="Predicts customer churn probability based on tenure, service usage, contracts, and payment patterns.",
            model_file_path=str(model_path),
            feature_names=FEATURE_NAMES,
            target_column=TARGET_COLUMN,
            reference_dataset_id=ref_meta.id,
            baseline_metrics=baseline_metrics
        )

    # 3. Register Current Datasets
    existing_curr = [d for d in db.list_datasets("current") if d.is_demo]
    if not existing_curr:
        # Current v1: Normal
        curr_v1_df = generate_current_v1_normal(n_samples=1000, seed=101)
        dataset_reg.register_dataset_from_df(
            df=curr_v1_df,
            name="Production Traffic - Week 1 (Normal)",
            filename="current_v1_normal.csv",
            dataset_type="current",
            target_column=TARGET_COLUMN,
            is_active=True,
            is_demo=True,
            custom_version="current_v1"
        )

        # Current v2: Drifted
        curr_v2_df = generate_current_v2_drifted(n_samples=1000, seed=202)
        dataset_reg.register_dataset_from_df(
            df=curr_v2_df,
            name="Production Traffic - Month 3 (Feature & Prediction Drift)",
            filename="current_v2_drifted.csv",
            dataset_type="current",
            target_column=TARGET_COLUMN,
            is_active=False,
            is_demo=True,
            custom_version="current_v2"
        )

        # Current v3: Corrupted
        curr_v3_df = generate_current_v3_corrupted(n_samples=1000, seed=303)
        dataset_reg.register_dataset_from_df(
            df=curr_v3_df,
            name="Production Traffic - Month 6 (Data Quality Issues & Degradation)",
            filename="current_v3_corrupted.csv",
            dataset_type="current",
            target_column=TARGET_COLUMN,
            is_active=False,
            is_demo=True,
            custom_version="current_v3"
        )

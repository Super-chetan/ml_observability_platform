"""
Model Registry Dashboard: View registered models, baseline metrics,
feature schemas, and register new scikit-learn models.
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from core.database import DatabaseManager
from core.registry import ModelRegistry
from ml.model_loader import ModelLoader


def render_model_registry_page(db: DatabaseManager):
    st.title("Model Registry & Baseline Metadata")
    st.caption("Centralized Catalog for Deployed Machine Learning Models, Artifacts, and Training Baselines")

    model_reg = ModelRegistry(db)
    models = model_reg.list_models()

    if not models:
        st.info("No models currently registered in the registry.")
        return

    # Registered Models Overview
    st.subheader("1. Registered Models Catalog")

    df_models = pd.DataFrame([
        {
            "Model Name": m.name,
            "Version": m.version,
            "Task": m.task_type.capitalize(),
            "Type": m.model_type,
            "Features Count": len(m.feature_names),
            "Target Column": m.target_column or "N/A",
            "Baseline F1": m.baseline_metrics.get("f1", "N/A"),
            "Baseline Accuracy": m.baseline_metrics.get("accuracy", "N/A"),
            "Status": m.status.upper(),
            "Created": m.created_at[:10],
        }
        for m in models
    ])
    st.dataframe(df_models, use_container_width=True, hide_index=True)

    st.divider()

    # Active Model Inspector
    st.subheader("2. Detailed Model Profile & Baseline Metrics")

    model_options = {f"{m.name} (v{m.version})": m.id for m in models}
    selected_label = st.selectbox("Select Model to Inspect", list(model_options.keys()))
    selected_model = db.get_model(model_options[selected_label])

    if selected_model:
        col_m1, col_m2 = st.columns([1.5, 1.5])
        with col_m1:
            st.markdown(f"**Description:** {selected_model.description}")
            st.markdown(f"**Artifact File Path:** `{selected_model.model_file_path}`")
            st.markdown(f"**Model Architecture:** `{selected_model.model_type}`")
            st.markdown(f"**Target Column:** `{selected_model.target_column}`")
            st.markdown(f"**Registered Features ({len(selected_model.feature_names)}):**")
            st.code(", ".join(selected_model.feature_names), language="text")

        with col_m2:
            st.markdown("**Calculated Training/Validation Baseline Metrics:**")
            bm = selected_model.baseline_metrics
            if bm:
                df_bm = pd.DataFrame([
                    {"Metric": "Accuracy", "Value": bm.get("accuracy")},
                    {"Metric": "F1 Score", "Value": bm.get("f1")},
                    {"Metric": "Precision", "Value": bm.get("precision")},
                    {"Metric": "Recall", "Value": bm.get("recall")},
                    {"Metric": "ROC-AUC", "Value": bm.get("roc_auc")},
                    {"Metric": "Brier Score Loss", "Value": bm.get("brier_score")},
                    {"Metric": "Baseline Samples", "Value": bm.get("sample_count")},
                ])
                st.dataframe(df_bm, use_container_width=True, hide_index=True)

    st.divider()

    # Model Registration Guide
    st.subheader("3. Model Compatibility & Registration Guide")
    st.markdown("""
    The platform accepts any **scikit-learn compatible estimator or pipeline** serialized as `.joblib` or `.pkl`.
    To ensure seamless observability:
    - The model object must implement `.predict()` and optionally `.predict_proba()`.
    - Pipelines combining preprocessing (e.g., `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`) with an estimator are natively supported.
    - Global and local SHAP explainability is automatically activated for tree-based models and ensembles (`RandomForestClassifier`, `GradientBoostingClassifier`, `ExtraTreesClassifier`, etc.).
    """)

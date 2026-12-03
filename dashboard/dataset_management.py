"""
Dataset Management Dashboard: Upload, validate, replace, delete, and version datasets.
Guarantees historical monitoring records are strictly preserved during dataset operations.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any, List
from core.database import DatabaseManager
from core.registry import DatasetRegistry


def render_dataset_management_page(db: DatabaseManager):
    st.title("Dataset Management & Version Control")
    st.caption("Manage Reference Baselines and Current Production Datasets with Schema Validation and Versioning")

    registry = DatasetRegistry(db)
    active_model = db.get_active_model()
    expected_features = active_model.feature_names if active_model else None
    target_column = active_model.target_column if active_model else None

    # Section 1: Active Datasets & Switcher
    st.subheader("1. Active Operational Datasets")

    active_ref = db.get_active_dataset("reference")
    active_curr = db.get_active_dataset("current")

    all_refs = db.list_datasets("reference")
    all_currs = db.list_datasets("current")

    col_ref, col_curr = st.columns(2)

    with col_ref:
        st.markdown("**Active Reference Baseline:**")
        if active_ref:
            st.info(f"**{active_ref.name}** (`{active_ref.version}`)\n- Rows: {active_ref.row_count} | Features: {len(active_ref.feature_names)}\n- Target: `{active_ref.target_column}` | Missing: {active_ref.missing_count}")
        else:
            st.warning("No active reference dataset selected.")

        if len(all_refs) > 1:
            ref_options = {f"{r.name} ({r.version})": r.id for r in all_refs}
            selected_ref_label = st.selectbox(
                "Switch Active Reference Dataset",
                list(ref_options.keys()),
                index=list(ref_options.values()).index(active_ref.id) if active_ref and active_ref.id in ref_options.values() else 0
            )
            if st.button("Activate Selected Reference"):
                registry.replace_active_dataset(ref_options[selected_ref_label], "reference")
                st.success(f"Switched active reference to {selected_ref_label}!")
                st.rerun()

    with col_curr:
        st.markdown("**Active Current Production Dataset:**")
        if active_curr:
            demo_tag = " [DEMO DATA]" if active_curr.is_demo else ""
            st.info(f"**{active_curr.name}** (`{active_curr.version}`){demo_tag}\n- Rows: {active_curr.row_count} | Features: {len(active_curr.feature_names)}\n- Target: `{active_curr.target_column}` | Missing: {active_curr.missing_count}")
        else:
            st.warning("No active current dataset selected.")

        if len(all_currs) > 1:
            curr_options = {f"{c.name} ({c.version})": c.id for c in all_currs}
            selected_curr_label = st.selectbox(
                "Switch Active Production Dataset",
                list(curr_options.keys()),
                index=list(curr_options.values()).index(active_curr.id) if active_curr and active_curr.id in curr_options.values() else 0
            )
            if st.button("Activate Selected Production"):
                registry.replace_active_dataset(curr_options[selected_curr_label], "current")
                st.success(f"Switched active production dataset to {selected_curr_label}!")
                st.rerun()

    st.divider()

    # Section 2: Upload and Validate New CSV
    st.subheader("2. Upload & Validate Custom Dataset")
    st.caption("Upload a new CSV file. The system validates schema, required columns, and missing values before registration.")

    uploaded_file = st.file_uploader("Select CSV File", type=["csv"])

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            st.write(f"Preview of uploaded file (`{uploaded_file.name}`, {len(df_upload)} rows, {len(df_upload.columns)} columns):")
            st.dataframe(df_upload.head(4), use_container_width=True)

            col_u1, col_u2, col_u3 = st.columns(3)
            with col_u1:
                ds_type = st.selectbox("Assign Dataset Role", ["current", "reference"], format_func=lambda x: "Current / Production Dataset" if x == "current" else "Reference Baseline Dataset")
            with col_u2:
                ds_name = st.text_input("Dataset Display Name", value=uploaded_file.name.replace(".csv", "").replace("_", " ").title())
            with col_u3:
                set_as_active = st.checkbox("Set as Active Dataset immediately", value=True)

            # Pre-registration Validation
            val_result = registry.validate_dataframe(
                df=df_upload,
                expected_features=expected_features,
                target_column=target_column,
                allow_missing_target=(ds_type == "current")
            )

            st.markdown("### Pre-Registration Validation Report")
            if val_result.is_valid:
                st.success("✅ **Dataset Schema Validated**: Compatible with active model structure.")
            else:
                st.error("❌ **Validation Failed**: Dataset has schema discrepancies.")
                for err in val_result.errors:
                    st.write(f"- 🔴 {err}")

            if val_result.warnings:
                for w in val_result.warnings:
                    st.warning(f"- ⚠️ {w}")

            if val_result.is_valid:
                if st.button("Register & Save Dataset", type="primary"):
                    new_meta = registry.register_dataset_from_df(
                        df=df_upload,
                        name=ds_name,
                        filename=uploaded_file.name,
                        dataset_type=ds_type,
                        target_column=target_column,
                        is_active=set_as_active,
                        is_demo=False
                    )
                    st.success(f"Dataset successfully registered as `{new_meta.version}` (ID: {new_meta.id})!")
                    st.rerun()

        except Exception as e:
            st.error(f"Error parsing uploaded file: {str(e)}")

    st.divider()

    # Section 3: Registered Datasets Inventory & Safe Deletion
    st.subheader("3. Registered Datasets Catalog & Lifecycle")

    all_datasets = db.list_datasets()
    if all_datasets:
        df_inv = pd.DataFrame([
            {
                "ID": d.id,
                "Name": d.name,
                "Type": d.dataset_type.capitalize(),
                "Version": d.version,
                "Active": "🟢 ACTIVE" if d.is_active else "⚪ Inactive",
                "Demo": "Yes (Demo)" if d.is_demo else "Custom Upload",
                "Rows": d.row_count,
                "Columns": d.column_count,
                "Missing Cells": d.missing_count,
                "Registered": d.created_at[:19].replace("T", " "),
            }
            for d in all_datasets
        ])
        st.dataframe(df_inv, use_container_width=True, hide_index=True)

        st.markdown("#### Safe Dataset Deletion")
        st.caption("Deleting a dataset removes its physical file and registry metadata. Historical monitoring runs are strictly retained.")

        deletable_ds = [d for d in all_datasets if not d.is_active]
        if deletable_ds:
            del_options = {f"{d.name} ({d.version}) [{d.dataset_type}]": d.id for d in deletable_ds}
            selected_to_delete = st.selectbox("Select Inactive Dataset to Delete", list(del_options.keys()))

            confirm_del = st.checkbox(f"Confirm permanent deletion of '{selected_to_delete}'")
            if st.button("Delete Dataset", type="secondary", disabled=not confirm_del):
                ds_id_to_del = del_options[selected_to_delete]
                success, msg = registry.delete_dataset(ds_id_to_del)
                if success:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
        else:
            st.info("No inactive datasets available to delete. Active datasets cannot be deleted.")

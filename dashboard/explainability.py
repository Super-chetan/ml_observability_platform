"""
Model Explainability Dashboard: Global SHAP importance, SHAP summary plot distributions,
local instance attribution for selected predictions, and the Drift-Importance Risk Matrix.
Gracefully handles unsupported models with transparent explanations.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any
from dashboard.ui_components import render_metric_card
from core.database import DatabaseManager
from core.registry import DatasetRegistry
from ml.model_loader import ModelLoader
from explainability.shap_engine import ShapEngine


def render_explainability_page(db: DatabaseManager):
    st.title("Model Explainability & Drift-Risk Matrix")
    st.caption("SHAP Feature Importance Intersected with Drift Intelligence for Risk-Weighted Observability")

    latest_run = db.get_latest_monitoring_run()
    if not latest_run:
        st.info("No monitoring run data available. Please run an audit from the Dashboard.")
        return

    data = latest_run.details_json
    global_imp = data.get("global_importance", {})
    shap_details = data.get("shap_details", {})
    risk_matrix = data.get("risk_matrix", [])
    is_supported = shap_details.get("is_supported", True)

    if not is_supported:
        st.warning(f"⚠️ **SHAP Explainability Notice:** {shap_details.get('explanation', 'Model architecture does not support TreeExplainer.')}")
        st.markdown("""
        **Why is TreeExplainer not available for this model?**
        - SHAP `TreeExplainer` is specialized for decision tree and ensemble architectures (`RandomForestClassifier`, `GradientBoostingClassifier`, `XGBoost`, `LightGBM`).
        - If using linear models, neural networks, or nearest neighbors, surrogate explanations or model-agnostic kernel approximations are required.
        """)
        return

    # Section 1: Global Feature Importance & SHAP Summary Plot
    st.subheader("1. Global Feature Importance (SHAP)")

    col_bar, col_summary = st.columns([1.2, 1.8])

    with col_bar:
        if global_imp:
            df_imp = pd.DataFrame([
                {"Feature": k, "Importance %": v * 100}
                for k, v in global_imp.items()
            ])
            fig_imp = px.bar(
                df_imp,
                x="Importance %",
                y="Feature",
                orientation="h",
                title="Relative Model Attribution (% SHAP Weight)",
                color="Importance %",
                color_continuous_scale="Purples"
            )
            fig_imp.update_layout(
                height=340,
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "#f8fafc"}
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with col_summary:
        summary_points = shap_details.get("summary_points", [])
        if summary_points:
            df_pts = pd.DataFrame(summary_points)
            fig_pts = px.strip(
                df_pts,
                x="shap_value",
                y="feature",
                orientation="h",
                color="shap_value",
                color_continuous_scale="RdBu_r",
                title="SHAP Value Distribution Across Inferences (Impact Spread)"
            )
            fig_pts.add_vline(x=0.0, line_dash="dash", line_color="#94a3b8")
            fig_pts.update_layout(
                height=340,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "#f8fafc"}
            )
            st.plotly_chart(fig_pts, use_container_width=True)
        else:
            st.info("SHAP summary distribution is ready to generate on next full audit run.")

    st.divider()

    # Section 2: Drift-Importance Risk Quadrant Matrix
    st.subheader("2. Observability Drift-Importance Risk Quadrant Matrix")
    st.caption("Risk Index = SHAP Importance × PSI Drift Score. Identifies features that pose the highest threat to model predictions.")

    if risk_matrix:
        col_quad, col_rtable = st.columns([1.6, 1.4])

        with col_quad:
            df_risk = pd.DataFrame(risk_matrix)
            fig_quad = px.scatter(
                df_risk,
                x="psi_score",
                y="importance",
                color="quadrant",
                text="feature",
                size=[max(0.01, r["risk_index"]) * 220 for r in risk_matrix],
                title="Drift vs Importance Risk Matrix",
                labels={"psi_score": "Feature Drift (PSI)", "importance": "SHAP Importance Ratio"},
                color_discrete_map={
                    "CRITICAL RISK (High Drift & High Importance)": "#ef4444",
                    "LOW IMPACT DRIFT (High Drift & Low Importance)": "#f59e0b",
                    "KEY STABLE DRIVER (Low Drift & High Importance)": "#38bdf8",
                    "BENIGN (Low Drift & Low Importance)": "#10b981"
                }
            )
            fig_quad.add_vline(x=0.10, line_dash="dash", line_color="#94a3b8")
            fig_quad.add_hline(y=0.12, line_dash="dash", line_color="#94a3b8")
            fig_quad.update_traces(textposition="top center")
            fig_quad.update_layout(
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "#f8fafc"},
                legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_quad, use_container_width=True)

        with col_rtable:
            df_risk_table = pd.DataFrame([
                {
                    "Feature": r["feature"],
                    "SHAP Imp": f"{r['importance']*100:.1f}%",
                    "PSI": f"{r['psi_score']:.4f}",
                    "Risk Index": f"{r['risk_index']:.4f}",
                    "Quadrant": r["quadrant"].split(" ")[0],
                }
                for r in risk_matrix
            ])
            st.dataframe(df_risk_table, use_container_width=True, hide_index=True)

    st.divider()

    # Section 3: Selected Prediction Explanation (Local SHAP)
    st.subheader("3. Selected Prediction Explanation (Local SHAP)")
    st.caption("Inspect how specific feature values drive an individual customer's prediction.")

    dataset_reg = DatasetRegistry(db)
    active_curr = db.get_active_dataset("current")
    active_model = db.get_active_model()

    if active_curr and active_model:
        try:
            curr_df = dataset_reg.load_dataset(active_curr.id)
            model = ModelLoader.load_model(active_model.model_file_path)

            sample_idx = st.number_input("Select Production Row Index to Explain", min_value=0, max_value=len(curr_df)-1, value=0, step=1)
            instance_row = curr_df.iloc[[sample_idx]]

            shap_eng = ShapEngine(model, active_model.feature_names, curr_df)
            local_exp = shap_eng.compute_local_explanation(instance_row)

            if local_exp.get("is_supported", True) and "contributions" in local_exp:
                c_row, c_chart = st.columns([1, 2])
                with c_row:
                    st.markdown(f"**Instance #{sample_idx} Feature Values:**")
                    st.dataframe(instance_row[active_model.feature_names].T.rename(columns={sample_idx: "Value"}), height=260)
                with c_chart:
                    df_local = pd.DataFrame(local_exp["contributions"])
                    fig_local = px.bar(
                        df_local,
                        x="shap_value",
                        y="feature",
                        orientation="h",
                        color="impact",
                        color_discrete_map={
                            "Pushes Prediction Higher": "#ef4444",
                            "Pushes Prediction Lower": "#10b981"
                        },
                        title=f"SHAP Attribution for Instance #{sample_idx} (Base Expected Value: {local_exp['base_value']:.2f})"
                    )
                    fig_local.update_layout(
                        height=280,
                        yaxis=dict(autorange="reversed"),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={'color': "#f8fafc"}
                    )
                    st.plotly_chart(fig_local, use_container_width=True)
            elif "error" in local_exp:
                st.info(f"Local explanation note: {local_exp.get('error')}")
        except Exception as e:
            st.error(f"Could not compute local explanation: {str(e)}")

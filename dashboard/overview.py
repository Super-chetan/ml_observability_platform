"""
Executive Overview Dashboard: High-level health score, component scoring breakdown,
most important detected issue, KPI cards, diagnosis narrative, and historical health trajectory.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, Optional

from dashboard.ui_components import render_health_gauge, render_metric_card
from core.database import DatabaseManager


def render_overview_page(db: DatabaseManager, orchestrator: Any):
    st.title("Autonomous ML Model Observability & Drift Intelligence")
    st.caption("Real-Time Autonomous Health, Drift & Degradation Monitoring for Production ML Models")

    # Retrieve latest run
    latest_run = db.get_latest_monitoring_run()
    active_model = db.get_active_model()
    active_ref = db.get_active_dataset("reference")
    active_curr = db.get_active_dataset("current")

    if not active_model or not active_ref or not active_curr:
        st.warning("Model or active datasets are not configured. Please initialize demo environment or check settings.")
        return

    # Top Control & Metadata Bar
    col_meta1, col_meta2, col_meta3, col_btn = st.columns([2.5, 2.5, 2.5, 1.8])
    with col_meta1:
        st.markdown(f"**Model:** `{active_model.name}` (`v{active_model.version}`)")
        st.caption(f"Task: {active_model.task_type.capitalize()} | Architecture: {active_model.model_type.split(' ')[0]}")
    with col_meta2:
        st.markdown(f"**Reference Baseline:** `{active_ref.name}`")
        st.caption(f"Version: `{active_ref.version}` ({active_ref.row_count} rows)")
    with col_meta3:
        st.markdown(f"**Current Production:** `{active_curr.name}`")
        demo_tag = " [DEMO DATA]" if active_curr.is_demo else ""
        st.caption(f"Version: `{active_curr.version}` ({active_curr.row_count} rows){demo_tag}")
    with col_btn:
        if st.button("🚀 Run Live Audit", use_container_width=True, type="primary"):
            with st.spinner("Executing end-to-end observability audit..."):
                try:
                    run_data = orchestrator.execute_audit()
                    st.success("Observability audit completed successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Audit failed: {str(e)}")

    st.divider()

    if not latest_run:
        st.info("No monitoring runs recorded yet. Click 'Run Live Audit' above to execute your first inspection.")
        return

    data = latest_run.details_json

    # Health Score Gauge & KPI Cards
    col_gauge, col_kpis = st.columns([1.2, 2.8])

    with col_gauge:
        fig_gauge = render_health_gauge(latest_run.health_score, latest_run.health_status)
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.caption(f"Last Audited: {latest_run.timestamp[:19].replace('T', ' ')}")

    with col_kpis:
        c1, c2 = st.columns(2)
        with c1:
            q_status = "healthy" if latest_run.quality_score >= 85 else ("warning" if latest_run.quality_score >= 65 else "critical")
            render_metric_card("Data Quality", f"{latest_run.quality_score:.1f}/100", f"{data['quality_summary']['fail_count']} fails, {data['quality_summary']['warning_count']} warnings", q_status)

            p_drift_meta = data.get('prediction_drift', {})
            p_drift_status = "healthy" if p_drift_meta.get('drift_level') == 'none' else ("warning" if p_drift_meta.get('drift_level') == 'moderate' else "critical")
            pos_ratio = data.get('prediction_details', {}).get('curr_positive_ratio', 0)
            psi_val = p_drift_meta.get('probability_psi') or p_drift_meta.get('prediction_psi', 0)
            render_metric_card("Prediction Drift", f"{p_drift_meta.get('drift_status', 'Stable')}", f"Output PSI: {psi_val:.4f}", p_drift_status)

        with c2:
            d_status = "healthy" if latest_run.drift_score >= 85 else ("warning" if latest_run.drift_score >= 65 else "critical")
            render_metric_card("Feature Drift", f"{latest_run.drift_score:.1f}/100", f"{data['drift_summary']['drifted_features_count']} of {data['drift_summary']['total_features_evaluated']} features drifted", d_status)

            perf_meta = data.get('performance', {})
            if perf_meta.get('has_ground_truth', False):
                perf_status = "healthy" if latest_run.performance_score >= 85 else ("warning" if latest_run.performance_score >= 65 else "critical")
                f1_val = perf_meta.get('current_metrics', {}).get('f1', 0.0)
                render_metric_card("Model Performance", f"{latest_run.performance_score:.1f}/100", f"Current F1: {f1_val:.4f}", perf_status)
            else:
                conf_meta = data.get('confidence', {})
                conf_val = conf_meta.get('current_mean_confidence', 0)
                render_metric_card("Confidence (Unsupervised)", f"{conf_val*100:.1f}%", "Unsupervised Mode (Delayed Ground Truth)", "info")

    st.divider()

    # Most Important Detected Issue & Root-Cause Diagnosis
    st.subheader("Automated Root-Cause Diagnosis & Most Important Detected Issue")

    diag = data.get("diagnosis", {})
    primary_driver = diag.get("primary_driver", "unknown").replace("_", " ").title()
    primary_score = diag.get("primary_driver_score", 100.0)
    culprits = diag.get("culprit_features", [])

    col_issue, col_culprits = st.columns([2, 1])

    with col_issue:
        if latest_run.health_status == "CRITICAL":
            st.error(f"🚨 **Primary Bottleneck: {primary_driver} ({primary_score:.1f}/100)**\n\n{diag.get('narrative')}")
        elif latest_run.health_status == "WARNING":
            st.warning(f"⚠️ **Primary Bottleneck: {primary_driver} ({primary_score:.1f}/100)**\n\n{diag.get('narrative')}")
        else:
            st.success(f"✅ **System Operational:** All signals conform to baseline tolerances.\n\n{diag.get('narrative')}")

    with col_culprits:
        st.markdown("**Most Impacted / Culprit Features:**")
        if culprits:
            for c in culprits[:4]:
                st.markdown(f"- 🔴 `{c}`")
        else:
            st.markdown("- None (all features stable)")

    st.divider()

    # Documented Model Health Score Breakdown
    st.subheader("Model Health Score Calculation Breakdown")
    health_details = data.get("health_score_details", {})
    comp_scores = health_details.get("component_scores", {})
    comp_weights = health_details.get("component_weights", {})
    comp_contribs = health_details.get("weighted_contributions", {})

    if comp_scores:
        score_rows = []
        for k, score in comp_scores.items():
            w = comp_weights.get(k, 0.0)
            contrib = comp_contribs.get(k, 0.0)
            score_rows.append({
                "Component Dimension": k,
                "Actual Score (0-100)": f"{score:.1f}",
                "Assigned Weight": f"{w:.1f}%",
                "Weighted Contribution": f"{contrib:.2f} pts",
            })

        df_scores = pd.DataFrame(score_rows)
        st.dataframe(df_scores, use_container_width=True, hide_index=True)

        st.caption(f"**Methodology:** {health_details.get('calculation_explanation', '')}")

    # Historical Health Score Trajectory
    runs = db.list_monitoring_runs(limit=15)
    if len(runs) > 1:
        st.divider()
        st.subheader("Historical Model Health Trajectory")

        df_runs = pd.DataFrame([
            {
                "Timestamp": r.timestamp[:19].replace("T", " "),
                "Health Score": r.health_score,
                "Quality Score": r.quality_score,
                "Feature Drift Score": r.drift_score,
                "Confidence Score": r.confidence_score,
            }
            for r in reversed(runs)
        ])

        fig_history = px.line(
            df_runs,
            x="Timestamp",
            y=["Health Score", "Quality Score", "Feature Drift Score", "Confidence Score"],
            markers=True,
            title="Telemetry Across Monitoring Runs",
            color_discrete_map={
                "Health Score": "#38bdf8",
                "Quality Score": "#10b981",
                "Feature Drift Score": "#f59e0b",
                "Confidence Score": "#a855f7"
            }
        )
        fig_history.add_hline(y=85.0, line_dash="dash", line_color="#10b981", annotation_text="Healthy Threshold (85)")
        fig_history.add_hline(y=65.0, line_dash="dash", line_color="#ef4444", annotation_text="Critical Threshold (65)")
        fig_history.update_layout(
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f8fafc"},
            yaxis=dict(range=[0, 105], title="Score (0-100)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_history, use_container_width=True)

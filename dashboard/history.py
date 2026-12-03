"""
Monitoring History Dashboard: Immutable audit trail of all historical observability runs.
Stores and displays: timestamp, model/version, reference/version, current/version,
health score, drift summary, quality summary, performance summary, confidence summary, alert count.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from typing import Dict, Any
from dashboard.ui_components import render_health_gauge, render_metric_card
from core.database import DatabaseManager


def render_history_page(db: DatabaseManager):
    st.title("Monitoring Runs History & Telemetry Log")
    st.caption("Immutable Audit Trail of Model Inspections and Historical Health Evaluations")

    runs = db.list_monitoring_runs(limit=100)
    if not runs:
        st.info("No historical monitoring runs recorded yet. Execute an audit from the Dashboard.")
        return

    # Section 1: Historical Health Score Visualization
    st.subheader("1. Historical Model Health Trajectory")

    hist_data = []
    for r in reversed(runs):
        d = r.details_json
        m_meta = d.get("model_metadata", {})
        c_ds = d.get("current_dataset", {})
        hist_data.append({
            "Timestamp": r.timestamp[:19].replace("T", " "),
            "Health Score": r.health_score,
            "Quality Score": r.quality_score,
            "Drift Score": r.drift_score,
            "Confidence Score": r.confidence_score,
            "Cohort": f"{c_ds.get('version', 'N/A')}",
        })

    df_chart = pd.DataFrame(hist_data)
    fig_hist = px.line(
        df_chart,
        x="Timestamp",
        y="Health Score",
        markers=True,
        text="Cohort",
        title="Composite Health Rating Across Operational Audits",
        color_discrete_sequence=["#38bdf8"]
    )
    fig_hist.add_hline(y=85.0, line_dash="dash", line_color="#10b981", annotation_text="Healthy Threshold (85)")
    fig_hist.add_hline(y=65.0, line_dash="dash", line_color="#ef4444", annotation_text="Critical Threshold (65)")
    fig_hist.update_traces(textposition="top center")
    fig_hist.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#f8fafc"},
        yaxis=dict(range=[0, 105], title="Health Score (0-100)")
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    # Section 2: Comprehensive Observability Audit Trail Table
    st.subheader("2. Detailed Observability Runs Audit Trail")

    table_runs = []
    for r in runs:
        d = r.details_json
        m_meta = d.get("model_metadata", {})
        r_ds = d.get("reference_dataset", {})
        c_ds = d.get("current_dataset", {})
        q_sum = d.get("quality_summary", {})
        d_sum = d.get("drift_summary", {})
        p_res = d.get("performance", {})
        c_res = d.get("confidence", {})
        alert_cnt = d.get("alert_count", len(d.get("alerts", [])))

        # Summaries
        drift_text = f"{r.drift_score:.1f} ({d_sum.get('drifted_features_count', 0)} drifted)"
        quality_text = f"{r.quality_score:.1f} ({q_sum.get('fail_count', 0)} fails)"

        if p_res.get("has_ground_truth", False):
            f1_val = p_res.get("current_metrics", {}).get("f1", 0.0)
            perf_text = f"F1: {f1_val:.3f}"
        else:
            perf_text = "Unsupervised"

        if c_res.get("is_supported", True):
            conf_val = c_res.get("current_mean_confidence", 0.0)
            conf_text = f"{conf_val*100:.1f}%"
        else:
            conf_text = "Disabled"

        table_runs.append({
            "Timestamp": r.timestamp[:19].replace("T", " "),
            "Model / Version": f"{m_meta.get('name', 'Model')} (v{m_meta.get('version', '1.0')})",
            "Reference / Version": f"{r_ds.get('name', 'Ref')} ({r_ds.get('version', 'ref_v1')})",
            "Current / Version": f"{c_ds.get('name', 'Curr')} ({c_ds.get('version', 'curr_v1')})",
            "Health Score": f"{r.health_score:.1f} [{r.health_status}]",
            "Drift Summary": drift_text,
            "Quality Summary": quality_text,
            "Performance Summary": perf_text,
            "Confidence Summary": conf_text,
            "Alert Count": alert_cnt,
            "Run ID": r.id,
        })

    st.dataframe(pd.DataFrame(table_runs), use_container_width=True, hide_index=True)

    st.divider()

    # Section 3: Historical Snapshot Inspector
    st.subheader("3. Historical Run Snapshot Inspector")

    run_options = {f"{r.timestamp[:19].replace('T', ' ')} - {r.id} [{r.health_status}]": r.id for r in runs}
    selected_run_label = st.selectbox("Select Historical Run to Inspect", list(run_options.keys()))
    selected_run_id = run_options[selected_run_label]

    inspected_run = db.get_monitoring_run(selected_run_id)

    if inspected_run:
        data = inspected_run.details_json

        col_g, col_k = st.columns([1, 2])
        with col_g:
            fig_g = render_health_gauge(inspected_run.health_score, inspected_run.health_status)
            st.plotly_chart(fig_g, use_container_width=True)
        with col_k:
            st.markdown(f"**Run Identifier:** `{inspected_run.id}`")
            st.markdown(f"**Execution Timestamp:** `{inspected_run.timestamp}`")
            st.markdown(f"**Reference Baseline:** `{data.get('reference_dataset', {}).get('name', 'N/A')}` (`{data.get('reference_dataset', {}).get('version', 'N/A')}`)")
            st.markdown(f"**Current Production Dataset:** `{data.get('current_dataset', {}).get('name', 'N/A')}` (`{data.get('current_dataset', {}).get('version', 'N/A')}`)")

            diag = data.get("diagnosis", {})
            st.info(f"**Diagnostic Narrative:** {diag.get('narrative', 'N/A')}")

        st.markdown("#### Snapshot Metrics Breakdown")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Quality Score", f"{inspected_run.quality_score:.1f}/100", "Historical score", "info")
        with c2:
            render_metric_card("Drift Score", f"{inspected_run.drift_score:.1f}/100", "Historical score", "info")
        with c3:
            perf_text = f"{inspected_run.performance_score:.1f}/100" if inspected_run.performance_score is not None else "Unsupervised"
            render_metric_card("Performance", perf_text, "Historical score", "info")
        with c4:
            render_metric_card("Confidence", f"{inspected_run.confidence_score:.1f}/100", "Historical score", "info")

        alerts = data.get("alerts", [])
        if alerts:
            st.markdown("#### Captured Alerts During Run")
            df_hist_alerts = pd.DataFrame([
                {
                    "Severity": a["severity"],
                    "Category": a["category"],
                    "Title": a["title"],
                    "Description": a["description"],
                    "Recommendation": a["recommendation"],
                }
                for a in alerts
            ])
            st.dataframe(df_hist_alerts, use_container_width=True, hide_index=True)

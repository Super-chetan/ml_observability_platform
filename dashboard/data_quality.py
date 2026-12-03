"""
Data Quality Audit Dashboard: Checks for schema consistency, missing values,
duplicates, infinite values, outliers, and unexpected categories.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from typing import Dict, Any
from dashboard.ui_components import render_metric_card
from core.database import DatabaseManager


def render_data_quality_page(db: DatabaseManager):
    st.title("Data Quality & Integrity Engine")
    st.caption("Automated Schema Verification, Missingness Profiling, and Outlier Auditing")

    latest_run = db.get_latest_monitoring_run()
    if not latest_run:
        st.info("No monitoring run data available. Please run an audit from the Dashboard.")
        return

    data = latest_run.details_json
    q_results = data.get("quality_results", [])
    q_summary = data.get("quality_summary", {})
    quality_score = latest_run.quality_score

    # KPI summary row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        q_status = "healthy" if quality_score >= 85 else ("warning" if quality_score >= 65 else "critical")
        render_metric_card("Quality Score", f"{quality_score:.1f}/100", "Composite Rating", q_status)
    with c2:
        render_metric_card("Passed Checks", q_summary.get("pass_count", 0), "Compliant metrics", "healthy")
    with c3:
        render_metric_card("Warnings", q_summary.get("warning_count", 0), "Elevated anomalies", "warning")
    with c4:
        render_metric_card("Failures", q_summary.get("fail_count", 0), "Critical defects", "critical")

    st.divider()

    # Visualizations: Missing Rates & Outliers
    st.subheader("Data Quality Distribution Breakdown")

    # Filter checks for missing values
    missing_checks = [r for r in q_results if r["metric"] == "missing_ratio"]
    if missing_checks:
        df_missing = pd.DataFrame([
            {
                "Feature": r["feature"],
                "Baseline Null %": r["reference_value"] * 100,
                "Current Null %": r["current_value"] * 100,
                "Status": r["status"].upper()
            }
            for r in missing_checks
        ])

        fig_missing = px.bar(
            df_missing,
            x="Feature",
            y=["Baseline Null %", "Current Null %"],
            barmode="group",
            title="Missing Value Rate Comparison (Reference vs Current)",
            color_discrete_sequence=["#38bdf8", "#f43f5e"]
        )
        fig_missing.add_hline(y=5.0, line_dash="dash", line_color="#ef4444", annotation_text="Critical Threshold (5%)")
        fig_missing.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f8fafc"}
        )
        st.plotly_chart(fig_missing, use_container_width=True)

    # Detailed Audit Table
    st.subheader("Granular Data Quality Verification Log")

    # Filter dropdown
    status_filter = st.selectbox("Filter by Status", ["ALL", "FAIL", "WARNING", "PASS"])

    filtered_results = q_results
    if status_filter != "ALL":
        filtered_results = [r for r in q_results if r["status"].upper() == status_filter]

    if filtered_results:
        df_table = pd.DataFrame([
            {
                "Status": "🔴 FAIL" if r["status"] == "fail" else ("🟡 WARN" if r["status"] == "warning" else "🟢 PASS"),
                "Feature": r["feature"],
                "Metric": r["metric"],
                "Severity": r["severity"].upper(),
                "Reference Value": str(r["reference_value"]),
                "Current Value": str(r["current_value"]),
                "Diagnostic Message": r["message"],
            }
            for r in filtered_results
        ])
        st.dataframe(df_table, use_container_width=True, hide_index=True)
    else:
        st.info("No checks matching the selected filter.")

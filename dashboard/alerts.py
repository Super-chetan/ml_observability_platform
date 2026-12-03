"""
Alerts & Remediation Engine Dashboard: Prioritized incident notifications,
root-cause analysis, and evidence-based playbooks.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any
from core.database import DatabaseManager


def render_alerts_page(db: DatabaseManager):
    st.title("Alerts & Evidence-Based Recommendations")
    st.caption("Automated Incident Management, Defect Isolation, and Actionable Remediation Guidance")

    latest_run = db.get_latest_monitoring_run()
    if not latest_run:
        st.info("No monitoring run data available. Please run an audit from the Dashboard.")
        return

    data = latest_run.details_json
    alerts = data.get("alerts", [])
    action_cards = data.get("action_cards", [])
    diagnosis = data.get("diagnosis", {})

    # Diagnosis Header
    st.subheader("Automated Root-Cause Diagnosis")
    if latest_run.health_status == "CRITICAL":
        st.error(f"**Diagnostic Summary:** {diagnosis.get('narrative')}")
    elif latest_run.health_status == "WARNING":
        st.warning(f"**Diagnostic Summary:** {diagnosis.get('narrative')}")
    else:
        st.success(f"**Diagnostic Summary:** {diagnosis.get('narrative')}")

    # Action Cards / Playbooks
    st.subheader("Actionable Engineering & ML Playbooks")
    if action_cards:
        for card in action_cards:
            priority = card.get("priority", "LOW")
            border_color = "#ef4444" if priority == "HIGH" else ("#f59e0b" if priority == "MEDIUM" else "#10b981")

            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.7); border-left: 5px solid {border_color}; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <span style="font-size: 0.8rem; font-weight: 700; color: {border_color}; text-transform: uppercase;">[{priority} PRIORITY] {card.get('category')}</span>
                </div>
                <h4 style="margin: 4px 0 8px 0; color: #f8fafc;">{card.get('title')}</h4>
                <p style="margin: 0 0 6px 0; color: #cbd5e1; font-size: 0.95rem;"><strong>Action:</strong> {card.get('action')}</p>
                <p style="margin: 0; color: #94a3b8; font-size: 0.85rem;"><strong>Evidence:</strong> {card.get('rationale')}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Active Alerts Table
    st.subheader("Active Monitoring Alerts Log")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        sev_filter = st.selectbox("Filter by Severity", ["ALL", "CRITICAL", "WARNING", "INFO"])
    with col_f2:
        cat_filter = st.selectbox("Filter by Category", ["ALL", "DATA_QUALITY", "DRIFT", "PERFORMANCE", "CONFIDENCE", "HEALTH"])

    filtered_alerts = alerts
    if sev_filter != "ALL":
        filtered_alerts = [a for a in filtered_alerts if a["severity"].upper() == sev_filter]
    if cat_filter != "ALL":
        filtered_alerts = [a for a in filtered_alerts if a["category"].upper() == cat_filter]

    if filtered_alerts:
        df_alerts = pd.DataFrame([
            {
                "Severity": "🔴 CRITICAL" if a["severity"] == "CRITICAL" else ("🟡 WARNING" if a["severity"] == "WARNING" else "🔵 INFO"),
                "Category": a["category"],
                "Alert Title": a["title"],
                "Description": a["description"],
                "Remediation Advice": a["recommendation"],
                "Timestamp": a["timestamp"][:19].replace("T", " "),
            }
            for a in filtered_alerts
        ])
        st.dataframe(df_alerts, use_container_width=True, hide_index=True)
    else:
        st.info("No alerts match the selected criteria.")

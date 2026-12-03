"""
Autonomous ML Model Observability & Drift Intelligence Platform
Main Streamlit Application Entrypoint.
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import DATABASE_PATH
from core.database import DatabaseManager
from core.orchestrator import MonitoringOrchestrator
from ml.demo_models import setup_demo_environment
from dashboard.ui_components import load_custom_css
from dashboard.overview import render_overview_page
from dashboard.model_registry import render_model_registry_page
from dashboard.dataset_management import render_dataset_management_page
from dashboard.data_quality import render_data_quality_page
from dashboard.drift import render_drift_page
from dashboard.performance import render_performance_page
from dashboard.explainability import render_explainability_page
from dashboard.alerts import render_alerts_page
from dashboard.history import render_history_page


def main():
    st.set_page_config(
        page_title="Autonomous ML Observability Platform",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    load_custom_css()

    # Initialize persistence and ensure demo environment is present
    db = DatabaseManager(DATABASE_PATH)
    orchestrator = MonitoringOrchestrator(db)

    # Check if demo model and datasets are initialized
    models = db.list_models()
    if not models:
        with st.spinner("Initializing demonstration ML model and baseline datasets..."):
            setup_demo_environment(db)
            # Run initial audit so user lands on populated dashboard
            try:
                orchestrator.execute_audit()
            except Exception:
                pass

    # Ensure at least one monitoring run exists
    latest_run = db.get_latest_monitoring_run()
    if not latest_run:
        try:
            orchestrator.execute_audit()
        except Exception:
            pass

    # Sidebar Navigation & Status Bar
    with st.sidebar:
        st.markdown("## 📡 ML Observability")
        st.caption("Drift Intelligence & Autonomous Health Platform")
        st.divider()

        page = st.radio(
            "Platform Navigation",
            [
                "📊 Executive Dashboard",
                "📦 Model Registry",
                "📁 Dataset Management",
                "🧹 Data Quality",
                "🌊 Drift Intelligence",
                "🎯 Model Performance",
                "🔍 Explainability & Risk",
                "🚨 Alerts & Recommendations",
                "📜 Monitoring History",
            ],
            index=0
        )

        st.divider()

        # Active System Telemetry
        active_model = db.get_active_model()
        active_ref = db.get_active_dataset("reference")
        active_curr = db.get_active_dataset("current")

        st.markdown("### Active Configuration")
        if active_model:
            st.markdown(f"**Model:** `{active_model.name}`")
        if active_ref:
            st.markdown(f"**Baseline:** `{active_ref.version}`")
        if active_curr:
            st.markdown(f"**Production:** `{active_curr.version}`")

        st.write("")
        if st.button("⚡ Run Full Audit", use_container_width=True, type="primary"):
            with st.spinner("Executing live observability pipeline..."):
                try:
                    orchestrator.execute_audit()
                    st.success("Audit complete!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Audit failed: {str(e)}")

        st.divider()
        st.caption("Autonomous ML Observability Platform | Final Year BE Project")

    # Page Routing with Error Handling
    try:
        if page == "📊 Executive Dashboard":
            render_overview_page(db, orchestrator)
        elif page == "📦 Model Registry":
            render_model_registry_page(db)
        elif page == "📁 Dataset Management":
            render_dataset_management_page(db)
        elif page == "🧹 Data Quality":
            render_data_quality_page(db)
        elif page == "🌊 Drift Intelligence":
            render_drift_page(db)
        elif page == "🎯 Model Performance":
            render_performance_page(db)
        elif page == "🔍 Explainability & Risk":
            render_explainability_page(db)
        elif page == "🚨 Alerts & Recommendations":
            render_alerts_page(db)
        elif page == "📜 Monitoring History":
            render_history_page(db)
    except Exception as e:
        st.error(f"An unexpected application error occurred: {str(e)}")
        st.info("The system captured the error gracefully. Please check the logs or verify configuration in Dataset Management.")


if __name__ == "__main__":
    main()

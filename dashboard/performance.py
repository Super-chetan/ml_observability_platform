"""
Model Performance Dashboard: Tracks degradation in Accuracy, Precision, Recall, F1,
ROC-AUC, MAE, RMSE, R² against baseline, with confusion matrices and metric history.
Explicitly flags unsupervised mode when ground truth is unavailable.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any
from dashboard.ui_components import render_metric_card
from core.database import DatabaseManager


def render_performance_page(db: DatabaseManager):
    st.title("Model Performance Degradation Monitor")
    st.caption("Ground-Truth Metric Tracking, Confusion Matrix Evolution, and Supervised Degradation Auditing")

    latest_run = db.get_latest_monitoring_run()
    if not latest_run:
        st.info("No monitoring run data available. Please run an audit from the Dashboard.")
        return

    data = latest_run.details_json
    perf = data.get("performance", {})
    has_gt = perf.get("has_ground_truth", False)

    if not has_gt:
        st.warning("⚠️ **Performance cannot currently be evaluated because ground-truth labels are unavailable.**")
        st.markdown("""
        The currently active production dataset does **not** contain ground truth labels.
        In real-world enterprise ML deployments, ground-truth labels are frequently delayed by weeks or months (e.g. churn realization, loan default timing, delayed fraud discovery).

        **How the Platform Evaluates Model Integrity in Unsupervised Mode:**
        1. **Feature Drift (PSI, KS & JS Divergence):** Assesses whether input distributions have drifted from training data.
        2. **Prediction Output Drift:** Measures shifts in positive prediction rate and probability mass.
        3. **Confidence & Entropy:** Measures predictive uncertainty and margin erosion.

        To view supervised accuracy degradation, activate a dataset with ground truth or upload one with the target column.
        """)

        # Display proxy confidence and drift metrics
        conf = data.get("confidence", {})
        pred = data.get("prediction_drift", {})
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("Feature Drift Score", f"{latest_run.drift_score:.1f}/100", "Input Covariate Health", "warning" if latest_run.drift_score < 70 else "healthy")
        with c2:
            render_metric_card("Prediction PSI", f"{pred.get('prediction_psi', 0):.4f}", f"Output shift: {pred.get('drift_status', 'Stable')}", "info")
        with c3:
            conf_val = conf.get('current_mean_confidence', 0)
            render_metric_card("Mean Confidence", f"{conf_val*100:.1f}%", f"Uncertainty: {conf.get('mean_entropy', 0):.3f}", "info")
        return

    # Supervised Mode: Ground truth labels are present!
    task_type = perf.get("task_type", "classification")
    ref_metrics = perf.get("reference_metrics", {})
    curr_metrics = perf.get("current_metrics", {})
    deltas = perf.get("metric_deltas", {})
    pct_changes = perf.get("metric_pct_changes", {})
    statuses = perf.get("metric_statuses", {})
    degraded = perf.get("degraded_metrics", [])

    st.success("✅ **Supervised Evaluation Mode Active**: Ground-truth labels present and verified.")

    # High-level Metric Cards
    if task_type == "classification":
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            f1_curr = curr_metrics.get("f1", 0.0)
            f1_ref = ref_metrics.get("f1", 0.0)
            f1_delta = deltas.get("f1", 0.0)
            f1_stat = "critical" if f1_delta <= -0.15 else ("warning" if f1_delta <= -0.05 else "healthy")
            render_metric_card("F1 Score", f"{f1_curr:.4f}", f"Baseline: {f1_ref:.4f} ({f1_delta:+.4f})", f1_stat)
        with c2:
            acc_curr = curr_metrics.get("accuracy", 0.0)
            acc_ref = ref_metrics.get("accuracy", 0.0)
            acc_delta = deltas.get("accuracy", 0.0)
            acc_stat = "critical" if acc_delta <= -0.15 else ("warning" if acc_delta <= -0.05 else "healthy")
            render_metric_card("Accuracy", f"{acc_curr:.4f}", f"Baseline: {acc_ref:.4f} ({acc_delta:+.4f})", acc_stat)
        with c3:
            auc_curr = curr_metrics.get("roc_auc", 0.0)
            auc_ref = ref_metrics.get("roc_auc", 0.0)
            auc_delta = deltas.get("roc_auc", 0.0)
            render_metric_card("ROC-AUC", f"{auc_curr:.4f}", f"Baseline: {auc_ref:.4f} ({auc_delta:+.4f})", "info")
        with c4:
            rec_curr = curr_metrics.get("recall", 0.0)
            rec_ref = ref_metrics.get("recall", 0.0)
            rec_delta = deltas.get("recall", 0.0)
            render_metric_card("Recall", f"{rec_curr:.4f}", f"Baseline: {rec_ref:.4f} ({rec_delta:+.4f})", "info")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            mae_curr = curr_metrics.get("mae", 0.0)
            mae_ref = ref_metrics.get("mae", 0.0)
            render_metric_card("MAE", f"{mae_curr:.4f}", f"Baseline: {mae_ref:.4f} ({deltas.get('mae', 0):+.4f})", "info")
        with c2:
            rmse_curr = curr_metrics.get("rmse", 0.0)
            rmse_ref = ref_metrics.get("rmse", 0.0)
            render_metric_card("RMSE", f"{rmse_curr:.4f}", f"Baseline: {rmse_ref:.4f} ({deltas.get('rmse', 0):+.4f})", "info")
        with c3:
            r2_curr = curr_metrics.get("r2", 0.0)
            r2_ref = ref_metrics.get("r2", 0.0)
            render_metric_card("R² Score", f"{r2_curr:.4f}", f"Baseline: {r2_ref:.4f} ({deltas.get('r2', 0):+.4f})", "info")

    if degraded:
        st.error(f"**Alert - Degraded Performance Signals:** {'; '.join(degraded)}")

    st.divider()

    # Detailed Baseline vs Current Table
    st.subheader("Baseline vs Current Performance Comparison")
    table_rows = []
    for m in curr_metrics.keys():
        ref_v = ref_metrics.get(m, 0.0)
        curr_v = curr_metrics.get(m, 0.0)
        delta_v = deltas.get(m, 0.0)
        pct_v = pct_changes.get(m, 0.0)
        stat_v = statuses.get(m, "Stable")

        table_rows.append({
            "Metric": m.upper(),
            "Baseline Reference": f"{ref_v:.4f}",
            "Current Production": f"{curr_v:.4f}",
            "Absolute Change": f"{delta_v:+.4f}",
            "Percentage Change": f"{pct_v:+.2f}%",
            "Evaluation Status": stat_v,
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.divider()

    # Confusion Matrix & Metric Delta Visualizations
    if task_type == "classification":
        col_chart, col_cms = st.columns([1.5, 1.5])
        with col_chart:
            st.subheader("Metric Delta Comparison")
            df_deltas = pd.DataFrame([
                {"Metric": k.upper(), "Delta": v, "Status": "Drop" if v < 0 else "Gain"}
                for k, v in deltas.items() if k in ["accuracy", "f1", "precision", "recall", "roc_auc"]
            ])
            fig_delta = px.bar(
                df_deltas,
                x="Metric",
                y="Delta",
                color="Status",
                color_discrete_map={"Drop": "#f43f5e", "Gain": "#10b981"},
                title="Performance Shift (Current - Baseline)"
            )
            fig_delta.add_hline(y=0.0, line_color="#94a3b8")
            fig_delta.add_hline(y=-0.05, line_dash="dash", line_color="#f59e0b", annotation_text="Warning (-5%)")
            fig_delta.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "#f8fafc"}
            )
            st.plotly_chart(fig_delta, use_container_width=True)

        with col_cms:
            st.subheader("Confusion Matrix Evolution")
            cm_ref = perf.get("confusion_matrix_ref")
            cm_curr = perf.get("confusion_matrix_curr")

            tab_ref, tab_curr = st.tabs(["Reference Baseline CM", "Current Production CM"])
            with tab_ref:
                if cm_ref:
                    fig_cm_ref = px.imshow(
                        cm_ref,
                        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
                        x=["Class 0", "Class 1"],
                        y=["Class 0", "Class 1"],
                        text_auto=True,
                        color_continuous_scale="Blues"
                    )
                    fig_cm_ref.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=20))
                    st.plotly_chart(fig_cm_ref, use_container_width=True)
            with tab_curr:
                if cm_curr:
                    fig_cm_curr = px.imshow(
                        cm_curr,
                        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
                        x=["Class 0", "Class 1"],
                        y=["Class 0", "Class 1"],
                        text_auto=True,
                        color_continuous_scale="Reds"
                    )
                    fig_cm_curr.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=20))
                    st.plotly_chart(fig_cm_curr, use_container_width=True)

    # Metric History
    st.divider()
    st.subheader("Historical Performance Metrics Across Audits")
    runs = db.list_monitoring_runs(limit=15)
    hist_perf_runs = [
        r for r in runs if r.details_json.get("performance", {}).get("has_ground_truth", False)
    ]

    if len(hist_perf_runs) > 1:
        hist_data = []
        for r in reversed(hist_perf_runs):
            p_metrics = r.details_json.get("performance", {}).get("current_metrics", {})
            hist_data.append({
                "Timestamp": r.timestamp[:19].replace("T", " "),
                "Accuracy": p_metrics.get("accuracy"),
                "F1 Score": p_metrics.get("f1"),
                "Precision": p_metrics.get("precision"),
                "Recall": p_metrics.get("recall"),
            })
        df_hist = pd.DataFrame(hist_data)
        fig_hist_perf = px.line(
            df_hist,
            x="Timestamp",
            y=["Accuracy", "F1 Score", "Precision", "Recall"],
            markers=True,
            title="Supervised Classification Metric History"
        )
        fig_hist_perf.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f8fafc"},
            yaxis=dict(range=[0, 1.05], title="Metric Value")
        )
        st.plotly_chart(fig_hist_perf, use_container_width=True)
    else:
        st.info("Execute additional audits across labeled cohorts to populate the historical performance trendline.")

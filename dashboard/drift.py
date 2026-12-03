"""
Feature Drift Intelligence Dashboard: Statistical drift tracking via Kolmogorov-Smirnov,
PSI, Jensen-Shannon Divergence, Chi-Square, and Wasserstein distance.
Provides interactive Plotly distributions, box plots, category comparisons, and statistical tables.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any
from dashboard.ui_components import render_metric_card
from core.database import DatabaseManager


def render_drift_page(db: DatabaseManager):
    st.title("Drift Intelligence & Covariate Shift Engine")
    st.caption("Multivariate Feature Drift Detection using Kolmogorov-Smirnov, PSI, Jensen-Shannon Divergence, and Chi-Square Tests")

    latest_run = db.get_latest_monitoring_run()
    if not latest_run:
        st.info("No monitoring run data available. Please run an audit from the Dashboard.")
        return

    data = latest_run.details_json
    drift_results = data.get("drift_results", [])
    drift_summary = data.get("drift_summary", {})
    drift_charts = data.get("drift_charts", {})
    drift_score = latest_run.drift_score

    # Overall Drift Status & KPI Row
    overall_status = drift_summary.get("overall_drift_status", "No significant drift")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        d_status = "healthy" if drift_score >= 85 else ("warning" if drift_score >= 65 else "critical")
        render_metric_card("Feature Drift Score", f"{drift_score:.1f}/100", f"Status: {overall_status}", d_status)
    with c2:
        affected = drift_summary.get("drifted_features_count", 0)
        total = drift_summary.get("total_features_evaluated", 0)
        render_metric_card("Affected Features", f"{affected} / {total}", f"{(affected/total*100 if total>0 else 0):.0f}% of total features", "warning" if affected > 0 else "healthy")
    with c3:
        sig_count = drift_summary.get("severe_drift_count", 0)
        render_metric_card("Significant Drift", sig_count, "PSI >= 0.20 or p < 0.05", "critical" if sig_count > 0 else "healthy")
    with c4:
        mod_count = drift_summary.get("moderate_drift_count", 0)
        render_metric_card("Moderate Drift", mod_count, "0.10 <= PSI < 0.20", "warning" if mod_count > 0 else "healthy")

    st.divider()

    # Feature-Level Table (Feature | Metric | Score | Severity | Status)
    st.subheader("Feature-Level Statistical Drift Table")
    st.caption("Configurable heuristics: PSI < 0.10 (No significant drift), 0.10–0.20 (Moderate drift), >= 0.20 (Significant drift); KS/Chi2 alpha = 0.05.")

    df_table = pd.DataFrame([
        {
            "Feature": d["feature"],
            "Type": d["feature_type"].capitalize(),
            "Metric": d.get("drift_metric", "PSI"),
            "Score": f"{d.get('metric_value', d['psi_score']):.4f}",
            "p-value": f"{d.get('p_value'):.4f}" if d.get("p_value") is not None else "—",
            "JS Divergence": f"{d.get('js_divergence', 0):.4f}" if d.get("js_divergence") is not None else "—",
            "Severity": d.get("severity", "Low"),
            "Status": d.get("drift_status", "No significant drift"),
            "Interpretation": d.get("interpretation", d.get("message", "")),
        }
        for d in drift_results
    ])

    # Color badge formatter
    def highlight_drift(val):
        if "Significant" in str(val) or "CRITICAL" in str(val):
            return "background-color: rgba(239, 68, 68, 0.2); color: #f87171;"
        elif "Moderate" in str(val) or "WARNING" in str(val):
            return "background-color: rgba(245, 158, 11, 0.2); color: #fbbf24;"
        elif "No significant" in str(val) or "Low" in str(val):
            return "background-color: rgba(16, 185, 129, 0.2); color: #34d399;"
        return ""

    styled_df = df_table.style.applymap(highlight_drift, subset=["Severity", "Status"])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    st.divider()

    # PSI Ranking Bar Chart
    st.subheader("Population Stability Index (PSI) Ranking")
    if drift_results:
        df_psi = pd.DataFrame([
            {
                "Feature": d["feature"],
                "PSI Score": d["psi_score"],
                "Type": d["feature_type"].capitalize(),
                "Status": d.get("drift_status", "No significant drift")
            }
            for d in sorted(drift_results, key=lambda x: x["psi_score"], reverse=True)
        ])

        fig_psi = px.bar(
            df_psi,
            x="Feature",
            y="PSI Score",
            color="Status",
            color_discrete_map={
                "Significant drift": "#ef4444",
                "Moderate drift": "#f59e0b",
                "No significant drift": "#10b981"
            },
            title="Feature Stability Ranking across All Variables"
        )
        fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#f59e0b", annotation_text="Moderate Drift (0.10)")
        fig_psi.add_hline(y=0.20, line_dash="dash", line_color="#ef4444", annotation_text="Significant Drift (0.20)")
        fig_psi.update_layout(
            height=340,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f8fafc"}
        )
        st.plotly_chart(fig_psi, use_container_width=True)

    st.divider()

    # Visual Drift Analysis - Interactive Feature Selector
    st.subheader("Visual Drift Analysis: Feature Inspector")
    st.caption("Select any feature to visually compare reference baseline vs current production distributions.")

    feature_options = [d["feature"] for d in drift_results]
    if feature_options:
        selected_feat = st.selectbox("Select Feature to Inspect", feature_options)
        feat_chart = drift_charts.get(selected_feat, {})
        feat_meta = next((d for d in drift_results if d["feature"] == selected_feat), None)

        if feat_meta:
            st.info(f"**Interpretation for `{selected_feat}`:** {feat_meta.get('interpretation', feat_meta.get('message', ''))}")

        if feat_chart.get("type") == "numerical":
            tab_hist, tab_box, tab_psi, tab_stats = st.tabs([
                "📊 Histogram Comparison",
                "📦 Box Plot Distribution",
                "📈 Quantile Deciles (PSI)",
                "📋 Granular Statistics"
            ])

            with tab_hist:
                ref_vals = feat_chart.get("ref_values", [])
                curr_vals = feat_chart.get("curr_values", [])

                if ref_vals and curr_vals:
                    df_dist = pd.DataFrame({
                        "Value": ref_vals + curr_vals,
                        "Dataset": ["Reference Baseline"] * len(ref_vals) + ["Current Production"] * len(curr_vals)
                    })
                    fig_hist = px.histogram(
                        df_dist,
                        x="Value",
                        color="Dataset",
                        barmode="overlay",
                        opacity=0.65,
                        marginal="rug",
                        title=f"Distribution Overlay: '{selected_feat}'",
                        color_discrete_map={"Reference Baseline": "#38bdf8", "Current Production": "#f43f5e"}
                    )
                    fig_hist.update_layout(
                        height=360,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={'color': "#f8fafc"}
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

            with tab_box:
                if ref_vals and curr_vals:
                    fig_box = px.box(
                        df_dist,
                        x="Dataset",
                        y="Value",
                        color="Dataset",
                        points="outliers",
                        title=f"Box Plot & Outlier Spread: '{selected_feat}'",
                        color_discrete_map={"Reference Baseline": "#38bdf8", "Current Production": "#f43f5e"}
                    )
                    fig_box.update_layout(
                        height=340,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={'color': "#f8fafc"}
                    )
                    st.plotly_chart(fig_box, use_container_width=True)

            with tab_psi:
                buckets = feat_chart.get("psi_buckets", [])
                if buckets:
                    df_b = pd.DataFrame(buckets)
                    fig_buckets = px.bar(
                        df_b,
                        x="bucket",
                        y=["expected_pct", "actual_pct"],
                        barmode="group",
                        title=f"Quantile Decile Proportions: '{selected_feat}'",
                        labels={"expected_pct": "Reference Baseline %", "actual_pct": "Current Production %", "bucket": "Quantile Interval"},
                        color_discrete_sequence=["#38bdf8", "#f43f5e"]
                    )
                    fig_buckets.update_layout(
                        height=320,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={'color': "#f8fafc"}
                    )
                    st.plotly_chart(fig_buckets, use_container_width=True)

            with tab_stats:
                r_stats = feat_chart.get("ref_stats", {})
                c_stats = feat_chart.get("curr_stats", {})
                if r_stats and c_stats:
                    stat_rows = []
                    for k in ["mean", "std", "median", "min", "q25", "q75", "max"]:
                        r_v = r_stats.get(k, 0.0)
                        c_v = c_stats.get(k, 0.0)
                        delta = round(c_v - r_v, 2)
                        pct = round(((c_v - r_v) / abs(r_v) * 100) if r_v != 0 else 0.0, 2)
                        stat_rows.append({
                            "Metric": k.upper(),
                            "Reference Baseline": r_v,
                            "Current Production": c_v,
                            "Absolute Delta": f"{delta:+}",
                            "Percentage Change": f"{pct:+}%"
                        })
                    st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)

        elif feat_chart.get("type") == "categorical":
            tab_bar, tab_c_stats = st.tabs(["📊 Category Frequency Comparison", "📋 Category Counts Table"])

            with tab_bar:
                cats = feat_chart.get("categories", [])
                if cats:
                    df_c = pd.DataFrame(cats)
                    fig_cats = px.bar(
                        df_c,
                        x="category",
                        y=["expected_pct", "actual_pct"],
                        barmode="group",
                        title=f"Category Frequency Comparison: '{selected_feat}'",
                        labels={"expected_pct": "Reference Baseline %", "actual_pct": "Current Production %", "category": "Category"},
                        color_discrete_sequence=["#38bdf8", "#f43f5e"]
                    )
                    fig_cats.update_layout(
                        height=340,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={'color': "#f8fafc"}
                    )
                    st.plotly_chart(fig_cats, use_container_width=True)

            with tab_c_stats:
                if cats:
                    df_c_table = pd.DataFrame([
                        {
                            "Category": c["category"],
                            "Reference Count": c.get("expected_count", "—"),
                            "Current Count": c.get("actual_count", "—"),
                            "Reference %": f"{c.get('expected_pct')}%",
                            "Current %": f"{c.get('actual_pct')}%",
                            "Bucket PSI Contribution": f"{c.get('psi', 0):.4f}"
                        }
                        for c in cats
                    ])
                    st.dataframe(df_c_table, use_container_width=True, hide_index=True)

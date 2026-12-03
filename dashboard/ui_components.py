"""
Reusable UI helper components, custom CSS styles, and Plotly chart formatters.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any, List, Optional


def load_custom_css():
    """Injects modern CSS styling for a polished ML engineering platform."""
    st.markdown("""
    <style>
        /* Main container styling */
        .main .block-container {
            padding-top: 1.8rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        /* Metric card styling */
        .metric-card {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.05) 0%, rgba(255, 255, 255, 0.02) 100%);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 14px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        }

        .metric-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94a3b8;
            margin-bottom: 6px;
        }

        .metric-value {
            font-size: 2.1rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }

        .metric-sub {
            font-size: 0.8rem;
            color: #64748b;
            margin-top: 4px;
        }

        /* Status Badges */
        .badge-healthy {
            background-color: #064e3b;
            color: #34d399;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
            border: 1px solid #059669;
        }

        .badge-warning {
            background-color: #78350f;
            color: #fbbf24;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
            border: 1px solid #d97706;
        }

        .badge-critical {
            background-color: #7f1d1d;
            color: #f87171;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
            border: 1px solid #dc2626;
        }

        .badge-info {
            background-color: #1e3a8a;
            color: #60a5fa;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
            border: 1px solid #2563eb;
        }

        /* Action card */
        .action-card {
            background: rgba(30, 41, 59, 0.6);
            border-left: 4px solid #38bdf8;
            border-radius: 6px;
            padding: 14px 18px;
            margin-bottom: 12px;
        }

        .action-card-high {
            border-left-color: #ef4444;
        }

        .action-card-medium {
            border-left-color: #f59e0b;
        }

        .action-card-low {
            border-left-color: #10b981;
        }

        /* Header banner */
        .header-banner {
            background: linear-gradient(90deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            padding: 20px 24px;
            margin-bottom: 24px;
        }
    </style>
    """, unsafe_allow_html=True)


def render_metric_card(title: str, value: Any, sub: str = "", status: str = "info"):
    color_map = {
        "healthy": "#10b981",
        "warning": "#f59e0b",
        "critical": "#ef4444",
        "info": "#38bdf8",
    }
    accent = color_map.get(status.lower(), "#38bdf8")
    st.markdown(f"""
    <div class="metric-card" style="border-top: 3px solid {accent};">
        <div class="metric-title">{title}</div>
        <div class="metric-value" style="color: {accent};">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def render_health_gauge(score: float, status: str) -> go.Figure:
    """Creates a modern radial gauge for the composite Health Score."""
    color_map = {
        "HEALTHY": "#10b981",
        "WARNING": "#f59e0b",
        "CRITICAL": "#ef4444"
    }
    bar_color = color_map.get(status.upper(), "#38bdf8")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>MODEL HEALTH</b><br><span style='font-size:0.8em; color:{bar_color}'>{status}</span>", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': bar_color, 'thickness': 0.28},
            'bgcolor': "rgba(255, 255, 255, 0.05)",
            'borderwidth': 1,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 65], 'color': 'rgba(239, 68, 68, 0.15)'},
                {'range': [65, 85], 'color': 'rgba(245, 158, 11, 0.15)'},
                {'range': [85, 100], 'color': 'rgba(16, 185, 129, 0.15)'}
            ],
            'threshold': {
                'line': {'color': "#ffffff", 'width': 3},
                'thickness': 0.8,
                'value': score
            }
        }
    ))

    fig.update_layout(
        height=260,
        margin=dict(l=25, r=25, t=40, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "#f8fafc", 'family': "sans-serif"}
    )
    return fig

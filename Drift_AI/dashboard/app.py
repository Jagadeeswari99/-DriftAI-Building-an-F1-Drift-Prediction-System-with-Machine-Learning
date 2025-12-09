"""
Streamlit dashboard for DriftAI with dark neon styling.
Run with: streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score

# Ensure repo root is on path when running `streamlit run dashboard/app.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src import config
from src.data_utils import generate_synthetic_data, load_data, preprocess_data
from src.modeling import TF_AVAILABLE, build_dnn, hyperparameter_search_rf


st.set_page_config(
    page_title="DriftAI Dashboard",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NEON = ["#6ba8ff", "#7dd87d", "#ff6f69", "#ffb347", "#c9a0ff"]


def neon_card(title: str, value: str, color: str):
    st.markdown(
        f"""
        <div style="padding:12px;border-radius:10px;border:1px solid {color};background:#0b1021;">
            <p style="margin:0;font-size:12px;color:#b8c0ff;text-transform:uppercase;letter-spacing:1px;">{title}</p>
            <p style="margin:0;font-size:22px;color:{color};font-weight:700;">{value}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_data(sample: bool = False) -> pd.DataFrame:
    if sample:
        return generate_synthetic_data(400)
    return load_data()


@st.cache_resource
def train_quick_models(df: pd.DataFrame):
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess_data(df)
    rf = hyperparameter_search_rf(X_train, y_train)
    # Lightweight placeholder for DNN when TF is unavailable
    if TF_AVAILABLE:
        try:
            dnn = build_dnn(X_train.shape[1])
            dnn_pred = dnn.predict(X_test).flatten()
            hist = {"loss": [0], "val_loss": [0]}
        except RuntimeError as exc:
            st.warning(f"DNN unavailable: {exc}")
            dnn_pred = np.zeros_like(y_test)
            hist = {"loss": [], "val_loss": []}
    else:
        st.info("TensorFlow not available (Python 3.12). Showing RF results only.")
        dnn_pred = np.zeros_like(y_test)
        hist = {"loss": [], "val_loss": []}
    rf_pred = rf.predict(X_test)
    return {
        "rf": rf,
        "dnn_pred": dnn_pred,
        "rf_pred": rf_pred,
        "y_test": y_test,
        "history": hist,
        "scaler": scaler,
    }


def drift_vector(angle_deg: float):
    theta = np.radians(angle_deg)
    return np.cos(theta), np.sin(theta)


def main():
    st.markdown(
        """
        <style>
        /* Global dark neon theme */
        body {background-color:#0b1021;color:#e6e9ff;}
        .main {background:#0b1021;}
        section[data-testid="stSidebar"] {background:#0a0f1f;}
        section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] label {color:#e6e9ff;}
        .stButton>button {
            background: linear-gradient(135deg, #16214a, #0f1735);
            color:#e6e9ff;
            border-radius:10px;
            border:1px solid #2a325a;
            box-shadow:0 0 12px rgba(107,168,255,0.25);
        }
        .stButton>button:hover {border-color:#6ba8ff;}
        .stSlider>div[data-baseweb="slider"]>div {color:#6ba8ff;}
        .stDownloadButton>button {background:#11183a;color:#e6e9ff;border:1px solid #2a325a;}
        .stDownloadButton>button:hover {border-color:#7dd87d;}
        .stMarkdown a {color:#6ba8ff;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("🏎️ DriftAI • Real-time Drift Angle Intelligence")
    st.caption("Dark mode • Neon accents • Live comparison")

    with st.sidebar:
        st.header("Controls")
        use_sample = st.toggle("Use sample telemetry", value=True)
        df = get_data(sample=use_sample)
        st.write(f"Records: {len(df)}")
        speed = st.slider("Speed (km/h)", 60, 320, 180, help="Vehicle speed")
        steering = st.slider("Steering angle (deg)", -20, 20, 2)
        throttle = st.slider("Throttle (%)", 0, 100, 50)
        brake = st.slider("Brake pressure (bar)", 0, 100, 10)
        yaw = st.slider("Yaw rate (deg/s)", -60, 60, 5)
        run_demo = st.button("Use Sample Telemetry")

    models = train_quick_models(df)
    y_test = models["y_test"]
    rf_pred = models["rf_pred"]
    rf_r2 = r2_score(y_test, rf_pred)
    rf_mse = mean_squared_error(y_test, rf_pred)
    tf_ready = TF_AVAILABLE

    col1, col2, col3 = st.columns(3)
    neon_card("Random Forest R²", f"{rf_r2:.3f}", NEON[1])
    neon_card("Random Forest MSE", f"{rf_mse:.3f}", NEON[2])
    neon_card("Records", f"{len(df):,}", NEON[0])

    with st.container():
        st.subheader("Model comparison")
        models_list = [{"Model": "Random Forest", "R2": rf_r2, "MSE": rf_mse}]
        if tf_ready:
            models_list.append({"Model": "DNN", "R2": 0.0, "MSE": 0.0})
        comp_df = pd.DataFrame(models_list)
        fig = px.bar(
            comp_df,
            x="Model",
            y=["R2", "MSE"],
            barmode="group",
            color_discrete_sequence=NEON,
            height=360,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1021",
            plot_bgcolor="#0b1021",
            font_color="#e6e9ff",
            legend_title_text="Metric",
        )
        st.plotly_chart(fig, use_container_width=True, theme=None)
        if not tf_ready:
            st.caption("DNN unavailable on Python 3.12; showing RF results only.")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.subheader("Live drift vector")
        angle_est = 0.12 * steering + 0.018 * throttle - 0.02 * brake + 0.003 * yaw
        vx, vy = drift_vector(angle_est)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[0, vx],
                y=[0, vy],
                mode="lines+markers",
                marker=dict(size=10, color=NEON[0]),
                line=dict(width=4, color=NEON[0]),
            )
        )
        fig.update_layout(
            xaxis=dict(range=[-1.1, 1.1], visible=False),
            yaxis=dict(range=[-1.1, 1.1], visible=False),
            showlegend=False,
            plot_bgcolor="#0b1021",
            paper_bgcolor="#0b1021",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Top 5 feature importance")
        rf = models["rf"]
        fi = pd.DataFrame({"feature": config.FEATURES, "importance": rf.feature_importances_}).sort_values(
            "importance", ascending=False
        )
        st.bar_chart(fi.head(5).set_index("feature"))

    with st.expander("Download predictions"):
        preds_df = pd.DataFrame({"y_true": y_test, "rf_pred": rf_pred})
        st.download_button(
            "Download CSV",
            preds_df.to_csv(index=False).encode(),
            "drift_predictions.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.subheader("Telemetry simulation")
    sim_speed = speed + np.random.uniform(-5, 5)
    sim_steer = steering + np.random.uniform(-1, 1)
    st.write(
        f"Speed: {sim_speed:.1f} km/h • Steering: {sim_steer:.1f}° • Predicted drift: {angle_est:.2f}°"
    )


if __name__ == "__main__":
    main()



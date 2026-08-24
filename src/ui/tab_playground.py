"""
Tab 1: Live Signal Playground & Plotly Spectral Visualizer.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from config.settings import FEATURE_NAMES, COLOR_MINE_RED, COLOR_ROCK_GREEN, COLOR_ACCENT_CYAN
from src.ui.components import render_risk_alert, render_empty_state


def render_tab_playground(
    sample_to_predict: np.ndarray | None,
    true_label: str | None,
    sample_idx_selected: int | None,
    active_pipeline,
    onnx_engine,
    engine_mode: str,
    X_raw: np.ndarray,
    y_raw: np.ndarray
):
    st.header("Real-Time Target Acoustic Signal Identification")
    st.caption("Inspect live 60-band acoustic frequency curves, evaluate model predictions, and compare against historical benchmarks.")

    if sample_to_predict is None:
        render_empty_state(
            title="No Acoustic Target Loaded",
            subtitle="Please select a benchmark sample ID, generate a random target, or upload a custom CSV file from the sidebar controls.",
            icon="📡"
        )
        return

    col_pred, col_spec = st.columns([1.1, 2.1])

    # Perform Inference with error handling
    pred_class = 0
    mine_prob = 0.5

    if engine_mode == "ONNX Runtime Engine" and onnx_engine and onnx_engine.is_available():
        try:
            pred_class, mine_prob = onnx_engine.predict(sample_to_predict)
        except Exception:
            pred_class = int(active_pipeline.predict(sample_to_predict)[0])
            mine_prob = float(active_pipeline.predict_proba(sample_to_predict)[0][1])
    else:
        pred_class = int(active_pipeline.predict(sample_to_predict)[0])
        mine_prob = float(active_pipeline.predict_proba(sample_to_predict)[0][1])

    with col_pred:
        st.subheader("Target Classification")
        if pred_class == 1:
            st.markdown('<div class="badge-mine">🚨 TARGET DETECTED: MINE</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="badge-rock">🪨 TARGET DETECTED: ROCK</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.write(f"**Mine Confidence Score**: `{mine_prob * 100:.2f}%`")
        st.progress(float(mine_prob))

        render_risk_alert(mine_prob)

        if true_label:
            st.markdown("---")
            if (pred_class == 1 and true_label == "Mine") or (pred_class == 0 and true_label == "Rock"):
                st.caption(f"Ground Truth Label: **{true_label}** ✅ (Prediction Matches Ground Truth)")
            else:
                st.caption(f"Ground Truth Label: **{true_label}** ⚠️ (Boundary Acoustic Overlap)")

        if sample_idx_selected is not None:
            st.caption(f"Benchmark Sample Reference ID: `#{sample_idx_selected:03d}`")

    with col_spec:
        st.subheader("Acoustic Spectral Profile vs. Baseline Means")
        freq_labels = [f"F{i}" for i in range(1, 61)]

        mine_samples = X_raw[y_raw == 1]
        rock_samples = X_raw[y_raw == 0]

        mine_mean = mine_samples.mean(axis=0)
        mine_std = mine_samples.std(axis=0)
        rock_mean = rock_samples.mean(axis=0)
        rock_std = rock_samples.std(axis=0)

        fig = go.Figure()

        # Mine Confidence Band (+/- 1 std)
        fig.add_trace(go.Scatter(
            x=freq_labels + freq_labels[::-1],
            y=np.concatenate([np.clip(mine_mean + mine_std, 0, 1.2), np.clip((mine_mean - mine_std)[::-1], 0, 1.2)]),
            fill='toself',
            fillcolor='rgba(255, 23, 68, 0.12)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip",
            showlegend=False,
            name="Mine ±1 std"
        ))

        # Rock Confidence Band (+/- 1 std)
        fig.add_trace(go.Scatter(
            x=freq_labels + freq_labels[::-1],
            y=np.concatenate([np.clip(rock_mean + rock_std, 0, 1.2), np.clip((rock_mean - rock_std)[::-1], 0, 1.2)]),
            fill='toself',
            fillcolor='rgba(0, 230, 118, 0.12)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip",
            showlegend=False,
            name="Rock ±1 std"
        ))

        # Baselines
        fig.add_trace(go.Scatter(
            x=freq_labels, y=mine_mean, mode='lines', name='Mine Mean Baseline',
            line=dict(color=COLOR_MINE_RED, width=2, dash='dash')
        ))
        fig.add_trace(go.Scatter(
            x=freq_labels, y=rock_mean, mode='lines', name='Rock Mean Baseline',
            line=dict(color=COLOR_ROCK_GREEN, width=2, dash='dash')
        ))

        # Target Signal Line
        fig.add_trace(go.Scatter(
            x=freq_labels, y=sample_to_predict[0], mode='lines+markers', name='Target Input Signal',
            line=dict(color=COLOR_ACCENT_CYAN, width=3),
            marker=dict(size=5, color=COLOR_ACCENT_CYAN)
        ))

        fig.update_layout(
            xaxis_title="Frequency Bands (Freq_1 to Freq_60)",
            yaxis_title="Normalized Acoustic Energy Spectrum",
            yaxis=dict(range=[-0.02, 1.05]),
            template="plotly_dark",
            height=380,
            margin=dict(l=20, r=20, t=20, b=80),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5
            )
        )
        st.plotly_chart(fig, use_container_width=True)

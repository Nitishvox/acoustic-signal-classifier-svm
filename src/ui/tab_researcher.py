"""
Tab 2: Researcher Diagnostics & Model Interpretability.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from config.settings import EXPECTED_PCA_VARIANCE, COLOR_MINE_RED, COLOR_ROCK_GREEN, COLOR_ACCENT_CYAN, COLOR_ACCENT_AMBER
from src.utils.diagnostics import get_pca_variance_info, find_top_k_nearest_neighbors
from src.ui.components import render_empty_state


def render_tab_researcher(
    active_pipeline,
    sample_to_predict: np.ndarray | None,
    sample_idx_selected: int | None,
    X_raw: np.ndarray,
    y_raw: np.ndarray
):
    st.header("Pipeline Interpretability & Latent Vector Space Analysis")
    st.caption("Investigate principal component dimensionality reduction, decision boundary distributions, and acoustic neighbor manifolds.")

    col_pca, col_scatter = st.columns(2)

    pca_step = active_pipeline.named_steps["pca"]
    scaler_step = active_pipeline.named_steps["scaler"]

    with col_pca:
        st.subheader("43-Component PCA Variance Preservation")
        ind_variance, cum_variance = get_pca_variance_info(active_pipeline)

        fig_var = go.Figure()
        fig_var.add_trace(go.Bar(
            x=list(range(1, 44)), y=ind_variance, name="Individual Component Variance (%)",
            marker_color="#1E88E5"
        ))
        fig_var.add_trace(go.Scatter(
            x=list(range(1, 44)), y=cum_variance, mode="lines+markers", name="Cumulative Variance (%)",
            line=dict(color=COLOR_ACCENT_AMBER, width=2)
        ))
        fig_var.add_hline(
            y=EXPECTED_PCA_VARIANCE, line_dash="dash", line_color=COLOR_MINE_RED,
            annotation_text=f"Target {EXPECTED_PCA_VARIANCE}% Variance",
            annotation_position="bottom right"
        )
        fig_var.update_layout(
            xaxis_title="Principal Components (1 to 43)",
            yaxis_title="Explained Variance Ratio (%)",
            template="plotly_dark",
            height=370,
            margin=dict(l=20, r=20, t=20, b=80),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5
            )
        )
        st.plotly_chart(fig_var, use_container_width=True)

    with col_scatter:
        st.subheader("Latent Space Manifold (PCA PC1 vs PC2)")

        X_scaled = scaler_step.transform(X_raw)
        X_pca = pca_step.transform(X_scaled)

        df_pca_viz = pd.DataFrame({
            "PC1": X_pca[:, 0],
            "PC2": X_pca[:, 1],
            "Class": ["Mine" if l == 1 else "Rock" for l in y_raw],
            "Sample_ID": [f"#{i:03d}" for i in range(len(X_raw))]
        })

        fig_scat = px.scatter(
            df_pca_viz, x="PC1", y="PC2", color="Class",
            color_discrete_map={"Mine": COLOR_MINE_RED, "Rock": COLOR_ROCK_GREEN},
            hover_data=["Sample_ID"],
            template="plotly_dark"
        )

        if sample_to_predict is not None:
            samp_scaled = scaler_step.transform(sample_to_predict)
            samp_pca = pca_step.transform(samp_scaled)
            fig_scat.add_trace(go.Scatter(
                x=[samp_pca[0, 0]], y=[samp_pca[0, 1]],
                mode="markers", name="Active Target Sample",
                marker=dict(size=16, color=COLOR_ACCENT_CYAN, symbol="star", line=dict(width=2, color="white"))
            ))

        fig_scat.update_layout(
            height=370,
            margin=dict(l=20, r=20, t=20, b=80),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5
            )
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    st.divider()
    st.subheader("Acoustic Nearest Neighbors in 43-D PCA Vector Space")
    st.caption("Identifies the 3 most acoustically resonant historical training samples using Euclidean metric in latent 43-D PCA space.")

    if sample_to_predict is not None:
        neighbors = find_top_k_nearest_neighbors(
            pipeline=active_pipeline,
            target_sample=sample_to_predict,
            X_baseline=X_raw,
            y_baseline=y_raw,
            target_idx=sample_idx_selected,
            k=3
        )

        col_nn1, col_nn2, col_nn3 = st.columns(3)
        cols_nn = [col_nn1, col_nn2, col_nn3]

        for rank, neighbor in enumerate(neighbors):
            with cols_nn[rank]:
                badge_class = "badge-mine" if neighbor['class'] == "Mine" else "badge-rock"
                icon = "🚨" if neighbor['class'] == "Mine" else "🪨"
                
                st.markdown(f"#### Rank #{rank+1} Acoustic Match")
                st.markdown(f"Reference ID: **`#{neighbor['id']:03d}`** | Distance: **`{neighbor['distance']:.4f}`**")
                st.markdown(f'<div class="{badge_class}" style="padding: 4px 12px; font-size: 0.85rem; margin-bottom: 8px;">{icon} Historical: {neighbor["class"]}</div>', unsafe_allow_html=True)

                # Mini comparison chart with uniform y-axis scaling [0.0, 1.05]
                fig_mini = go.Figure()
                fig_mini.add_trace(go.Scatter(
                    y=sample_to_predict[0], mode='lines', name='Target Sample', line=dict(color=COLOR_ACCENT_CYAN, width=2)
                ))
                fig_mini.add_trace(go.Scatter(
                    y=neighbor['features'], mode='lines', name=f"Match #{neighbor['id']}",
                    line=dict(color=COLOR_ACCENT_AMBER, width=2, dash='dot')
                ))
                fig_mini.update_layout(
                    height=200,
                    yaxis=dict(range=[-0.02, 1.05], title="Normalized Energy"),
                    xaxis=dict(title="Frequency Bands"),
                    template="plotly_dark",
                    margin=dict(l=10, r=10, t=10, b=40),
                    legend=dict(
                        orientation="h",
                        yanchor="top",
                        y=-0.35,
                        xanchor="center",
                        x=0.5
                    )
                )
                st.plotly_chart(fig_mini, use_container_width=True)
    else:
        render_empty_state(
            title="Nearest Neighbor Search Inactive",
            subtitle="Load or select a target sample from the sidebar to calculate acoustic nearest neighbors.",
            icon="🔍"
        )

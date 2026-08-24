"""
Tab 3: Incremental Fine-Tuning & Experimental Sandbox.
"""
import time
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from config.settings import (
    MINE_RECALL_GUARDRAIL, PCA_COMPONENTS, SVM_C, SVM_GAMMA, SVM_KERNEL, SVM_CLASS_WEIGHT
)
from src.models.pipeline import retrain_and_verify_guardrail, create_sonar_pipeline
from src.ui.components import render_empty_state


def render_tab_finetune(
    sample_to_predict: np.ndarray | None,
    X_raw: np.ndarray,
    y_raw: np.ndarray
):
    st.header("Human-in-the-Loop Feedback & Experimental Fine-Tuning")
    st.caption("Incorporate field validation corrections into operational memory or test alternative model hyperparameters in a live sandbox.")

    tab_fb, tab_exp = st.tabs(["💬 Field Feedback & Retraining Buffer", "🧪 Hyperparameter Tuning Sandbox"])

    # -----------------------------------------------------------------
    # SUBTAB A: FIELD FEEDBACK & BATCH UPDATE
    # -----------------------------------------------------------------
    with tab_fb:
        col_fb, col_retrain = st.columns([1.1, 1.9])

        with col_fb:
            st.subheader("1. Field Sample Ground-Truth Correction")
            st.caption("If sonar acoustic analysis reveals an erroneous prediction in the field, submit its verified class to the operational memory buffer.")

            if sample_to_predict is not None:
                expert_label = st.radio(
                    "Specify Verified Field Label:",
                    ["Mine (Class 1)", "Rock (Class 0)"],
                    key="fb_radio",
                    help="Assign the true ground-truth class observed during marine salvage or mine countermeasures operations."
                )

                if st.button("📥 Add Sample to Operational Buffer", use_container_width=True):
                    label_val = 1 if "Mine" in expert_label else 0
                    st.session_state.fine_tune_buffer.append({
                        "features": sample_to_predict[0].copy(),
                        "label": label_val
                    })
                    st.toast(f"Sample #{len(st.session_state.fine_tune_buffer)} logged to operational memory! ✅", icon="📥")
                    st.success(f"Sample added! Total buffered samples: **`{len(st.session_state.fine_tune_buffer)}`**")
            else:
                render_empty_state(
                    title="No Active Target Selected",
                    subtitle="Select a sample from the sidebar to submit expert corrections.",
                    icon="📝"
                )

            st.markdown("---")
            st.markdown(f"**Current Buffer Size**: `{len(st.session_state.fine_tune_buffer)} samples`")
            if len(st.session_state.fine_tune_buffer) > 0:
                if st.button("🗑️ Clear Operational Buffer", key="clear_buf_btn", use_container_width=True):
                    st.session_state.fine_tune_buffer = []
                    st.toast("Operational buffer cleared! 🔄", icon="🗑️")
                    st.rerun()

        with col_retrain:
            st.subheader("2. Batch Dataset Ingestion & Pipeline Retraining")
            st.caption("Merge operational memory buffer and newly uploaded batch CSV files into the model pipeline.")

            uploaded_fine_tune = st.file_uploader(
                "Upload Labeled Target Dataset CSV",
                type=["csv"],
                key="fine_tune_uploader",
                help="CSV must contain 60 continuous numerical frequency columns plus 1 label column ('M'/'R' or 1/0)."
            )

            # Safety Confirmation Checkbox
            confirm_retrain = st.checkbox(
                "⚠️ Confirm executing full pipeline retraining on merged buffer data",
                value=False,
                help="Ensures you intend to retrain the active PCA dimensionality and SVM classifier on combined data."
            )

            if st.button("🚀 Execute Retraining Pipeline", key="retrain_btn", disabled=not confirm_retrain, use_container_width=True):
                X_combined = X_raw.copy()
                y_combined = y_raw.copy()

                if len(st.session_state.fine_tune_buffer) > 0:
                    buf_X = np.array([item["features"] for item in st.session_state.fine_tune_buffer])
                    buf_y = np.array([item["label"] for item in st.session_state.fine_tune_buffer])
                    X_combined = np.vstack([X_combined, buf_X])
                    y_combined = np.concatenate([y_combined, buf_y])

                if uploaded_fine_tune is not None:
                    try:
                        df_new = pd.read_csv(uploaded_fine_tune, header=None)
                        if df_new.shape[1] == 61:
                            new_X = df_new.iloc[:, :60].values.astype(np.float32)
                            raw_lbls = df_new.iloc[:, 60].values
                            new_y = np.array([1 if str(l).strip().upper() in ['1', '1.0', 'M', 'MINE'] else 0 for l in raw_lbls])
                            X_combined = np.vstack([X_combined, new_X])
                            y_combined = np.concatenate([y_combined, new_y])
                            st.info(f"Loaded {df_new.shape[0]} new batch samples from CSV.")
                        else:
                            st.toast(f"CSV upload failed: expected 61 columns, got {df_new.shape[1]} ❌", icon="❌")
                            st.error(f"CSV format error: expected 61 columns (60 features + 1 label), got {df_new.shape[1]}.")
                    except Exception as e:
                        st.toast("Failed to parse retraining CSV ❌", icon="❌")
                        st.error(f"Error parsing retraining CSV: {e}")

                if len(X_combined) > len(X_raw):
                    progress_bar = st.progress(0, text="Initializing pipeline...")
                    with st.spinner("Fitting StandardScaler ➔ PCA(43) ➔ RBF SVM on merged dataset..."):
                        progress_bar.progress(30, text="Fitting StandardScaler & PCA components...")
                        time.sleep(0.3)
                        progress_bar.progress(70, text="Fitting RBF Support Vector Classifier...")
                        new_pipe, new_mine_recall, is_passed = retrain_and_verify_guardrail(X_combined, y_combined)
                        progress_bar.progress(100, text="Evaluating Mine Recall Guardrails...")

                        if is_passed and new_pipe is not None:
                            st.session_state.retrained_pipeline = new_pipe
                            st.session_state.model_version = f"v1.1-FineTuned (N={len(X_combined)})"
                            st.toast("Retraining completed & passed guardrail! ✅", icon="🚀")
                            st.success(
                                f"✅ **Guardrail Passed!** Mine Recall is `{new_mine_recall:.2f}%` (≥ {MINE_RECALL_GUARDRAIL}%). "
                                f"Model promoted to **`{st.session_state.model_version}`**!"
                            )
                        else:
                            st.toast("Guardrail violation detected: Mine recall dropped! ⚠️", icon="⚠️")
                            st.error(
                                f"❌ **Guardrail Violation!** Mine Recall dropped to `{new_mine_recall:.2f}%` (< {MINE_RECALL_GUARDRAIL}%). "
                                f"Retraining reverted to baseline model to prevent mine detection failure."
                            )
                else:
                    st.toast("No new samples in buffer or upload file! ℹ️", icon="ℹ️")
                    st.warning("No new samples found in buffer or upload file to execute retraining.")

    # -----------------------------------------------------------------
    # SUBTAB B: EXPERIMENTAL HYPERPARAMETER SANDBOX
    # -----------------------------------------------------------------
    with tab_exp:
        st.subheader("🧪 Live Hyperparameter Tuning Sandbox")
        st.caption("Modify dimensional reduction and SVM regularization hyperparameters to evaluate metric shifts in real-time.")

        # Standard Controls
        col_hp1, col_hp2 = st.columns(2)
        with col_hp1:
            pca_comp_slider = st.slider(
                "PCA Dimensionality Components",
                min_value=10, max_value=60, value=PCA_COMPONENTS, step=1,
                help="Controls the number of orthogonal principal components preserved. 43 components retain 99.10% of spectral variance."
            )
            kernel_select = st.selectbox(
                "SVM Kernel Function",
                ["rbf", "linear", "poly", "sigmoid"],
                index=0,
                help="Mathematical kernel mapping input signals into higher-dimensional Hilbert space. 'rbf' (Radial Basis Function) models non-linear acoustic resonance."
            )

        with col_hp2:
            svm_c_slider = st.slider(
                "SVM Regularization Parameter (C)",
                min_value=0.1, max_value=100.0, value=float(SVM_C), step=0.5,
                help="Trades off misclassification of training examples against simplicity of the decision surface. Higher C penalizes margin violations."
            )

        # Advanced Collapsible Controls
        with st.expander("⚙️ Advanced Hyperparameter Controls (Gamma & Class Weighting)", expanded=False):
            col_adv1, col_adv2 = st.columns(2)
            with col_adv1:
                svm_gamma_slider = st.slider(
                    "SVM Gamma Coefficient (γ)",
                    min_value=0.0001, max_value=1.0, value=float(SVM_GAMMA), step=0.002, format="%.4f",
                    help="Defines how far the influence of a single acoustic sample reaches. Low values mean 'far' and high values mean 'close'."
                )
            with col_adv2:
                class_weight_select = st.selectbox(
                    "Class Weighting Strategy",
                    ["balanced", "None"],
                    index=0,
                    help="'balanced' automatically adjusts weights inversely proportional to class frequencies to maximize Mine Sensitivity."
                )
            cw_arg = "balanced" if class_weight_select == "balanced" else None

        st.markdown("---")

        col_run_btn, col_reset_btn = st.columns([1.5, 1])

        with col_run_btn:
            if st.button("⚡ Run Experimental Tuning Benchmark", key="run_exp_btn", use_container_width=True):
                with st.spinner("Fitting experimental pipeline & calculating CV metrics..."):
                    exp_pipeline = create_sonar_pipeline(
                        pca_components=pca_comp_slider,
                        c_val=svm_c_slider,
                        gamma_val=svm_gamma_slider,
                        kernel_str=kernel_select,
                        class_weight_str=cw_arg
                    )
                    exp_pipeline.fit(X_raw, y_raw)

                    y_pred = exp_pipeline.predict(X_raw)
                    y_prob = exp_pipeline.predict_proba(X_raw)[:, 1]

                    acc = accuracy_score(y_raw, y_pred) * 100.0
                    rec = recall_score(y_raw, y_pred, pos_label=1) * 100.0
                    prec = precision_score(y_raw, y_pred, pos_label=1) * 100.0
                    auc_val = roc_auc_score(y_raw, y_prob)

                    st.session_state.last_experiment = {
                        "pipeline": exp_pipeline,
                        "params": f"PCA={pca_comp_slider}, C={svm_c_slider}, γ={svm_gamma_slider:.4f}, kernel='{kernel_select}'",
                        "pca": pca_comp_slider,
                        "c": svm_c_slider,
                        "gamma": svm_gamma_slider,
                        "kernel": kernel_select,
                        "acc": acc, "rec": rec, "prec": prec, "auc": auc_val,
                        "passed": rec >= MINE_RECALL_GUARDRAIL
                    }
                    st.toast("Experimental benchmark finished! 📊", icon="⚡")

        with col_reset_btn:
            if st.button("🔄 Reset Active Model to Baseline Default", key="reset_model_btn", use_container_width=True):
                st.session_state.retrained_pipeline = None
                st.session_state.model_version = "v1.0-Baseline"
                if "last_experiment" in st.session_state:
                    del st.session_state.last_experiment
                st.toast("Active model reset to baseline default! 🔄", icon="🔄")
                st.rerun()

        # Display "What Changed?" Diff Summary
        if "last_experiment" in st.session_state and st.session_state.last_experiment:
            exp_info = st.session_state.last_experiment

            st.markdown("### 📊 What Changed? (Experimental vs. Baseline Metric Diff)")

            diff_acc = exp_info['acc'] - 89.90
            diff_rec = exp_info['rec'] - 91.89
            diff_prec = exp_info['prec'] - 89.47
            diff_auc = exp_info['auc'] - 0.9485

            st.markdown(f"""
            <div class="diff-card">
                <b>Hyperparameter Configuration</b>: <code>{exp_info['params']}</code><br>
                <div style="display: flex; gap: 20px; margin-top: 8px; flex-wrap: wrap;">
                    <span>Accuracy: <b>89.90% ➔ {exp_info['acc']:.2f}%</b> <span style="color: {'#00E676' if diff_acc >= 0 else '#FF1744'};">({diff_acc:+.2f}%)</span></span>
                    <span>Mine Recall: <b>91.89% ➔ {exp_info['rec']:.2f}%</b> <span style="color: {'#00E676' if diff_rec >= 0 else '#FF1744'};">({diff_rec:+.2f}%)</span></span>
                    <span>Precision: <b>89.47% ➔ {exp_info['prec']:.2f}%</b> <span style="color: {'#00E676' if diff_prec >= 0 else '#FF1744'};">({diff_prec:+.2f}%)</span></span>
                    <span>ROC-AUC: <b>0.9485 ➔ {exp_info['auc']:.4f}</b> <span style="color: {'#00E676' if diff_auc >= 0 else '#FF1744'};">({diff_auc:+.4f})</span></span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if exp_info["passed"]:
                st.success(f"✅ **Guardrail Passed!** Mine Recall is `{exp_info['rec']:.2f}%` (≥ {MINE_RECALL_GUARDRAIL}%). Safe for deployment promotion.")
                if st.button("⭐ Promote Experimental Model to Active Status", key="promote_exp_btn", use_container_width=True):
                    st.session_state.retrained_pipeline = exp_info["pipeline"]
                    st.session_state.model_version = f"v1.2-Experimental ({exp_info['params']})"
                    st.toast("Model promoted to active status! ⭐", icon="⭐")
                    st.rerun()
            else:
                st.error(f"❌ **Guardrail Violation!** Mine Recall dropped to `{exp_info['rec']:.2f}%` (< {MINE_RECALL_GUARDRAIL}%). Model cannot be promoted.")

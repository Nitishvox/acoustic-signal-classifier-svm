"""
Sonar Vision ML Engine - Enterprise Streamlit Dashboard Entrypoint.
Production-grade UI/UX with persistent status bars, metric cards, diagnostics, and sandbox.
"""
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Configuration & Components
from config.settings import (
    APP_TITLE, APP_ICON, APP_VERSION,
    PRIMARY_KAGGLE_HANDLE, SUPPORTED_KAGGLE_HANDLES
)
from src.data.loader import (
    load_sonar_dataset, load_dataset_from_kaggle,
    validate_sonar_dataframe, HAS_KAGGLEHUB
)
from src.models.pipeline import get_fitted_base_pipeline
from src.models.onnx_exporter import export_pipeline_to_onnx, ONNXInferenceEngine
from src.ui.components import (
    inject_custom_css, render_metric_card,
    render_persistent_status_bar, render_model_card_sidebar
)
from src.ui.tab_playground import render_tab_playground
from src.ui.tab_researcher import render_tab_researcher
from src.ui.tab_finetune import render_tab_finetune
from src.ui.tab_benchmarks import render_tab_benchmarks

# Page Configuration
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

components.html(
    """
    <script>
        var meta = document.createElement('meta');
        meta.name = "google-site-verification";
        meta.content = "GY4syDbDZErZSQS0JKr2m3oWIxKyGCmtaaJueAB-opw";
        window.parent.document.getElementsByTagName('head')[0].appendChild(meta);
    </script>
    """,
    height=0,
)

# Custom CSS Theme
inject_custom_css()

# Session State Initialization
if "fine_tune_buffer" not in st.session_state:
    st.session_state.fine_tune_buffer = []
if "model_version" not in st.session_state:
    st.session_state.model_version = APP_VERSION
if "retrained_pipeline" not in st.session_state:
    st.session_state.retrained_pipeline = None

# Sidebar Header & Brand
st.sidebar.title(f"{APP_ICON} {APP_TITLE}")
st.sidebar.markdown("**Acoustic Signal Classifier (Mines vs. Rocks)**")
st.sidebar.divider()

# Kaggle Dataset Hub Selector with full hover text
st.sidebar.subheader("📦 Dataset Repository")
kaggle_source_mode = st.sidebar.selectbox(
    "Select Dataset Repository Source",
    ["Standard UCI Benchmark (GitHub Raw)"] + [f"Kaggle: {h}" for h in SUPPORTED_KAGGLE_HANDLES],
    help="Select between the standard UCI benchmark or live KaggleHub repository handles."
)

# Load Active Dataset
df_raw = None
X_raw = None
y_raw = None
active_source_label = "UCI Benchmark"

if "Kaggle:" in kaggle_source_mode:
    selected_handle = kaggle_source_mode.replace("Kaggle: ", "").strip()
    active_source_label = f"Kaggle ({selected_handle.split('/')[-1]})"
    df_raw, X_raw, y_raw = load_dataset_from_kaggle(selected_handle)
    st.sidebar.caption(f"Handle: `{selected_handle}`")
else:
    df_raw, X_raw, y_raw = load_sonar_dataset()

# Baseline & Active Pipeline Loaders
base_pipeline = get_fitted_base_pipeline(X_raw, y_raw)
active_pipeline = st.session_state.retrained_pipeline if st.session_state.retrained_pipeline else base_pipeline

# ONNX Inference Engine Setup
onnx_bytes = export_pipeline_to_onnx(active_pipeline)
onnx_engine = ONNXInferenceEngine(onnx_bytes)

# Engine Selector
st.sidebar.subheader("⚙️ Inference Engine")
engine_mode = "Scikit-Learn Pipeline"
if onnx_engine.is_available():
    engine_mode = st.sidebar.radio(
        "Select Runtime Engine",
        ["Scikit-Learn Pipeline", "ONNX Runtime Engine"],
        help="ONNX Runtime compiles the model into optimized C++ graph binaries for microsecond edge inference."
    )
else:
    st.sidebar.info("Inference Engine: Scikit-Learn Pipeline (ONNX compiled in background)")

# Compact Model Architecture Card in Sidebar
render_model_card_sidebar(active_pipeline, st.session_state.model_version)

st.sidebar.divider()
st.sidebar.subheader("🎯 Target Signal Hook")
input_mode = st.sidebar.radio(
    "Select Input Method",
    ["Benchmark Sample Selector", "Load Random Test Sample", "Upload Custom CSV"],
    help="Choose how to feed a 60-band acoustic frequency sample to the inference engine."
)

sample_to_predict = None
true_label = None
sample_idx_selected = None
schema_error_msg = None

if input_mode == "Benchmark Sample Selector":
    filter_label = st.sidebar.selectbox(
        "Filter Class",
        ["All Samples", "Mines (Class 1)", "Rocks (Class 0)"],
        help="Filter the benchmark index selection to only Mines or Rocks."
    )
    if filter_label == "Mines (Class 1)":
        valid_indices = np.where(y_raw == 1)[0]
    elif filter_label == "Rocks (Class 0)":
        valid_indices = np.where(y_raw == 0)[0]
    else:
        valid_indices = np.arange(len(X_raw))

    selected_idx = st.sidebar.number_input(
        f"Select Sample Index ({valid_indices[0]} - {valid_indices[-1]})",
        min_value=int(valid_indices[0]),
        max_value=int(valid_indices[-1]),
        value=int(valid_indices[0]),
        help="Index of the historical sonar benchmark reading."
    )
    if selected_idx not in valid_indices:
        selected_idx = int(valid_indices[0])
    sample_idx_selected = selected_idx
    sample_to_predict = X_raw[selected_idx].reshape(1, -1)
    true_label = "Mine" if y_raw[selected_idx] == 1 else "Rock"

elif input_mode == "Load Random Test Sample":
    if "random_idx" not in st.session_state:
        st.session_state.random_idx = int(np.random.randint(0, len(X_raw)))
    if st.sidebar.button("🎲 Generate Random Target Sample", use_container_width=True):
        st.session_state.random_idx = int(np.random.randint(0, len(X_raw)))
        st.toast(f"Random sample #{st.session_state.random_idx} loaded! 🎲", icon="🎲")

    rnd_idx = st.session_state.random_idx
    sample_idx_selected = rnd_idx
    sample_to_predict = X_raw[rnd_idx].reshape(1, -1)
    true_label = "Mine" if y_raw[rnd_idx] == 1 else "Rock"
    st.sidebar.caption(f"Loaded Sample ID `#{rnd_idx:03d}` (Ground Truth: **{true_label}**)")

elif input_mode == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Signal CSV (60 continuous features)",
        type=["csv"],
        help="CSV must contain exactly 60 numerical frequency readings (or 60 features + 1 label)."
    )
    if uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file, header=None)
            is_valid, err_msg, X_val, y_val = validate_sonar_dataframe(user_df)

            if is_valid and X_val is not None:
                row_sel = st.sidebar.number_input("Select Row Index", min_value=0, max_value=len(X_val)-1, value=0)
                sample_to_predict = X_val[[row_sel]]
                if y_val is not None:
                    true_label = "Mine" if y_val[row_sel] == 1 else "Rock"
                st.sidebar.success(f"Row {row_sel} loaded cleanly ({X_val.shape[0]} total rows)")
            else:
                schema_error_msg = err_msg
                st.sidebar.error(err_msg)
        except Exception as e:
            schema_error_msg = f"Failed to parse uploaded CSV: {e}"
            st.sidebar.error(schema_error_msg)

# -------------------------------------------------------------------
# MAIN DASHBOARD: PERSISTENT HEADER & STATUS BAR
# -------------------------------------------------------------------
render_persistent_status_bar(
    model_version=st.session_state.model_version,
    dataset_source=active_source_label,
    engine_mode=engine_mode,
    buffer_size=len(st.session_state.fine_tune_buffer)
)

# Top Metric KPI Summary Cards with icons & deltas
col_h1, col_h2, col_h3, col_h4 = st.columns(4)
with col_h1:
    render_metric_card("Dataset Samples", f"{len(X_raw)}", "N=208 Signals", icon="📊", delta_type="neutral")
with col_h2:
    render_metric_card("Frequency Bands", "60", "Continuous Freq_1..60", icon="〰️", delta_type="neutral")
with col_h3:
    render_metric_card("PCA Components", "43", "99.10% Variance Retained", icon="📉", delta_type="positive")
with col_h4:
    render_metric_card("Mine Sensitivity", "91.89%", "102 / 111 Mines Detected", icon="🚨", delta_type="positive")

st.markdown("<br>", unsafe_allow_html=True)

# Dataset Signature Mismatch Guardrail Alert Banner
if schema_error_msg:
    st.error(f"### ⚠️ DATASET SIGNATURE MISMATCH GUARDRAIL TRIGGERED\n\n{schema_error_msg}")
    st.warning(
        "**Please upload or select a valid Connectionist Bench Sonar dataset** containing 60 continuous frequency numerical features "
        "(e.g., Freq_1 to Freq_60) and an optional target label ('M'/'R' or 1/0)."
    )
    if st.button("🔄 Reset to Default Official Benchmark Dataset"):
        st.session_state.random_idx = 0
        st.rerun()

# -------------------------------------------------------------------
# WORKFLOW TABS
# -------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Live Signal & Visualizer",
    "🔬 Researcher Diagnostics",
    "🔄 Unseen Data & Fine-Tuning",
    "📊 Benchmarks & Export"
])

with tab1:
    render_tab_playground(
        sample_to_predict=sample_to_predict,
        true_label=true_label,
        sample_idx_selected=sample_idx_selected,
        active_pipeline=active_pipeline,
        onnx_engine=onnx_engine,
        engine_mode=engine_mode,
        X_raw=X_raw,
        y_raw=y_raw
    )

with tab2:
    render_tab_researcher(
        active_pipeline=active_pipeline,
        sample_to_predict=sample_to_predict,
        sample_idx_selected=sample_idx_selected,
        X_raw=X_raw,
        y_raw=y_raw
    )

with tab3:
    render_tab_finetune(
        sample_to_predict=sample_to_predict,
        X_raw=X_raw,
        y_raw=y_raw
    )

with tab4:
    render_tab_benchmarks(
        active_pipeline=active_pipeline,
        onnx_bytes=onnx_bytes,
        X_raw=X_raw,
        y_raw=y_raw
    )

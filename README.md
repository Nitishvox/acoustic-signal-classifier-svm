# ⚓ Sonar Vision: Sonar Signal Classifier for Mines vs. Rocks

An interactive Streamlit machine learning app for sonar signal classification using a PCA and RBF SVM pipeline. Classify Connectionist Bench sonar signals as **Mines** or **Rocks** with scikit-learn or ONNX Runtime.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-green)

**Live App:** https://acoustic-signal-classifier-svm.streamlit.app/

**GitHub Repository:** https://github.com/Nitishvox/acoustic-signal-classifier-svm

---

## 📌 Project Overview

The **Sonar Vision ML Engine** operationalizes the Connectionist Bench (Sonar, Mines vs. Rocks) dataset ($N=208$ samples, 60 frequency bands $Freq_1$ to $Freq_{60}$). It uses a regularized dimensionality-reduction machine learning pipeline to maximize **Mine Sensitivity (Recall)** while maintaining high cross-validation accuracy.

### Model Architecture
$$\text{Raw Signal (60 Bands)} \xrightarrow{\quad\text{StandardScaler}\quad} \text{Scaled Features} \xrightarrow{\quad\text{PCA}(n=43)\quad} \text{Latent Space (99.1\% Variance)} \xrightarrow{\quad\text{SVC (RBF, C=25.33, }\gamma=0.0126\text{)}\quad} \hat{y} \in \{0, 1\}$$

- **PCA Information Retained**: $99.10\%$ across 43 components.
- **Primary Metric (Mine Sensitivity)**: **91.89%** ($102/111$ mines identified).
- **10-Fold CV Accuracy**: **89.90%** ($187/208$ classified correctly).
- **Mine Precision**: **89.47%**.
- **ROC-AUC Score**: **0.9485**.

---

## 🏗️ Repository Folder Architecture

```
sonar_vision/
├── app.py                      # Streamlit application main entry point
├── requirements.txt            # Python dependencies
├── README.md                   # System documentation & usage guide
├── config/
│   ├── __init__.py
│   └── settings.py             # Centralized hyperparameters & UI styling config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py           # Dataset loading, caching & schema validation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── pipeline.py         # Sklearn PCA+SVC Pipeline builder & fine-tuning
│   │   └── onnx_exporter.py    # ONNX conversion & ONNX Runtime inference engine
│   ├── utils/
│   │   ├── __init__.py
│   │   └── diagnostics.py      # Nearest neighbors & PCA variance diagnostics
│   └── ui/
│       ├── __init__.py
│       ├── components.py       # Custom CSS, badges, metric cards & UI widgets
│       ├── tab_playground.py   # Tab 1: Live Signal & Plotly Spectral Visualizer
│       ├── tab_researcher.py   # Tab 2: Researcher Diagnostics & Interpretability
│       ├── tab_finetune.py     # Tab 3: Incremental Fine-Tuning & Feedback Loop
│       └── tab_benchmarks.py   # Tab 4: System Benchmarks & ONNX Export
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py        # Pytest test suite for ML pipeline & guardrails
└── models/
    └── sonar_model.onnx        # Exported ONNX model binary
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
pytest tests/
```

### 3. Launch Streamlit Application
```bash
streamlit run app.py
```

---

## 🎯 Application Features & Workflow Tabs

1. **🎯 Live Signal & Visualizer (The Playground)**
   - Single-sample benchmark loader, random test sample generator, and batch/single CSV uploader.
   - Dual-engine switch: **Scikit-Learn Pipeline** vs. **ONNX Runtime Engine**.
   - 60-band Plotly acoustic energy curve plotted against Mine and Rock historical mean baselines.
   - Animated Mine/Rock prediction callouts, Mine confidence score, and 4-tier risk assessment flags.

2. **🔬 Researcher Diagnostics & Interpretability**
   - Interactive 43-component PCA variance breakdown highlighting the $99.10\%$ information threshold.
   - Decision boundary 2D PCA scatter plot highlighting active sample location and boundary overlap samples.
   - Top 3 acoustic nearest neighbors computed via Euclidean distance in 43-D PCA vector space.

3. **🔄 Unseen Data & Incremental Fine-Tuning**
   - Human-in-the-loop expert correction logging to an operational session memory buffer.
   - Batch CSV uploader for new field target samples.
   - Automated incremental retraining with strict **Mine Recall Guardrail Verification** ($\ge 90.0\%$).

4. **📊 System Performance & Deployment Export**
   - 10-Fold CV Confusion Matrix heatmap (TN=85, FP=12, FN=9, TP=102) and ROC Curve plot.
   - Multi-seed stability summary ($88.93\% \pm 1.35\%$) and overfitting diagnostic cards.
   - Direct download button for `sonar_model.onnx` compiled via `skl2onnx` (`FloatTensorType([None, 60])`).

---

## 📄 License
Distributed under the MIT License.

"""
Centralized Configuration Settings for Sonar Vision ML Engine.
"""
import os

# Project Information
APP_TITLE = "Sonar Vision | Sonar Signal Classifier"
APP_ICON = "⚓"
APP_VERSION = "v1.0-Baseline"

# Benchmark & Kaggle Dataset Handles
PRIMARY_KAGGLE_HANDLE = "mikhail1681/connectionist-bench-mines-and-rocks"
SUPPORTED_KAGGLE_HANDLES = [
    "mikhail1681/connectionist-bench-mines-and-rocks",
    "mattcarter865/mines-vs-rocks",
    "armanakbari/connectionist-bench-sonar-mines-vs-rocks",
    "mohamedkhaledsadik/connectionist-bench-sonar-mines-vs-rocks",
    "yogithaseelam/sonar-uci-dataset",
    "shirazumlintraminhaghjou/connectionist-bench-sonar-mines-vs-rocks-uci"
]

DATASET_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv"
NUM_FEATURES = 60
FEATURE_NAMES = [f"Freq_{i}" for i in range(1, NUM_FEATURES + 1)]
LABEL_MAP = {0: "Rock", 1: "Mine"}

# ML Pipeline Default Hyperparameters
PCA_COMPONENTS = 43
PCA_RANDOM_STATE = 42
SVM_C = 25.33
SVM_GAMMA = 0.0126
SVM_KERNEL = "rbf"
SVM_CLASS_WEIGHT = "balanced"
SVM_RANDOM_STATE = 42

# Guardrail & Metric Thresholds
MINE_RECALL_GUARDRAIL = 90.0  # Mine Recall sensitivity must stay >= 90%
EXPECTED_PCA_VARIANCE = 99.10  # 99.10% retained variance across 43 components

# File Paths
ONNX_MODEL_DIR = "models"
ONNX_MODEL_FILENAME = "sonar_model.onnx"
ONNX_MODEL_PATH = os.path.join(ONNX_MODEL_DIR, ONNX_MODEL_FILENAME)

# UI Theme Colors
COLOR_PRIMARY_DARK = "#0E1117"
COLOR_CARD_BG = "#1E222B"
COLOR_MINE_RED = "#FF1744"
COLOR_ROCK_GREEN = "#00E676"
COLOR_ACCENT_CYAN = "#00E5FF"
COLOR_ACCENT_AMBER = "#FFB300"

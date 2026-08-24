"""
Scikit-Learn Model Pipeline Manager for Sonar Vision.
Architecture: StandardScaler -> PCA -> RBF/Custom SVC
"""
import numpy as np
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from config.settings import (
    PCA_COMPONENTS, PCA_RANDOM_STATE,
    SVM_C, SVM_GAMMA, SVM_KERNEL, SVM_CLASS_WEIGHT, SVM_RANDOM_STATE,
    MINE_RECALL_GUARDRAIL
)


def create_sonar_pipeline(
    pca_components: int = PCA_COMPONENTS,
    c_val: float = SVM_C,
    gamma_val: float = SVM_GAMMA,
    kernel_str: str = SVM_KERNEL,
    class_weight_str: str | None = SVM_CLASS_WEIGHT
) -> Pipeline:
    """
    Constructs a PCA-regularized SVM pipeline with configurable hyperparameters.

    Args:
        pca_components (int): Number of PCA principal components (10 to 60)
        c_val (float): Regularization parameter C (0.1 to 100.0)
        gamma_val (float): Kernel coefficient gamma (0.0001 to 1.0)
        kernel_str (str): Kernel type ('rbf', 'linear', 'poly', 'sigmoid')
        class_weight_str (str | None): Class weighting ('balanced' or None)

    Returns:
        Pipeline: Unfitted Scikit-Learn pipeline.
    """
    cw = "balanced" if class_weight_str == "balanced" else None
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_components, random_state=PCA_RANDOM_STATE)),
        ("svm", SVC(
            C=c_val,
            gamma=gamma_val,
            kernel=kernel_str,
            class_weight=cw,
            probability=True,
            random_state=SVM_RANDOM_STATE
        ))
    ])


@st.cache_resource
def get_fitted_base_pipeline(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """
    Fits and caches the baseline Sonar Vision pipeline.

    Args:
        X (np.ndarray): Benchmark feature matrix (208, 60)
        y (np.ndarray): Benchmark binary labels (208,)

    Returns:
        Pipeline: Trained Scikit-Learn pipeline.
    """
    pipeline = create_sonar_pipeline()
    pipeline.fit(X, y)
    return pipeline


def retrain_and_verify_guardrail(
    X_combined: np.ndarray,
    y_combined: np.ndarray,
    pca_components: int = PCA_COMPONENTS,
    c_val: float = SVM_C,
    gamma_val: float = SVM_GAMMA,
    kernel_str: str = SVM_KERNEL,
    class_weight_str: str | None = SVM_CLASS_WEIGHT
) -> tuple[Pipeline | None, float, bool]:
    """
    Retrains a pipeline on combined data with specified hyperparameters and verifies Mine Recall guardrail.

    Returns:
        tuple: (new_pipeline_or_None, mine_recall_pct, is_passed)
    """
    new_pipeline = create_sonar_pipeline(
        pca_components=pca_components,
        c_val=c_val,
        gamma_val=gamma_val,
        kernel_str=kernel_str,
        class_weight_str=class_weight_str
    )
    new_pipeline.fit(X_combined, y_combined)

    y_pred = new_pipeline.predict(X_combined)
    mine_mask = (y_combined == 1)

    if np.sum(mine_mask) == 0:
        return None, 0.0, False

    mine_recall_pct = float(np.mean(y_pred[mine_mask] == 1) * 100.0)
    is_passed = mine_recall_pct >= MINE_RECALL_GUARDRAIL

    if is_passed:
        return new_pipeline, mine_recall_pct, True
    else:
        return None, mine_recall_pct, False

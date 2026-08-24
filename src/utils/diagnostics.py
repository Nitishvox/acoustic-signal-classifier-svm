"""
Diagnostic & Interpretability Helper Utilities for Sonar Vision.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def get_pca_variance_info(pipeline: Pipeline) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts individual and cumulative explained variance ratios from PCA step.

    Args:
        pipeline (Pipeline): Trained Scikit-Learn pipeline containing a 'pca' step.

    Returns:
        tuple: (ind_variance_pct, cum_variance_pct)
    """
    pca_step = pipeline.named_steps["pca"]
    ind_variance_pct = pca_step.explained_variance_ratio_ * 100.0
    cum_variance_pct = np.cumsum(pca_step.explained_variance_ratio_) * 100.0
    return ind_variance_pct, cum_variance_pct


def find_top_k_nearest_neighbors(
    pipeline: Pipeline,
    target_sample: np.ndarray,
    X_baseline: np.ndarray,
    y_baseline: np.ndarray,
    target_idx: int | None = None,
    k: int = 3
) -> list[dict]:
    """
    Finds top k acoustically most similar historical samples in 43-D PCA vector space.

    Args:
        pipeline (Pipeline): Trained pipeline containing 'scaler' and 'pca' steps.
        target_sample (np.ndarray): Target sample of shape (1, 60)
        X_baseline (np.ndarray): Baseline dataset feature matrix (N, 60)
        y_baseline (np.ndarray): Baseline dataset labels (N,)
        target_idx (int | None): Selected benchmark index (to skip self lookup)
        k (int): Number of nearest neighbors to retrieve

    Returns:
        list[dict]: List of neighbor info dicts with keys: ['id', 'class', 'distance', 'features']
    """
    scaler_step = pipeline.named_steps["scaler"]
    pca_step = pipeline.named_steps["pca"]

    target_scaled = scaler_step.transform(target_sample)
    target_pca = pca_step.transform(target_scaled)

    all_scaled = scaler_step.transform(X_baseline)
    all_pca = pca_step.transform(all_scaled)

    distances = np.linalg.norm(all_pca - target_pca, axis=1)
    sorted_indices = np.argsort(distances)

    if target_idx is not None:
        sorted_indices = [i for i in sorted_indices if i != target_idx][:k]
    else:
        sorted_indices = sorted_indices[:k]

    neighbors = []
    for idx in sorted_indices:
        neighbors.append({
            "id": int(idx),
            "class": "Mine" if y_baseline[idx] == 1 else "Rock",
            "distance": float(distances[idx]),
            "features": X_baseline[idx]
        })

    return neighbors

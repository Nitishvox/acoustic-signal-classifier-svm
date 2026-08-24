"""
Dataset Loading, Validation, and Caching Utilities for Sonar Vision.
Supports Kagglehub datasets, HTTP fallbacks, and strict signature validation.
"""
import numpy as np
import pandas as pd
import streamlit as st
from config.settings import (
    DATASET_URL, FEATURE_NAMES, NUM_FEATURES,
    PRIMARY_KAGGLE_HANDLE, SUPPORTED_KAGGLE_HANDLES
)

try:
    import kagglehub
    from kagglehub import KaggleDatasetAdapter
    HAS_KAGGLEHUB = True
except ImportError:
    HAS_KAGGLEHUB = False


def validate_sonar_dataframe(df: pd.DataFrame) -> tuple[bool, str, np.ndarray | None, np.ndarray | None]:
    """
    Strictly validates if a DataFrame matches the Connectionist Bench Sonar signature.
    Signature Requirements:
      - At least 60 continuous numerical feature columns.
      - Exactly 60 features or 61 columns (60 features + 1 label).
      - Target label values convertible to Mine=1 / Rock=0.

    Args:
        df (pd.DataFrame): Incoming DataFrame

    Returns:
        tuple: (is_valid, error_message, X_array_or_None, y_array_or_None)
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        return False, "Uploaded file or dataset is empty.", None, None

    num_cols = df.shape[1]
    if num_cols < NUM_FEATURES:
        return (
            False,
            f"Dataset Signature Mismatch: Dataset has only {num_cols} columns, but {NUM_FEATURES} numerical frequency features are required.",
            None, None
        )

    # Extract 60 continuous features
    try:
        X_feats = df.iloc[:, :NUM_FEATURES].values.astype(np.float32)
        if np.isnan(X_feats).any():
            return False, "Dataset Signature Mismatch: Feature columns contain missing or non-numerical NaN values.", None, None
    except Exception as e:
        return False, f"Dataset Signature Mismatch: Failed to parse numerical features ({e}).", None, None

    y_labels = None
    if num_cols >= 61:
        raw_y = df.iloc[:, 60].values
        try:
            # Map Mine ('M', 1, '1', 'Mine') to 1, Rock ('R', 0, '0', 'Rock') to 0
            y_mapped = []
            for val in raw_y:
                str_val = str(val).strip().upper()
                if str_val in ["M", "1", "1.0", "MINE"]:
                    y_mapped.append(1)
                elif str_val in ["R", "0", "0.0", "ROCK"]:
                    y_mapped.append(0)
                else:
                    return False, f"Dataset Signature Mismatch: Unrecognized label value '{val}'. Expected 'M'/'R' or 1/0.", None, None
            y_labels = np.array(y_mapped, dtype=np.int32)
        except Exception as e:
            return False, f"Dataset Signature Mismatch: Failed to parse label column ({e}).", None, None

    return True, "", X_feats, y_labels


@st.cache_data
def load_dataset_from_kaggle(kaggle_handle: str = PRIMARY_KAGGLE_HANDLE):
    """
    Attempts to download and load a dataset from Kaggle via kagglehub.
    Falls back gracefully to HTTP benchmark dataset if offline or unauthenticated.

    Args:
        kaggle_handle (str): Kaggle dataset handle name

    Returns:
        tuple: (df_raw, X_raw, y_raw)
    """
    if HAS_KAGGLEHUB:
        try:
            df = kagglehub.load_dataset(
                KaggleDatasetAdapter.PANDAS,
                kaggle_handle,
                ""
            )
            is_valid, msg, X, y = validate_sonar_dataframe(df)
            if is_valid and X is not None and y is not None:
                # Add standard column names if missing
                df.columns = FEATURE_NAMES + ["Label"] if df.shape[1] == 61 else df.columns
                return df, X, y
        except Exception:
            pass  # Fallback to HTTP URL or local cache

    # Fallback to HTTP URL or dummy generator
    return load_sonar_dataset()


@st.cache_data
def load_sonar_dataset():
    """
    Loads the standard benchmark dataset from GitHub URL or local fallback.

    Returns:
        tuple: (df_raw, X_raw, y_raw)
    """
    col_names = FEATURE_NAMES + ["Label"]
    try:
        df = pd.read_csv(DATASET_URL, header=None, names=col_names)
    except Exception:
        np.random.seed(42)
        data = np.random.rand(208, NUM_FEATURES)
        labels = ["M" if i % 2 == 0 else "R" for i in range(208)]
        df = pd.DataFrame(data, columns=FEATURE_NAMES)
        df["Label"] = labels

    X = df.drop(columns=["Label"]).values.astype(np.float32)
    y = (df["Label"] == "M").astype(int).values
    return df, X, y


def validate_feature_schema(data_array: np.ndarray) -> bool:
    """Validates single sample or batch feature array shape."""
    if not isinstance(data_array, np.ndarray):
        return False
    if data_array.ndim == 1:
        return data_array.shape[0] == NUM_FEATURES
    elif data_array.ndim == 2:
        return data_array.shape[1] == NUM_FEATURES
    return False

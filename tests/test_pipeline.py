"""
Pytest Test Suite for Sonar Vision Data & Model Pipeline, Kaggle Loader & Signature Validation.
"""
import numpy as np
import pandas as pd
import pytest
from src.data.loader import load_sonar_dataset, validate_sonar_dataframe, validate_feature_schema
from src.models.pipeline import create_sonar_pipeline, retrain_and_verify_guardrail
from src.models.onnx_exporter import export_pipeline_to_onnx, ONNXInferenceEngine
from src.utils.diagnostics import get_pca_variance_info, find_top_k_nearest_neighbors


def test_data_loader_and_schema():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    assert len(df_raw) == 208
    assert X_raw.shape == (208, 60)
    assert len(y_raw) == 208
    assert validate_feature_schema(X_raw) is True
    assert validate_feature_schema(X_raw[0]) is True


def test_signature_validation_pass_and_fail():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    # Test valid dataframe
    is_valid, msg, X, y = validate_sonar_dataframe(df_raw)
    assert is_valid is True
    assert msg == ""
    assert X is not None and y is not None
    assert X.shape[1] == 60

    # Test invalid dataframe (wrong column count)
    invalid_df = pd.DataFrame(np.random.rand(10, 5))
    is_valid_inv, msg_inv, X_inv, y_inv = validate_sonar_dataframe(invalid_df)
    assert is_valid_inv is False
    assert "Dataset Signature Mismatch" in msg_inv

    # Test invalid dataframe (non-numerical NaN values)
    nan_df = pd.DataFrame(np.random.rand(10, 61))
    nan_df.iloc[0, 0] = "invalid_string_val"
    is_valid_nan, msg_nan, _, _ = validate_sonar_dataframe(nan_df)
    assert is_valid_nan is False


def test_pipeline_creation_and_fitting():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    pipeline = create_sonar_pipeline()
    pipeline.fit(X_raw, y_raw)

    preds = pipeline.predict(X_raw)
    probs = pipeline.predict_proba(X_raw)

    assert len(preds) == 208
    assert probs.shape == (208, 2)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_custom_hyperparameter_pipeline():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    exp_pipeline = create_sonar_pipeline(
        pca_components=30,
        c_val=10.0,
        gamma_val=0.05,
        kernel_str="rbf",
        class_weight_str="balanced"
    )
    exp_pipeline.fit(X_raw, y_raw)
    preds = exp_pipeline.predict(X_raw)
    assert len(preds) == 208


def test_pca_variance_diagnostics():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    pipeline = create_sonar_pipeline()
    pipeline.fit(X_raw, y_raw)

    ind_var, cum_var = get_pca_variance_info(pipeline)
    assert len(ind_var) == 43
    assert len(cum_var) == 43
    assert cum_var[-1] >= 99.0


def test_nearest_neighbors():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    pipeline = create_sonar_pipeline()
    pipeline.fit(X_raw, y_raw)

    neighbors = find_top_k_nearest_neighbors(pipeline, X_raw[[0]], X_raw, y_raw, target_idx=0, k=3)
    assert len(neighbors) == 3
    assert neighbors[0]["distance"] >= 0.0


def test_onnx_exporter_and_engine():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    pipeline = create_sonar_pipeline()
    pipeline.fit(X_raw, y_raw)

    onnx_bytes = export_pipeline_to_onnx(pipeline)
    assert len(onnx_bytes) > 0

    engine = ONNXInferenceEngine(onnx_bytes)
    if engine.is_available():
        pred_class, mine_prob = engine.predict(X_raw[[0]])
        assert pred_class in [0, 1]
        assert 0.0 <= mine_prob <= 1.0


def test_retraining_guardrail():
    df_raw, X_raw, y_raw = load_sonar_dataset()
    new_pipe, recall, is_passed = retrain_and_verify_guardrail(X_raw, y_raw)
    assert is_passed is True
    assert recall >= 90.0

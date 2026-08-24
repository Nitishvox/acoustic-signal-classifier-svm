"""
ONNX Model Export and ONNX Runtime Inference Engine Handler.
"""
import os
import numpy as np
from sklearn.pipeline import Pipeline
from config.settings import ONNX_MODEL_DIR, ONNX_MODEL_FILENAME, ONNX_MODEL_PATH, NUM_FEATURES

try:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    HAS_SKL2ONNX = True
except ImportError:
    HAS_SKL2ONNX = False

try:
    import onnxruntime as rt
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False


def export_pipeline_to_onnx(pipeline: Pipeline) -> bytes:
    """
    Exports a trained Scikit-Learn pipeline to ONNX bytes format and saves to disk.

    Args:
        pipeline (Pipeline): Trained Scikit-Learn pipeline.

    Returns:
        bytes: Serialized ONNX binary data.
    """
    # 1. Check if model file already exists on disk
    if os.path.exists(ONNX_MODEL_PATH):
        with open(ONNX_MODEL_PATH, "rb") as f:
            return f.read()
    elif os.path.exists(ONNX_MODEL_FILENAME):
        with open(ONNX_MODEL_FILENAME, "rb") as f:
            return f.read()

    # 2. Convert using skl2onnx if available
    if HAS_SKL2ONNX:
        try:
            initial_type = [('float_input', FloatTensorType([None, NUM_FEATURES]))]
            onnx_model = convert_sklearn(pipeline, initial_types=initial_type)
            onnx_bytes = onnx_model.SerializeToString()
            
            # Save to disk
            os.makedirs(ONNX_MODEL_DIR, exist_ok=True)
            with open(ONNX_MODEL_PATH, "wb") as f:
                f.write(onnx_bytes)
            with open(ONNX_MODEL_FILENAME, "wb") as f:
                f.write(onnx_bytes)
                
            return onnx_bytes
        except Exception:
            return b""
            
    return b""


class ONNXInferenceEngine:
    """
    ONNX Runtime Inference Engine Wrapper.
    """
    def __init__(self, onnx_bytes: bytes):
        self.onnx_bytes = onnx_bytes
        self.session = None
        if HAS_ONNXRUNTIME and len(onnx_bytes) > 0:
            try:
                self.session = rt.InferenceSession(onnx_bytes, providers=['CPUExecutionProvider'])
            except Exception:
                self.session = None

    def is_available(self) -> bool:
        return self.session is not None

    def predict(self, sample_array: np.ndarray) -> tuple[int, float]:
        """
        Executes ONNX Runtime inference on an input array.

        Args:
            sample_array (np.ndarray): Input feature matrix of shape (1, 60)

        Returns:
            tuple: (predicted_class, mine_probability)
        """
        if not self.is_available():
            raise RuntimeError("ONNX Runtime session is not initialized.")
            
        input_name = self.session.get_inputs()[0].name
        pred_onx = self.session.run(None, {input_name: sample_array.astype(np.float32)})
        
        pred_class = int(pred_onx[0][0])
        mine_prob = 0.5
        
        if len(pred_onx) > 1 and isinstance(pred_onx[1], list):
            prob_dict = pred_onx[1][0]
            mine_prob = float(prob_dict.get(1, 0.5))
            
        return pred_class, mine_prob

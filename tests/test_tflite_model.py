"""Tests for the LiteRT model wrapper."""

import time

import numpy as np
import pytest

from src.inference.vital_buffer import FEATURE_NAMES
from src.inference.tflite_model import TFLiteModel

MODEL_PATH = "models/sepsis_model.tflite"


class TestTFLiteModel:
    def test_load_model_success(self):
        model = TFLiteModel(MODEL_PATH)
        result = model.load()
        assert result is True
        assert model.is_loaded() is True

    def test_load_model_missing(self):
        model = TFLiteModel("/nonexistent/path/model.tflite")
        result = model.load()
        assert result is False
        assert model.is_loaded() is False

    def test_inference_valid_input(self):
        model = TFLiteModel(MODEL_PATH)
        model.load()
        features = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
        result = model.infer(features)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0

    def test_inference_invalid_shape(self):
        model = TFLiteModel(MODEL_PATH)
        model.load()
        bad_input = np.zeros((1, 10), dtype=np.float32)
        with pytest.raises(ValueError, match="shape mismatch"):
            model.infer(bad_input)

    @pytest.mark.slow
    def test_latency(self):
        model = TFLiteModel(MODEL_PATH)
        model.load()
        features = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
        # Warm-up call to avoid cold-start overhead
        model.infer(features)
        start = time.time()
        model.infer(features)
        elapsed_ms = (time.time() - start) * 1000
        assert elapsed_ms < 100.0, (
            f"Inference took {elapsed_ms:.1f}ms (spec requirement: <100ms). "
            "This may indicate a slow CI environment or a regression."
        )

    def test_input_output_shapes(self):
        model = TFLiteModel(MODEL_PATH)
        model.load()
        assert model.get_input_shape() == (1, len(FEATURE_NAMES))
        assert model.get_output_shape() == (1, 1)

    def test_inference_without_loading(self):
        model = TFLiteModel(MODEL_PATH)
        # Do not call load()
        features = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
        result = model.infer(features)
        assert result == 0.5


class TestRuntimeSelection:
    def test_uses_builtin_kernels_without_default_delegates(self, monkeypatch):
        """Hosts must score like the device, whose LiteRT build has no XNNPACK."""
        import ai_edge_litert.interpreter as litert

        from src.inference import tflite_model

        captured = {}

        class FakeInterpreter:
            def __init__(self, model_path, experimental_op_resolver_type):
                captured["path"] = model_path
                captured["resolver"] = experimental_op_resolver_type

        monkeypatch.setattr(litert, "Interpreter", FakeInterpreter)
        tflite_model.create_interpreter("m.tflite")
        assert captured == {
            "path": "m.tflite",
            "resolver": litert.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        }

    def test_int8_quantize_roundtrip(self):
        from src.inference.tflite_model import _dequantize, _quantize

        detail = {"dtype": np.int8, "quantization": (0.5, -10)}
        q = _quantize(np.array([[1.0, 1000.0, -1000.0]], dtype=np.float32), detail)
        assert q.dtype == np.int8
        assert q.tolist() == [[-8, 127, -128]]
        assert _dequantize(np.array([[-8]], dtype=np.int8), detail).tolist() == [[1.0]]

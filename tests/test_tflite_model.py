"""Tests for TFLite model wrapper."""

import time

import numpy as np
import pytest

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
        features = np.zeros((1, 11), dtype=np.float32)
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
        features = np.zeros((1, 11), dtype=np.float32)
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
        assert model.get_input_shape() == (1, 11)
        assert model.get_output_shape() == (1, 1)

    def test_inference_without_loading(self):
        model = TFLiteModel(MODEL_PATH)
        # Do not call load()
        features = np.zeros((1, 20), dtype=np.float32)
        result = model.infer(features)
        assert result == 0.5


class TestRuntimeSelection:
    def test_prefers_tflite_runtime(self, monkeypatch):
        import sys
        import types

        from src.inference import tflite_model

        sentinel = object()
        fake_interp = types.ModuleType("tflite_runtime.interpreter")
        fake_interp.Interpreter = sentinel  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "tflite_runtime", types.ModuleType("tflite_runtime"))
        monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", fake_interp)
        assert tflite_model._interpreter_class() is sentinel

    def test_int8_quantize_roundtrip(self):
        from src.inference.tflite_model import _dequantize, _quantize

        detail = {"dtype": np.int8, "quantization": (0.5, -10)}
        q = _quantize(np.array([[1.0, 1000.0, -1000.0]], dtype=np.float32), detail)
        assert q.dtype == np.int8
        assert q.tolist() == [[-8, 127, -128]]
        assert _dequantize(np.array([[-8]], dtype=np.int8), detail).tolist() == [[1.0]]

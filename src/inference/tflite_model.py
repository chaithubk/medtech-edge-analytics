"""LiteRT inference wrapper for the sepsis ``.tflite`` model."""

import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.inference.vital_buffer import FEATURE_NAMES
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_interpreter(model_path: str) -> Any:
    """Return a LiteRT interpreter for ``model_path`` using the builtin kernels only.

    ``ai_edge_litert`` is the runtime on every target: the PyPI wheel on dev, CI and
    container hosts, and the ``python3-ai-edge-litert`` package on the device image
    (device-os ADR-007). The wheel applies the XNNPACK delegate by default; the device
    build has no XNNPACK, so ``BUILTIN_WITHOUT_DEFAULT_DELEGATES`` makes hosts score
    exactly as the device does.
    """
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    return Interpreter(
        model_path=model_path,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )


def _quantize(features: np.ndarray, detail: Dict[str, Any]) -> np.ndarray:
    """Convert float features to the interpreter's input dtype (int8 models use scale/zero-point)."""
    dtype = detail["dtype"]
    if dtype == np.float32:
        return features.astype(np.float32)
    scale, zero_point = detail["quantization"]
    info = np.iinfo(dtype)
    quantized = np.round(features / scale + zero_point)
    result: np.ndarray = np.clip(quantized, info.min, info.max).astype(dtype)
    return result


def _dequantize(output: np.ndarray, detail: Dict[str, Any]) -> np.ndarray:
    """Convert interpreter output back to float."""
    if detail["dtype"] == np.float32:
        return output.astype(np.float32)
    scale, zero_point = detail["quantization"]
    result: np.ndarray = (output.astype(np.float32) - zero_point) * scale
    return result


class TFLiteModel:
    """LiteRT inference wrapper for a ``.tflite`` model file."""

    from typing import Any, Dict, List

    def __init__(self, model_path: str) -> None:
        """Initialize with path to .tflite model file.

        Args:
            model_path: File path to the .tflite model.
        """
        self._model_path = model_path
        self._interpreter: Optional[Any] = None
        self._input_details: Optional[List[Dict[str, Any]]] = None
        self._output_details: Optional[List[Dict[str, Any]]] = None

    def load(self) -> bool:
        """Load the model with LiteRT and allocate tensors.

        Returns:
            True if model loaded successfully, False otherwise.
        """
        try:
            self._interpreter = create_interpreter(self._model_path)
            self._interpreter.allocate_tensors()
            self._input_details = self._interpreter.get_input_details()
            self._output_details = self._interpreter.get_output_details()
            logger.info("LiteRT model loaded from %s", self._model_path)
            return True
        except FileNotFoundError:
            logger.error("Model file not found: %s", self._model_path)
            return False
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            return False

    def is_loaded(self) -> bool:
        """Return True if model is loaded and ready for inference."""
        return self._interpreter is not None

    def infer(self, features: np.ndarray) -> float:
        """Run inference on feature vector.

        Args:
            features: np.ndarray of shape (1, n) float32, n being the model's input count.

        Returns:
            Sepsis probability in range [0.0, 1.0].

        Raises:
            ValueError: If the shape is not the model's input shape.
        """
        if not self.is_loaded():
            logger.error("Model not loaded, returning neutral prediction")
            return 0.5

        # Type-safe asserts for mypy
        assert self._interpreter is not None, "Interpreter is not loaded"
        assert self._input_details is not None, "Input details not loaded"
        assert self._output_details is not None, "Output details not loaded"

        expected_shape = tuple(self._input_details[0]["shape"])
        if features.shape != expected_shape:
            raise ValueError(
                f"Input shape mismatch: expected {expected_shape}, got {features.shape}"
            )

        try:
            start = time.time()
            self._interpreter.set_tensor(
                self._input_details[0]["index"],
                _quantize(features, self._input_details[0]),
            )
            self._interpreter.invoke()
            output = _dequantize(
                self._interpreter.get_tensor(self._output_details[0]["index"]),
                self._output_details[0],
            )
            latency_ms = (time.time() - start) * 1000
            logger.debug("Inference latency: %.1f ms", latency_ms)
            return float(output.flatten()[0])
        except Exception as exc:
            raise RuntimeError(f"Inference failed: {exc}") from exc

    def get_input_shape(self) -> tuple:
        """Return expected input shape."""
        if self._input_details:
            return tuple(self._input_details[0]["shape"])
        return (1, len(FEATURE_NAMES))

    def get_output_shape(self) -> tuple:
        """Return expected output shape."""
        if self._output_details:
            return tuple(self._output_details[0]["shape"])
        return (1, 1)

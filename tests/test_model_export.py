"""LiteRT export golden tests: run in the Training Export CI job (requirements-train.txt)."""

from pathlib import Path

import numpy as np
import pytest

keras = pytest.importorskip("keras")
pytest.importorskip("litert_quantizer")
from ai_edge_litert.interpreter import Interpreter  # noqa: E402

from src.inference import tflite_model as runtime  # noqa: E402
from src.train_and_convert import (  # noqa: E402
    REPRESENTATIVE_DATASET_SIZE,
    RUNTIME_FEATURE_COUNT,
    build_model,
    export_litert_int8,
    validate_exported_model,
)

EVAL_SAMPLES = 500


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Small model trained on seeded synthetic data, exported once per module."""
    keras.utils.set_random_seed(42)
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (2000, RUNTIME_FEATURE_COUNT)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 3] > 0.3).astype(np.int32)
    model = build_model(RUNTIME_FEATURE_COUNT)
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)
    X_rep = X[:REPRESENTATIVE_DATASET_SIZE]
    path = tmp_path_factory.mktemp("export") / "model.tflite"
    export_litert_int8(model, X_rep, path)
    return model, X, X_rep, path


def _infer(path: Path, X: np.ndarray) -> np.ndarray:
    """Score rows through the runtime's own quantize/dequantize path."""
    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    scores = []
    for row in X:
        it.set_tensor(inp["index"], runtime._quantize(row[None, :], inp))
        it.invoke()
        scores.append(float(runtime._dequantize(it.get_tensor(out["index"]), out).ravel()[0]))
    return np.array(scores)


def test_exported_model_is_int8_with_runtime_shape(trained):
    _, _, _, path = trained
    details = validate_exported_model(path)
    assert tuple(details["input"]["shape"]) == (1, RUNTIME_FEATURE_COUNT)
    assert details["input"]["dtype"] == np.int8
    assert details["output"]["dtype"] == np.int8


def test_only_npu_delegable_ops(trained):
    _, _, _, path = trained
    ops = {op["op_name"] for op in Interpreter(model_path=str(path))._get_ops_details()}
    assert ops <= {"FULLY_CONNECTED", "LOGISTIC"}


def test_input_range_covers_calibration_set(trained):
    """Guards the one-batch calibration: per-row calibration clips the input range."""
    _, _, X_rep, path = trained
    scale, zero_point = validate_exported_model(path)["input"]["quantization"]
    lo, hi = (-128 - zero_point) * scale, (127 - zero_point) * scale
    assert lo <= X_rep.min() + scale and hi >= X_rep.max() - scale


def test_quantized_scores_track_float_model(trained):
    model, X, _, path = trained
    X_eval = X[:EVAL_SAMPLES]
    float_scores = model.predict(X_eval, verbose=0).ravel()
    int8_scores = _infer(path, X_eval)
    assert np.abs(int8_scores - float_scores).max() < 0.05
    assert np.mean((int8_scores > 0.5) == (float_scores > 0.5)) >= 0.99


def test_matches_legacy_tf_lite_converter(trained, tmp_path):
    """Golden parity with the converter that produced the committed model.

    Skips once TensorFlow no longer ships tf.lite.
    """
    tf = pytest.importorskip("tensorflow")
    if not hasattr(getattr(tf, "lite", None), "TFLiteConverter"):
        pytest.skip("tf.lite removed from this TensorFlow release")
    model, X, X_rep, path = trained

    def representative():
        for i in range(0, len(X_rep), 32):
            yield [X_rep[i : i + 32]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    legacy = tmp_path / "legacy.tflite"
    legacy.write_bytes(converter.convert())

    new_detail = validate_exported_model(path)
    legacy_detail = validate_exported_model(legacy)
    for key in ("input", "output"):
        np.testing.assert_allclose(
            new_detail[key]["quantization"], legacy_detail[key]["quantization"], rtol=1e-6
        )
    X_eval = X[:EVAL_SAMPLES]
    np.testing.assert_array_equal(_infer(path, X_eval), _infer(legacy, X_eval))

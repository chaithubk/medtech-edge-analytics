#!/usr/bin/env python3
"""
Hardware-optimized ML engine for i.MX 8 edge deployment.

Trains a compact Keras model on generated patients and exports it as a
fully integer-quantized LiteRT (.tflite) model for i.MX 8 NPU delegation.

Export uses LiteRT tooling, not the deprecated ``tf.lite`` module:
Keras ``Model.export(format="litert")`` writes the float model, the LiteRT
Quantizer (``litert_quantizer``) applies int8 static quantization, and the
``ai_edge_litert`` interpreter validates the result.

TensorFlow, Keras and the quantizer are training-only dependencies
(requirements-train.txt). They are imported lazily so this module can be
imported with the runtime requirements alone.
"""

import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np

if TYPE_CHECKING:
    import keras

# Run as `python src/train_and_convert.py`: make the repo root importable so the
# trainer shares the runtime's normalization instead of duplicating constants.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.generated_patients import training_set  # noqa: E402
from src.inference.sepsis_scorer import SepsisScorer  # noqa: E402

MODEL_DIR = Path("models")
TFLITE_OUTPUT_PATH = MODEL_DIR / "imx8-compatible-sepsis.tflite"
# Paths consumers load today: docker-compose and the device-os recipe
# (sepsis_model.tflite) and the device-os QEMU env (sepsis_model_qemu.tflite).
TFLITE_ALIAS_PATHS = (MODEL_DIR / "sepsis_model.tflite", MODEL_DIR / "sepsis_model_qemu.tflite")
RUNTIME_FEATURE_COUNT = 20

REPRESENTATIVE_DATASET_SIZE = 2000
# Signature the Keras LiteRT export writes; calibration data is keyed by it.
EXPORT_SIGNATURE = "serving_default"
TRAINING_PATIENTS = 20000
BATCH_SIZE = 256
EPOCHS = 60  # upper limit; training stops once the validation loss stalls
WEIGHT_PENALTY = 1e-3  # keeps the network from learning the noise of the generator
RANDOM_SEED = 42


def build_model(input_shape: int) -> "keras.Model":
    """
    Build compact Sequential model optimized for edge deployment.

    Constraints:
    - Uses only LiteRT builtin, NPU-delegable operations (relu, logistic)
    - Minimal parameters for efficient i.MX 8 execution
    - No batch normalization or custom activations

    Args:
        input_shape: Number of input features

    Returns:
        Compiled Keras Sequential model
    """
    import keras

    l2 = keras.regularizers.L2(WEIGHT_PENALTY)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_shape,), dtype="float32"),
            keras.layers.Dense(32, activation="relu", kernel_regularizer=l2, name="dense_1"),
            keras.layers.Dense(16, activation="relu", kernel_regularizer=l2, name="dense_2"),
            keras.layers.Dense(8, activation="relu", kernel_regularizer=l2, name="dense_3"),
            keras.layers.Dense(1, activation="sigmoid", name="output"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(),
            keras.metrics.AUC(),
            keras.metrics.Precision(),
            keras.metrics.Recall(),
        ],
    )

    return model


def calibration_data(
    X_representative: np.ndarray, input_name: str
) -> Dict[str, List[Dict[str, np.ndarray]]]:
    """
    Build LiteRT Quantizer calibration data for the exported signature.

    The quantizer folds each sample's min/max into an exponential moving
    average (``qsv_utils.moving_average_update``, smoothing 0.95). Feeding the
    representative set one row at a time would shrink activation ranges toward
    the typical sample and clip outliers, e.g. the int8 input range. One batch
    holding every representative row yields the true min/max of the calibration
    set.

    Args:
        X_representative: Representative samples, already normalized.
        input_name: Input tensor name of the exported signature.

    Returns:
        ``{signature: [{input_name: float32 batch}]}``
    """
    batch = np.ascontiguousarray(X_representative, dtype=np.float32)
    return {EXPORT_SIGNATURE: [{input_name: batch}]}


def train_model(model: "keras.Model", X_train: np.ndarray, y_train: np.ndarray) -> None:
    """Train until the loss on the last fifth of the patients stops improving."""
    import keras

    model.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.2,
        callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)],
        verbose=2,
    )


def export_litert_int8(
    model: "keras.Model",
    X_representative: np.ndarray,
    output_path: Path,
) -> bytes:
    """
    Export a fully integer-quantized LiteRT model for i.MX 8.

    1. ``model.export(format="litert")`` writes the float32 model.
    2. LiteRT Quantizer recipe ``static_wi8_ai8`` quantizes weights and
       activations to int8 and makes the model input and output int8, which
       integer-only NPUs require.
    3. Calibration uses the representative set as one batch (see
       ``calibration_data``).

    Args:
        model: Trained Keras model
        X_representative: Normalized data for quantization calibration
        output_path: Path to save the .tflite file

    Returns:
        The quantized model flatbuffer.
    """
    from ai_edge_litert.interpreter import Interpreter
    from litert_quantizer import quantizer, recipe

    with tempfile.TemporaryDirectory() as tmp:
        float_path = Path(tmp) / "float.tflite"
        model.export(str(float_path), format="litert", verbose=False)

        signature = Interpreter(model_path=str(float_path)).get_signature_list()
        input_name = signature[EXPORT_SIGNATURE]["inputs"][0]

        qt = quantizer.Quantizer(str(float_path), recipe.static_wi8_ai8())
        qsvs = qt.calibrate(calibration_data(X_representative, input_name))
        quantized: bytes = bytes(qt.quantize(qsvs, enable_progress_report=False).quantized_model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(quantized)

    print(f"Exported fully integer-quantized model to {output_path}")
    print(f"Model size: {len(quantized) / 1024:.2f} KB")
    return quantized


def validate_exported_model(path: Path) -> Dict[str, Any]:
    """
    Load the exported model with the LiteRT interpreter and check its I/O.

    Raises:
        ValueError: If the input shape differs from the runtime feature vector
            or the model is not int8 in and out.

    Returns:
        The interpreter's input and output details.
    """
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    if tuple(input_detail["shape"]) != (1, RUNTIME_FEATURE_COUNT):
        raise ValueError(f"FATAL: exported model input shape {input_detail['shape']}")
    if input_detail["dtype"] != np.int8 or output_detail["dtype"] != np.int8:
        raise ValueError(
            f"FATAL: exported model I/O must be int8, got "
            f"{input_detail['dtype'].__name__}/{output_detail['dtype'].__name__}"
        )
    return {"input": input_detail, "output": output_detail}


def main():
    """Main training and export pipeline."""
    import keras

    keras.utils.set_random_seed(RANDOM_SEED)

    print(f"Generating {TRAINING_PATIENTS} patients...")
    features, labels = training_set(TRAINING_PATIENTS, RANDOM_SEED)
    # Train and calibrate on exactly what the runtime feeds the interpreter.
    X = SepsisScorer._normalize(features).astype(np.float32)

    model = build_model(input_shape=RUNTIME_FEATURE_COUNT)
    train_model(model, X, labels)
    X_representative = X[:REPRESENTATIVE_DATASET_SIZE]

    print("\nExporting fully integer-quantized LiteRT model for i.MX 8...")
    export_litert_int8(model, X_representative, TFLITE_OUTPUT_PATH)

    print("\nValidating with the LiteRT interpreter...")
    details = validate_exported_model(TFLITE_OUTPUT_PATH)
    print(f"  Input dtype: {details['input']['dtype'].__name__}")
    print(f"  Output dtype: {details['output']['dtype'].__name__}")
    print(f"  Input quantization: {details['input']['quantization']}")
    print(f"  Output quantization: {details['output']['quantization']}")

    for alias in TFLITE_ALIAS_PATHS:
        shutil.copyfile(TFLITE_OUTPUT_PATH, alias)
        print(f"  Copied to {alias}")

    print("\nPipeline complete!")


if __name__ == "__main__":
    main()

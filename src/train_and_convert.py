#!/usr/bin/env python3
"""
Train the sepsis model on public, de-identified patients and export it for the device.

Trains small Keras networks on the training set of the PhysioNet sepsis data, merges
them into one network and exports that as a fully integer-quantized LiteRT
(.tflite) model. The records are read from ``--data-dir`` and never copied; see
docs/real-patient-evaluation.md for the data terms.

Export uses LiteRT tooling, not the deprecated ``tf.lite`` module:
Keras ``Model.export(format="litert")`` writes the float model, the LiteRT
Quantizer (``litert_quantizer``) applies int8 static quantization, and the
``ai_edge_litert`` interpreter validates the result.

TensorFlow, Keras and the quantizer are training-only dependencies
(requirements-train.txt). They are imported lazily so this module can be
imported with the runtime requirements alone.
"""

import argparse
import logging
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    import keras

# Run as `python src/train_and_convert.py`: make the repo root importable so the
# trainer shares the runtime's features and normalization.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluate_model import COLUMNS, load_patient, patient_buffers  # noqa: E402
from src.inference.sepsis_scorer import SepsisScorer  # noqa: E402
from src.inference.vital_buffer import FEATURE_NAMES  # noqa: E402

TFLITE_OUTPUT_PATH = Path("models") / "sepsis_model.tflite"
TRAINING_SITE = "training_setA"  # training_setB is kept for one final score per version
RUNTIME_FEATURE_COUNT = len(FEATURE_NAMES)
MEASURED_FIELDS = [field for field, _ in COLUMNS.values()]

REPRESENTATIVE_DATASET_SIZE = 2000
# Signature the Keras LiteRT export writes; calibration data is keyed by it.
EXPORT_SIGNATURE = "serving_default"
NETWORKS = 5  # each one skips a different fifth of the patients; their average is steadier
LAYERS = (32, 16)
DROPOUT = 0.3
WEIGHT_PENALTY = 3e-3
BATCH_SIZE = 2048
EPOCHS = 25  # upper limit; training stops once the loss on the skipped patients stalls
RANDOM_SEED = 42
# What the runtime's 30 and 70 mean, as shares of the hours of patients without sepsis.
HIGH_SHARE = 0.12  # above 70
LOW_SHARE = 0.5  # below 30


def _first_values(path: Path) -> Dict[str, float]:
    """Return the first measured value of each field; NaN if it was never measured."""
    vitals, _, _, _ = load_patient(path, dict.fromkeys(MEASURED_FIELDS, float("nan")))
    first = vitals[MEASURED_FIELDS].bfill().iloc[0]
    return {str(field): float(value) for field, value in first.items()}


def _draw_unmeasured(firsts: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Return, per patient, a value for each field to use until it is measured.

    A fixed value would tell the network that a test was not ordered, and an ordered
    lactate test alone hints at sepsis. A value drawn from other patients does not.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    drawn = {}
    for field in MEASURED_FIELDS:
        values = np.array([first[field] for first in firsts])
        known = values[~np.isnan(values)]
        drawn[field] = rng.choice(known, len(firsts)) if len(known) else np.zeros(len(firsts))
    return [{f: float(drawn[f][i]) for f in MEASURED_FIELDS} for i in range(len(firsts))]


def _patient_features(
    path: Path, unmeasured: Optional[Dict[str, float]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    vitals, labels, _, _ = load_patient(path, unmeasured)
    rows = [buffer.get_all_features() for buffer in patient_buffers(vitals)]
    return np.concatenate(rows), labels


def _quiet_service_logs() -> None:
    # The service logs a gap for every hourly reading: 770,000 lines for the training set.
    logging.getLogger("src.inference").setLevel(logging.ERROR)


def load_training_set(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return inputs, labels and patient numbers, computed by the service's ``VitalBuffer``."""
    files = sorted((data_dir / TRAINING_SITE).glob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files in {data_dir / TRAINING_SITE}")
    with ProcessPoolExecutor(os.cpu_count() or 1, initializer=_quiet_service_logs) as pool:
        unmeasured = _draw_unmeasured(list(pool.map(_first_values, files, chunksize=100)))
        features, labels = zip(*pool.map(_patient_features, files, unmeasured, chunksize=100))
    patient = np.repeat(np.arange(len(files)), [len(y) for y in labels])
    return np.concatenate(features), np.concatenate(labels), patient


def patient_folds(labels: np.ndarray, patient: np.ndarray) -> np.ndarray:
    """Return a fold per hour. A patient is in one fold, and sepsis is spread evenly."""
    septic = np.bincount(patient, weights=labels) > 0
    fold = np.empty(len(septic), dtype=int)
    rng = np.random.default_rng(RANDOM_SEED)
    for group in (True, False):
        members = rng.permutation(np.flatnonzero(septic == group))
        fold[members] = np.arange(len(members)) % NETWORKS
    result: np.ndarray = fold[patient]
    return result


def build_model(input_shape: int, layers: Sequence[int] = LAYERS) -> "keras.Model":
    """
    Build a compact fully connected network.

    It uses only LiteRT builtin operations that integer accelerators also
    support (relu, logistic). Dropout exists during training only.

    Args:
        input_shape: Number of input features
        layers: Width of each hidden layer

    Returns:
        Compiled Keras Sequential model
    """
    import keras

    model = keras.Sequential([keras.layers.Input(shape=(input_shape,), dtype="float32")])
    for width in layers:
        penalty = keras.regularizers.L2(WEIGHT_PENALTY)
        model.add(keras.layers.Dense(width, activation="relu", kernel_regularizer=penalty))
        model.add(keras.layers.Dropout(DROPOUT))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model


def train_network(
    X: np.ndarray, labels: np.ndarray, held_out: np.ndarray, seed: int
) -> List[np.ndarray]:
    """Train one network without the ``held_out`` hours; return its weights."""
    import keras

    keras.utils.set_random_seed(seed)
    # Septic hours are rare. Give both classes the same total weight.
    weights = np.where(labels == 1, (1 - labels.mean()) / labels.mean(), 1.0).astype(np.float32)
    model = build_model(X.shape[1])
    model.fit(
        X[~held_out],
        labels[~held_out],
        sample_weight=weights[~held_out],
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X[held_out], labels[held_out], weights[held_out]),
        validation_batch_size=65536,
        callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
        verbose=2,
    )
    trained: List[np.ndarray] = model.get_weights()
    return trained


def merge_networks(networks: List[List[np.ndarray]]) -> List[np.ndarray]:
    """Return the weights of one wide network whose logit is the mean of all ``networks``."""
    merged: List[np.ndarray] = []
    for layer in range(0, len(networks[0]), 2):
        kernels = [n[layer] for n in networks]
        biases = [n[layer + 1] for n in networks]
        if layer == 0:  # every network reads the same inputs
            merged += [np.hstack(kernels), np.concatenate(biases)]
        elif layer == len(networks[0]) - 2:
            merged += [np.vstack(kernels) / len(networks), np.mean(biases, axis=0)]
        else:  # no connections between networks
            rows, columns = kernels[0].shape
            block = np.zeros((rows * len(networks), columns * len(networks)), dtype=np.float32)
            for i, kernel in enumerate(kernels):
                block[i * rows : (i + 1) * rows, i * columns : (i + 1) * columns] = kernel
            merged += [block, np.concatenate(biases)]
    return merged


def set_risk_bands(model: "keras.Model", X_quiet: np.ndarray) -> None:
    """Stretch the logit so that the runtime's 30 and 70 mark LOW_SHARE and HIGH_SHARE.

    ``X_quiet`` holds the hours of patients without sepsis. The order of the scores,
    and so every ranking metric, stays the same.
    """
    score = model.predict(X_quiet, batch_size=65536, verbose=0).ravel().astype(np.float64)
    score = np.clip(score, 1e-6, 1 - 1e-6)
    logit = np.log(score / (1 - score))
    low, high = np.quantile(logit, [LOW_SHARE, 1 - HIGH_SHARE])
    target = np.log(0.7 / 0.3)  # the logit of 0.7, and minus that of 0.3
    stretch = 2 * target / (high - low)
    kernel, bias = model.layers[-1].get_weights()
    model.layers[-1].set_weights([kernel * stretch, (bias - high) * stretch + target])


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


def export_litert_int8(
    model: "keras.Model",
    X_representative: np.ndarray,
    output_path: Path,
) -> bytes:
    """
    Export a fully integer-quantized LiteRT model.

    1. ``model.export(format="litert")`` writes the float32 model.
    2. LiteRT Quantizer recipe ``static_wi8_ai8`` quantizes weights and
       activations to int8 and makes the model input and output int8, which
       integer-only accelerators require.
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


def train(data_dir: Path) -> Tuple["keras.Model", np.ndarray]:
    """Return the trained model and the normalized inputs to calibrate the export with."""
    features, labels, patient = load_training_set(data_dir)
    print(f"{patient.max() + 1:,} patients, {len(labels):,} hours")
    # Train and calibrate on exactly what the runtime feeds the interpreter.
    X = SepsisScorer._normalize(features)
    fold = patient_folds(labels, patient)
    networks = [train_network(X, labels, fold == i, RANDOM_SEED + i) for i in range(NETWORKS)]

    model = build_model(X.shape[1], [width * NETWORKS for width in LAYERS])
    model.set_weights(merge_networks(networks))
    septic = np.bincount(patient, weights=labels) > 0
    set_risk_bands(model, X[~septic[patient]])
    sample = np.random.default_rng(RANDOM_SEED).permutation(len(X))[:REPRESENTATIVE_DATASET_SIZE]
    return model, X[sample]


def main(argv: Optional[List[str]] = None) -> None:
    """Train, export and validate the model."""
    parser = argparse.ArgumentParser(description="Train and export the sepsis model")
    parser.add_argument(
        "--data-dir", type=Path, required=True, help=f"Folder that holds {TRAINING_SITE}"
    )
    model, X_representative = train(parser.parse_args(argv).data_dir)

    print("\nExporting fully integer-quantized LiteRT model...")
    export_litert_int8(model, X_representative, TFLITE_OUTPUT_PATH)

    print("\nValidating with the LiteRT interpreter...")
    details = validate_exported_model(TFLITE_OUTPUT_PATH)
    print(f"  Input quantization: {details['input']['quantization']}")
    print(f"  Output quantization: {details['output']['quantization']}")


if __name__ == "__main__":
    main()

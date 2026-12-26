"""Guard: every shipped model must accept exactly what the runtime feeds it.

The runtime builds one row of FEATURE_NAMES in VitalBuffer.get_all_features() and
normalizes it in SepsisScorer. A model trained on any other shape fails every
inference, and the service silently degrades. These tests fail the build first.
"""

from pathlib import Path

import numpy as np
import pytest

from src.inference.sepsis_scorer import SepsisScorer
from src.inference.tflite_model import TFLiteModel
from src.inference.vital_buffer import VitalBuffer

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATHS = sorted(MODEL_DIR.glob("*.tflite"))


def _vital(hr, bp_sys, bp_dia, o2, temp, rr, wbc, lactate, sirs, qsofa):
    return {
        "hr": hr,
        "bp_sys": bp_sys,
        "bp_dia": bp_dia,
        "o2_sat": o2,
        "temperature": temp,
        "respiratory_rate": rr,
        "wbc": wbc,
        "lactate": lactate,
        "sirs_score": sirs,
        "qsofa_score": qsofa,
    }


def _buffer(vital, n=60):
    rng = np.random.default_rng(0)
    buf = VitalBuffer()
    for _ in range(n):
        jittered = {k: float(v) + float(rng.normal(0, 0.5)) for k, v in vital.items()}
        jittered["sirs_score"] = vital["sirs_score"]
        jittered["qsofa_score"] = vital["qsofa_score"]
        buf.add_vital(jittered)
    return buf


def test_models_present():
    assert MODEL_PATHS, f"no .tflite models in {MODEL_DIR}"


@pytest.mark.parametrize("path", MODEL_PATHS, ids=lambda p: p.name)
def test_model_input_matches_runtime_features(path):
    model = TFLiteModel(str(path))
    assert model.load()
    runtime_shape = VitalBuffer().get_all_features().shape
    assert model.get_input_shape() == runtime_shape
    assert model.get_output_shape() == (1, 1)


@pytest.mark.parametrize("path", MODEL_PATHS, ids=lambda p: p.name)
def test_model_separates_healthy_from_septic_shock(path):
    model = TFLiteModel(str(path))
    assert model.load()
    scorer = SepsisScorer(model)

    healthy = scorer.score(_buffer(_vital(72, 118, 76, 98, 37.0, 16, 7.0, 1.2, 0, 0)))
    assert not scorer.degraded
    shock = scorer.score(_buffer(_vital(130, 80, 48, 88, 39.0, 30, 16.0, 5.0, 4, 2)))
    assert not scorer.degraded

    assert healthy["risk_level"] == "LOW"
    assert shock["risk_level"] == "HIGH"

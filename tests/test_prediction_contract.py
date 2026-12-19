"""Outbound payloads must satisfy the vendored prediction contract (v2.2.0)."""

import json
import pathlib

import pytest

from src.mqtt import prediction_contract as pc

_CONTRACT_DIR = pathlib.Path(__file__).resolve().parents[1] / "contracts" / "predictions"

_RESULT = {
    "risk_score": 78.42,
    "risk_level": "HIGH",
    "confidence": 0.7842,
    "timestamp_ms": 1746376801250,
    "features_used": 20,
    "model_latency_ms": 1.87,
}
_VITAL = {"patient_id": "patient-001", "version": "2.1.1", "timestamp": 1746376800000}


@pytest.fixture(autouse=True)
def _loaded():
    pc.load(_CONTRACT_DIR)


def test_pin_matches_module_version():
    pin = json.loads((_CONTRACT_DIR.parent / "vitals" / "contract-pin.json").read_text())
    assert pin["tag"] == f"v{pc.PREDICTION_CONTRACT_VERSION}"


def test_single_pin_covers_predictions():
    assert not (_CONTRACT_DIR / "contract-pin.json").exists()
    pin = json.loads((_CONTRACT_DIR.parent / "vitals" / "contract-pin.json").read_text())
    for local in pin["predictions"]["local_schemas"].values():
        assert (_CONTRACT_DIR.parent.parent / local).is_file()


def test_build_prediction_carries_version_and_traceability():
    payload = json.loads(pc.build_prediction(_RESULT, _VITAL))
    assert payload["version"] == pc.PREDICTION_CONTRACT_VERSION
    assert payload["patient_id"] == "patient-001"
    assert payload["vitals_version"] == "2.1.1"
    assert payload["vitals_timestamp"] == 1746376800000


@pytest.mark.parametrize(
    "override",
    [{"risk_score": 150.0}, {"risk_level": "UNKNOWN"}, {"confidence": 1.5}, {"timestamp_ms": None}],
)
def test_build_prediction_rejects_contract_violations(override):
    with pytest.raises(pc.PredictionContractError):
        pc.build_prediction({**_RESULT, **override}, _VITAL)


def test_build_prediction_rejects_missing_vital_traceability():
    with pytest.raises(pc.PredictionContractError):
        pc.build_prediction(_RESULT, {"patient_id": "p"})


def test_build_status():
    payload = json.loads(pc.build_status("degraded", "/opt/medtech/models/m.tflite", 1))
    assert payload == {
        "version": pc.PREDICTION_CONTRACT_VERSION,
        "status": "degraded",
        "model_path": "/opt/medtech/models/m.tflite",
        "timestamp_ms": 1,
    }
    with pytest.raises(pc.PredictionContractError):
        pc.build_status("maybe", "m", 1)


def test_resolve_schema_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDTECH_PREDICTIONS_SCHEMA_DIR", str(_CONTRACT_DIR))
    assert pc.resolve_schema_dir() == _CONTRACT_DIR
    monkeypatch.setenv("MEDTECH_PREDICTIONS_SCHEMA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        pc.resolve_schema_dir()


def test_validators_load_lazily(monkeypatch):
    monkeypatch.setattr(pc, "_validators", {})
    monkeypatch.delenv("MEDTECH_PREDICTIONS_SCHEMA_DIR", raising=False)
    json.loads(pc.build_status("ok", "m", 1))

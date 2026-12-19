"""Validate outbound prediction and status payloads against the vendored contract.

Edge is the single writer for ``medtech/predictions/sepsis`` and
``medtech/predictions/status``. Every payload is validated against the schemas
vendored at the tag in ``contracts/vitals/contract-pin.json`` (one pin
for vitals and predictions) before it is published.

Schema directory resolution:
1. ``MEDTECH_PREDICTIONS_SCHEMA_DIR`` environment variable, if set.
2. ``contracts/predictions`` next to ``src/`` (device install and checkout).
3. ``/usr/share/medtech/contracts/predictions`` (container image).
"""

import json
import os
import pathlib
from typing import Any, Callable, Dict, Optional

import fastjsonschema

from src.utils.contract_pin import PINNED_CONTRACT_VERSION

# Payload ``version`` follows the single repo-wide contract pin, never a separate constant.
PREDICTION_CONTRACT_VERSION = PINNED_CONTRACT_VERSION

_ENV_VAR = "MEDTECH_PREDICTIONS_SCHEMA_DIR"
_REPO_DIR = pathlib.Path(__file__).resolve().parents[2] / "contracts" / "predictions"
_SYSTEM_DIR = pathlib.Path("/usr/share/medtech/contracts/predictions")
_PREDICTION_FILE = "predictions.schema.json"
_STATUS_FILE = "prediction-status.schema.json"

_validators: Dict[str, Callable[[Dict[str, Any]], Any]] = {}


class PredictionContractError(ValueError):
    """Raised when an outbound payload does not satisfy the prediction contract."""


def resolve_schema_dir() -> pathlib.Path:
    """Return the directory holding the prediction schemas.

    Raises:
        FileNotFoundError: If no candidate holds both schema files. Callers
            treat this as a fatal startup error.
    """
    raw = os.environ.get(_ENV_VAR, "").strip()
    candidates = [pathlib.Path(raw)] if raw else [_REPO_DIR, _SYSTEM_DIR]
    for directory in candidates:
        if (directory / _PREDICTION_FILE).is_file() and (directory / _STATUS_FILE).is_file():
            return directory
    raise FileNotFoundError(
        f"Prediction contract schemas not found in {', '.join(map(str, candidates))}. "
        f"Vendor contracts/predictions or set {_ENV_VAR}."
    )


def load(schema_dir: Optional[pathlib.Path] = None) -> pathlib.Path:
    """Compile both schemas; call once at startup. Returns the directory used."""
    directory = schema_dir or resolve_schema_dir()
    for key, name in (("prediction", _PREDICTION_FILE), ("status", _STATUS_FILE)):
        schema = json.loads((directory / name).read_text(encoding="utf-8"))
        _validators[key] = fastjsonschema.compile(schema)
    return directory


def _validate(key: str, payload: Dict[str, Any]) -> None:
    if key not in _validators:
        load()
    try:
        _validators[key](payload)
    except fastjsonschema.JsonSchemaException as exc:
        raise PredictionContractError(f"{key} payload violates contract: {exc}") from exc


def build_prediction(result: Dict[str, Any], vital: Dict[str, Any]) -> str:
    """Return the contract-valid JSON for a successful inference.

    Raises:
        PredictionContractError: If the payload does not satisfy the schema.
    """
    payload = {
        "version": PREDICTION_CONTRACT_VERSION,
        "patient_id": vital.get("patient_id"),
        "timestamp_ms": result.get("timestamp_ms"),
        "risk_score": result.get("risk_score"),
        "risk_level": result.get("risk_level"),
        "confidence": result.get("confidence"),
        "features_used": result.get("features_used"),
        "model_latency_ms": result.get("model_latency_ms"),
        "vitals_version": vital.get("version"),
        "vitals_timestamp": vital.get("timestamp"),
    }
    _validate("prediction", payload)
    return json.dumps(payload, indent=2)


def build_status(status: str, model_path: str, timestamp_ms: int) -> str:
    """Return the contract-valid JSON for the retained status topic.

    Raises:
        PredictionContractError: If the payload does not satisfy the schema.
    """
    payload = {
        "version": PREDICTION_CONTRACT_VERSION,
        "status": status,
        "model_path": model_path,
        "timestamp_ms": timestamp_ms,
    }
    _validate("status", payload)
    return json.dumps(payload)

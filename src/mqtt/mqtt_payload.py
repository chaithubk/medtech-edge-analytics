"""MQTT payload parsing and serialization for vital signs and predictions.

Telemetry contract: pinned by tag and commit in contracts/vitals/contract-pin.json.

Version handling (SemVer):
- Payloads must carry ``version`` in SemVer format: ``"MAJOR.MINOR.PATCH"``.
- MAJOR must equal 2 for this consumer build (different MAJOR = BREAKING, drop).
- Any MINOR or PATCH within MAJOR 2 is accepted (backward-compatible additions).
- Legacy two-part ``"2.0"`` is accepted with a deprecation warning (migration window).

Forward-compatibility:
- Unknown fields from newer contract revisions are stripped with a WARNING rather
  than causing a hard rejection, so the pipeline keeps processing when a producer
  upgrades to a MINOR contract release before the consumer is updated.
- All fields required by the pinned v2.1.1 contract must still be present.
"""

import json
import pathlib
from typing import Any, Callable, Dict, Optional

import fastjsonschema

from src.utils.contract_pin import PINNED_CONTRACT_VERSION
from src.utils.contract_compat import (
    ACCEPT_NEWER_MINOR,
    REJECT,
    check_version,
    strip_unknown_fields,
)
from src.utils.logger import get_logger
from src.utils.schema_loader import resolve_schema_path

logger = get_logger(__name__)

# Pinned contract version for this build. Version rule: ADR 0003 in
# medtech-telemetry-contract (same MAJOR accepted, newer MINOR with a warning).
VITALS_SCHEMA_VERSION = PINNED_CONTRACT_VERSION

# Required fields for v2 vital signs.
# sepsis_onset_ts is required by the contract but nullable (None = onset not yet determined).
_VITAL_REQUIRED_FIELDS = [
    "version",
    "patient_id",
    "scenario",
    "scenario_stage",
    "timestamp",
    "hr",
    "bp_sys",
    "bp_dia",
    "o2_sat",
    "temperature",
    "respiratory_rate",
    "wbc",
    "lactate",
    "creatinine",
    "altered_mentation",
    "sirs_score",
    "qsofa_score",
    "sepsis_stage",
    "sepsis_onset_ts",
    "quality",
    "source",
]

# All property names permitted by the v2 contract (additionalProperties: false).
_VITAL_ALLOWED_FIELDS: frozenset = frozenset(_VITAL_REQUIRED_FIELDS)

# Physiological plausibility limits (field: (min, max), inclusive). Reject only values that
# cannot be a real measurement. Source of truth: medtech-telemetry-contract
# docs/adr/0002-vitals-validity-ranges.md; keep in step with it.
_VITAL_RANGES: Dict[str, tuple] = {
    "hr": (20.0, 300.0),
    "bp_sys": (30.0, 300.0),
    "bp_dia": (10.0, 200.0),
    "o2_sat": (30.0, 100.0),
    "temperature": (25.0, 45.0),
    "respiratory_rate": (2.0, 80.0),
    "wbc": (0.1, 500.0),
    "lactate": (0.1, 30.0),
    "creatinine": (0.1, 30.0),
    "sirs_score": (0.0, 4.0),
    "qsofa_score": (0.0, 3.0),
}

_PREDICTION_REQUIRED_FIELDS = [
    "risk_score",
    "risk_level",
    "confidence",
    "timestamp_ms",
    "features_used",
    "model_latency_ms",
]


_validate_schema: Optional[Callable[[Any], Any]] = None


def load_schema() -> pathlib.Path:
    """Compile the vitals contract schema and return its path.

    Raises:
        OSError: If the schema is missing or unreadable.
        ValueError: If the file is not a usable JSON Schema.
    """
    global _validate_schema
    path = resolve_schema_path()
    try:
        _validate_schema = fastjsonschema.compile(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, fastjsonschema.JsonSchemaDefinitionException) as exc:
        raise ValueError(f"Vitals contract schema at '{path}' is not usable: {exc}") from exc
    return path


def parse_vital(payload_str: str) -> dict:
    """Parse and validate a v2 JSON vital signs payload string.

        Enforces the pinned v2 contract with SemVer compatibility rules:
        - ``version`` must be compatible with pinned ``2.1.1`` (same MAJOR).
            Different MAJOR values are rejected.
        - Unknown fields are stripped with a warning (forward compatibility for
            MINOR/PATCH producer upgrades).
    - All required fields must be present.
    - ``sepsis_onset_ts`` must be ``None`` or an integer epoch-ms value.
    - Numeric vitals must fall within the expected clinical ranges.
    - The payload must satisfy the vitals contract schema.
    - ``patient_id`` must not be empty.

    Args:
        payload_str: JSON-encoded string with v2 vital sign data.

    Returns:
        Validated vital signs dict.

    Raises:
        ValueError: If JSON is invalid, version is incompatible, required
            fields are missing, ``sepsis_onset_ts`` has an invalid type, or
            numeric values are out of the expected clinical range.
    """
    try:
        data: Dict[str, Any] = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse vital payload: %s", exc)
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Vital payload must be a JSON object, got {type(data).__name__}")

    # --- Version contract enforcement (ADR 0003) ---
    received_version: object = data.get("version")
    outcome = check_version(received_version, VITALS_SCHEMA_VERSION)
    if outcome == REJECT:
        logger.error(
            "Vitals contract version incompatible: pinned='%s', received='%s'. "
            "Dropping message. Ensure producer and consumer are on compatible contract versions.",
            VITALS_SCHEMA_VERSION,
            received_version,
        )
        raise ValueError(
            f"Schema version mismatch: expected compatible version with '{VITALS_SCHEMA_VERSION}', "
            f"got '{received_version}'"
        )

    # --- Unknown fields ---
    # Tolerated only from a newer MINOR (additionalProperties: false in the schema);
    # at or below the pin an unknown field is a producer fault.
    unknown_keys = set(data.keys()) - _VITAL_ALLOWED_FIELDS
    if unknown_keys and outcome != ACCEPT_NEWER_MINOR:
        logger.warning(
            "Unknown field(s) %s in payload at version '%s'.",
            sorted(unknown_keys),
            received_version,
        )
        raise ValueError(f"Unknown field(s) not in pinned contract: {sorted(unknown_keys)}")
    if outcome == ACCEPT_NEWER_MINOR:
        data, removed = strip_unknown_fields(
            data, {"properties": dict.fromkeys(_VITAL_ALLOWED_FIELDS)}
        )
        logger.warning(
            "Payload version '%s' is newer than pinned '%s'; stripped unknown field(s): %s.",
            received_version,
            VITALS_SCHEMA_VERSION,
            removed,
        )

    # --- Required field presence ---
    for field in _VITAL_REQUIRED_FIELDS:
        if field not in data:
            logger.warning("Missing required vital field: '%s'", field)
            raise ValueError(f"Missing required field: '{field}'")

    # --- sepsis_onset_ts: must be null or an integer epoch-ms value ---
    onset_ts = data.get("sepsis_onset_ts")
    if onset_ts is not None and not isinstance(onset_ts, int):
        logger.warning("Invalid sepsis_onset_ts value: %r", onset_ts)
        raise ValueError(
            f"'sepsis_onset_ts' must be null or an integer epoch-ms value, got: {onset_ts!r}"
        )

    # altered_mentation must be boolean in v2.1+ contract.
    if not isinstance(data.get("altered_mentation"), bool):
        logger.warning("Invalid altered_mentation value: %r", data.get("altered_mentation"))
        raise ValueError("'altered_mentation' must be a boolean value")

    # --- Numeric range validation ---
    for field, (lo, hi) in _VITAL_RANGES.items():
        try:
            value = float(data[field])
        except (TypeError, ValueError) as exc:
            logger.warning("Non-numeric value for vital field '%s': %s", field, data[field])
            raise ValueError(f"Non-numeric value for '{field}': {data[field]}") from exc
        if not (lo <= value <= hi):
            logger.warning("Vital field '%s' out of range [%s, %s]: %s", field, lo, hi, value)
            raise ValueError(f"Value for '{field}' out of range [{lo}, {hi}]: {value}")

    # --- Full contract schema (types, enums, everything not covered above) ---
    if _validate_schema is None:
        load_schema()
    assert _validate_schema is not None
    try:
        _validate_schema(data)
    except fastjsonschema.JsonSchemaException as exc:
        logger.warning("Vital payload violates the contract: %s", exc)
        raise ValueError(f"Payload violates the vitals contract: {exc}") from exc

    # The prediction contract requires a patient; the vitals schema allows an empty string.
    if not data["patient_id"].strip():
        logger.warning("Empty patient_id in vital payload")
        raise ValueError("'patient_id' must not be empty")

    return data


def serialize_prediction(prediction: dict) -> str:
    """Serialize a prediction dict to a pretty-printed JSON string.

    Args:
        prediction: Dict with keys: risk_score, risk_level, confidence,
            timestamp_ms, features_used, model_latency_ms.

    Returns:
        JSON string with 2-space indentation.

    Raises:
        ValueError: If required fields are missing from prediction.
    """
    for field in _PREDICTION_REQUIRED_FIELDS:
        if field not in prediction:
            raise ValueError(f"Missing required prediction field: '{field}'")
    return json.dumps(prediction, indent=2)

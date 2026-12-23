"""Inbound payloads must satisfy the vendored vitals contract, not only its ranges."""

import json

import pytest

from src.__main__ import _SCENARIOS
from src.mqtt import mqtt_payload


def _vital(**overrides):
    return {**_SCENARIOS["healthy"], "timestamp": 1712973600000, **overrides}


@pytest.mark.parametrize(
    "overrides",
    [
        {"hr": "80"},
        {"hr": True},
        {"timestamp": "1712973600000"},
        {"timestamp": -1},
        {"patient_id": ""},
        {"patient_id": "  "},
        {"patient_id": 7},
        {"scenario": "unknown"},
        {"sepsis_stage": "unknown"},
        {"sirs_score": 1.5},
        {"quality": None},
        {"sepsis_onset_ts": True},
    ],
    ids=str,
)
def test_payload_outside_the_contract_is_rejected(overrides):
    mqtt_payload.parse_vital(json.dumps(_vital()))
    with pytest.raises(ValueError):
        mqtt_payload.parse_vital(json.dumps(_vital(**overrides)))


@pytest.mark.parametrize("payload", ["[]", "1", "null"])
def test_non_object_payload_is_rejected(payload):
    with pytest.raises(ValueError, match="JSON object"):
        mqtt_payload.parse_vital(payload)

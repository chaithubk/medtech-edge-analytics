"""Boundary tests for the shared vitals validity ranges.

The limits are read from the pinned schema, so a pin update needs no change here.
Each limit is accepted (inclusive) and the value just outside it is rejected; NaN is rejected.
"""

import json

import pytest

from src.mqtt import mqtt_payload
from src.utils.contract_pin import PINNED_CONTRACT_VERSION as PIN
from src.utils.schema_loader import resolve_schema_path

_BASE = {
    "version": PIN,
    "patient_id": "patient-range-001",
    "scenario": "sepsis",
    "scenario_stage": "sepsis",
    "timestamp": 1712973600000,
    "hr": 80.0,
    "bp_sys": 120.0,
    "bp_dia": 80.0,
    "o2_sat": 97.0,
    "temperature": 37.0,
    "respiratory_rate": 16.0,
    "wbc": 7.5,
    "lactate": 0.9,
    "creatinine": 1.0,
    "altered_mentation": False,
    "sirs_score": 0,
    "qsofa_score": 0,
    "sepsis_stage": "none",
    "sepsis_onset_ts": None,
    "quality": "good",
    "source": "simulator",
}

_SCHEMA = json.loads(resolve_schema_path().read_text(encoding="utf-8"))
LIMITS = {
    f: (s["minimum"], s["maximum"]) for f, s in _SCHEMA["properties"].items() if "maximum" in s
}

_EPS = 0.01


def _parse(**overrides):
    payload = dict(_BASE)
    payload.update(overrides)
    return mqtt_payload.parse_vital(json.dumps(payload))


@pytest.mark.parametrize("field", sorted(LIMITS))
def test_limits_inclusive_and_nearest_outside_rejected(field):
    lo, hi = LIMITS[field]
    assert _parse(**{field: lo})[field] == lo
    assert _parse(**{field: hi})[field] == hi
    for outside in (lo - _EPS, hi + _EPS):
        with pytest.raises(ValueError, match="out of range"):
            _parse(**{field: outside})


def test_nan_rejected():
    payload = json.dumps(_BASE).replace('"hr": 80.0', '"hr": NaN')
    with pytest.raises(ValueError, match="out of range"):
        mqtt_payload.parse_vital(payload)

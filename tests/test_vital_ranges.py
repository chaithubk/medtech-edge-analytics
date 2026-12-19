"""Boundary tests for the shared vitals validity ranges.

Limits mirror medtech-telemetry-contract docs/adr/0002-vitals-validity-ranges.md.
Each limit is accepted (inclusive) and the value just outside it is rejected.
"""

import json

import pytest

from src.mqtt import mqtt_payload
from src.utils.contract_compat import PINNED_CONTRACT_VERSION as PIN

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

# field: (min, max) per the ADR table.
ADR_LIMITS = {
    "hr": (20, 300),
    "bp_sys": (30, 300),
    "bp_dia": (10, 200),
    "o2_sat": (30, 100),
    "temperature": (25, 45),
    "respiratory_rate": (2, 80),
    "wbc": (0.1, 500),
    "lactate": (0.1, 30),
    "creatinine": (0.1, 30),
    "sirs_score": (0, 4),
    "qsofa_score": (0, 3),
}

_EPS = 0.01


def _parse(**overrides):
    payload = dict(_BASE)
    payload.update(overrides)
    return mqtt_payload.parse_vital(json.dumps(payload))


def test_ranges_match_adr():
    assert {k: tuple(v) for k, v in mqtt_payload._VITAL_RANGES.items()} == ADR_LIMITS


@pytest.mark.parametrize("field", sorted(ADR_LIMITS))
def test_limits_inclusive(field):
    lo, hi = ADR_LIMITS[field]
    assert _parse(**{field: lo})[field] == lo
    assert _parse(**{field: hi})[field] == hi


@pytest.mark.parametrize("field", sorted(ADR_LIMITS))
def test_below_min_rejected(field):
    lo, _ = ADR_LIMITS[field]
    with pytest.raises(ValueError, match="out of range"):
        _parse(**{field: lo - _EPS})


@pytest.mark.parametrize("field", sorted(ADR_LIMITS))
def test_above_max_rejected(field):
    _, hi = ADR_LIMITS[field]
    with pytest.raises(ValueError, match="out of range"):
        _parse(**{field: hi + _EPS})


@pytest.mark.parametrize("hr", [181, 220, 250])
def test_sepsis_tachycardia_above_180_accepted(hr):
    assert _parse(hr=hr)["hr"] == hr


def test_nan_rejected():
    payload = json.dumps(_BASE).replace('"hr": 80.0', '"hr": NaN')
    with pytest.raises(ValueError, match="out of range"):
        mqtt_payload.parse_vital(payload)

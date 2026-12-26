"""Pytest configuration and shared fixtures."""

import os
from unittest.mock import MagicMock

import numpy as np
import pytest

from scripts import contract_schemas
from src.utils.contract_pin import PINNED_CONTRACT_VERSION as PIN

SCHEMA_DIR = contract_schemas.cached()
VITALS_SCHEMA = SCHEMA_DIR / "vitals" / "vitals.schema.json"
os.environ.setdefault("MEDTECH_CONTRACTS_DIR", str(SCHEMA_DIR))
os.environ.setdefault("MEDTECH_VITALS_SCHEMA", str(VITALS_SCHEMA))


@pytest.fixture
def sample_vital():
    """Sample v2 vital reading (healthy patient)."""
    return {
        "version": PIN,
        "patient_id": "patient-001",
        "scenario": "healthy",
        "scenario_stage": "healthy",
        "timestamp": 1712973600000,
        "hr": 92.0,
        "bp_sys": 135.0,
        "bp_dia": 85.0,
        "o2_sat": 98.0,
        "temperature": 37.2,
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


@pytest.fixture
def sample_vital_unhealthy():
    """Unhealthy v2 vital (sepsis indicators)."""
    return {
        "version": PIN,
        "patient_id": "patient-002",
        "scenario": "sepsis",
        "scenario_stage": "sepsis_onset",
        "timestamp": 1712973600000,
        "hr": 125.0,  # Elevated
        "bp_sys": 95.0,  # Low
        "bp_dia": 55.0,  # Low
        "o2_sat": 88.0,  # Low
        "temperature": 39.5,  # Elevated
        "respiratory_rate": 26.0,  # Elevated
        "wbc": 14.5,  # Elevated
        "lactate": 3.2,  # Elevated
        "creatinine": 1.0,
        "altered_mentation": False,
        "sirs_score": 3,
        "qsofa_score": 2,
        "sepsis_stage": "sepsis",
        "sepsis_onset_ts": None,
        "quality": "degraded",
        "source": "simulator",
    }


@pytest.fixture
def vital_sequence():
    """10 healthy v2 vitals (100 seconds of data)."""
    vitals = []
    base_time = 1712973600000
    rng = np.random.default_rng(42)
    for i in range(10):
        vitals.append(
            {
                "version": PIN,
                "patient_id": "patient-001",
                "scenario": "healthy",
                "scenario_stage": "healthy",
                "timestamp": base_time + (i * 10000),
                "hr": 80.0 + rng.normal(0, 3),
                "bp_sys": 120.0 + rng.normal(0, 5),
                "bp_dia": 80.0 + rng.normal(0, 4),
                "o2_sat": 97.0 + rng.normal(0, 1),
                "temperature": 37.0 + rng.normal(0, 0.3),
                "respiratory_rate": 16.0 + rng.normal(0, 1),
                "wbc": 7.5 + rng.normal(0, 0.5),
                "lactate": 0.9 + rng.normal(0, 0.1),
                "creatinine": 1.0,
                "altered_mentation": False,
                "sirs_score": 0,
                "qsofa_score": 0,
                "sepsis_stage": "none",
                "sepsis_onset_ts": None,
                "quality": "good",
                "source": "simulator",
            }
        )
    return vitals


@pytest.fixture
def mock_tflite_model():
    """Mock LiteRT model."""
    mock_model = MagicMock()
    mock_model.allocate_tensors = MagicMock()
    mock_model.get_input_details = MagicMock(return_value=[{"index": 0, "shape": (1, 20)}])
    mock_model.get_output_details = MagicMock(return_value=[{"index": 0, "shape": (1, 1)}])
    mock_model.set_tensor = MagicMock()
    mock_model.invoke = MagicMock()
    mock_model.get_tensor = MagicMock(return_value=np.array([[0.75]]))
    return mock_model


@pytest.fixture
def mock_mqtt_client():
    """Mock MQTT client."""
    mock_client = MagicMock()
    mock_client.connect = MagicMock(return_value=(0, None))
    mock_client.subscribe = MagicMock(return_value=(0, 1))
    mock_client.publish = MagicMock(return_value=(0, 1))
    mock_client.disconnect = MagicMock()
    mock_client.is_connected = MagicMock(return_value=True)
    return mock_client


@pytest.fixture(autouse=True)
def _fresh_vitals_schema(monkeypatch):
    """Tests that start the service with a stub schema must not leak it into others."""
    monkeypatch.setattr("src.mqtt.mqtt_payload._validate_schema", None)

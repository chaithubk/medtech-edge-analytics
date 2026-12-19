"""Tests for the service entry point: status publishing and fail-safe suppression."""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from src.utils.config import Config
from src.utils.contract_compat import PINNED_CONTRACT_VERSION as PIN

_SCHEMA_ENV = "MEDTECH_VITALS_SCHEMA"


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run main() in scenario mode for one loop iteration; return the MQTT mock."""
    schema_file = tmp_path / "vitals.schema.json"
    schema_file.write_text("{}")
    monkeypatch.setenv(_SCHEMA_ENV, str(schema_file))
    monkeypatch.setattr(sys, "argv", ["medtech-edge-analytics", "--scenario", "sepsis"])

    def _run(model_loaded: bool, scorer=None, connect_ok: bool = True):
        mqtt = MagicMock()
        mqtt.connect.return_value = connect_ok
        mqtt.publish.return_value = True
        model = MagicMock()
        model.load.return_value = model_loaded
        model.is_loaded.return_value = model_loaded
        patches = [
            patch("src.__main__.TFLiteModel", return_value=model),
            patch("src.__main__.MQTTClient", return_value=mqtt),
            patch("src.__main__._stop_event"),
            patch("src.__main__.time.sleep"),
            patch("src.__main__.signal.signal"),
        ]
        if scorer is not None:
            patches.append(patch("src.__main__.SepsisScorer", return_value=scorer))
        with patches[0], patches[1], patches[2] as stop, patches[3], patches[4]:
            stop.is_set.side_effect = [False, True]
            if scorer is not None:
                with patches[5]:
                    from src.__main__ import main

                    main()
            else:
                from src.__main__ import main

                main()
        return mqtt

    return _run


def _published(mqtt, topic):
    return [c.args[1] for c in mqtt.publish.call_args_list if c.args[0] == topic]


def test_degraded_model_suppresses_prediction_and_reports_status(run_main):
    mqtt = run_main(model_loaded=False, connect_ok=False)

    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []
    status = [json.loads(p) for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert [s["status"] for s in status] == ["degraded"]
    assert all(s["version"] == "2.2.0" for s in status)
    mqtt.disconnect.assert_called_once()


def test_healthy_scorer_publishes_prediction_with_traceability(run_main):
    scorer = MagicMock()
    scorer.degraded = False
    scorer.score.return_value = {
        "risk_score": 72.0,
        "risk_level": "HIGH",
        "confidence": 0.9,
        "model_latency_ms": 3.2,
        "timestamp_ms": 1712973600000,
        "features_used": 20,
    }

    mqtt = run_main(model_loaded=True, scorer=scorer)

    status = [json.loads(p)["status"] for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert status == ["ok"]
    predictions = [json.loads(p) for p in _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS)]
    assert len(predictions) == 1
    assert predictions[0]["risk_score"] == 72.0
    assert predictions[0]["patient_id"] == "demo-sepsis-001"
    assert predictions[0]["vitals_version"] == PIN
    assert predictions[0]["version"] == "2.2.0"


def test_contract_violation_suppresses_prediction_and_reports_degraded(run_main):
    scorer = MagicMock()
    scorer.degraded = False
    scorer.score.return_value = {
        "risk_score": 172.0,
        "risk_level": "HIGH",
        "confidence": 1.72,
        "model_latency_ms": 3.2,
        "timestamp_ms": 1712973600000,
        "features_used": 20,
    }

    mqtt = run_main(model_loaded=True, scorer=scorer)

    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []
    status = [json.loads(p)["status"] for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert status == ["degraded"]


def test_missing_prediction_schemas_is_fatal(run_main, monkeypatch, tmp_path):
    monkeypatch.setenv("MEDTECH_PREDICTIONS_SCHEMA_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        run_main(model_loaded=True)
    assert exc.value.code == 1


def test_processing_error_is_contained(run_main):
    scorer = MagicMock()
    scorer.score.side_effect = RuntimeError("boom")

    mqtt = run_main(model_loaded=True, scorer=scorer)

    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []

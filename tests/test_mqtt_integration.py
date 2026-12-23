"""Tests for MQTT client and payload handling."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.mqtt import mqtt_payload
from src.mqtt.mqtt_client import MQTTClient
from src.utils.contract_pin import PINNED_CONTRACT_VERSION as PIN

MAJOR = int(PIN.split(".")[0])

# ── mqtt_payload tests ──────────────────────────────────────────────────────


class TestMqttPayload:
    """Tests for v2 MQTT payload parsing and serialisation."""

    VALID_VITAL = json.dumps(
        {
            "version": PIN,
            "patient_id": "patient-test-001",
            "scenario": "healthy",
            "scenario_stage": "healthy",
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
    )

    # ── happy-path ────────────────────────────────────────────────────────────

    def test_parse_vital_valid(self):
        vital = mqtt_payload.parse_vital(self.VALID_VITAL)
        assert vital["hr"] == 80.0
        assert vital["bp_sys"] == 120.0
        assert vital["version"] == PIN
        assert vital["patient_id"] == "patient-test-001"
        assert vital["respiratory_rate"] == 16.0
        assert vital["lactate"] == 0.9
        assert vital["sirs_score"] == 0.0
        assert vital["qsofa_score"] == 0.0

    def test_parse_vital_sepsis_onset_ts_null(self):
        """sepsis_onset_ts is allowed to be null (onset not yet determined)."""
        vital = mqtt_payload.parse_vital(self.VALID_VITAL)
        assert vital.get("sepsis_onset_ts") is None

    def test_parse_vital_sepsis_onset_ts_populated(self):
        """sepsis_onset_ts is accepted when it holds an epoch-ms value."""
        data = json.loads(self.VALID_VITAL)
        data["sepsis_onset_ts"] = 1712973620000
        vital = mqtt_payload.parse_vital(json.dumps(data))
        assert vital["sepsis_onset_ts"] == 1712973620000

    # ── schema version enforcement ────────────────────────────────────────────

    def test_parse_vital_version_mismatch_rejected(self):
        """Messages with a different MAJOR version must be rejected with a clear error."""
        data = json.loads(self.VALID_VITAL)
        data["version"] = "1.0.0"
        with pytest.raises(ValueError, match="Schema version mismatch"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_version_missing_rejected(self):
        """Payload with no version field must be rejected."""
        data = json.loads(self.VALID_VITAL)
        del data["version"]
        with pytest.raises(ValueError, match="Schema version mismatch"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_version_none_rejected(self):
        """Explicit null version must be rejected."""
        data = json.loads(self.VALID_VITAL)
        data["version"] = None
        with pytest.raises(ValueError, match="Schema version mismatch"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_minor_version_upgrade_accepted(self):
        """Payloads from a MINOR contract upgrade (e.g. 2.1.0) must be accepted."""
        data = json.loads(self.VALID_VITAL)
        data["version"] = f"{MAJOR}.1.0"
        vital = mqtt_payload.parse_vital(json.dumps(data))
        # version field is preserved in the returned dict after unknown-fields pass
        assert vital["version"] == f"{MAJOR}.1.0"

    def test_parse_vital_two_part_version_rejected(self):
        """Two-part versions are no longer accepted (ADR 0003: strict MAJOR.MINOR.PATCH)."""
        data = json.loads(self.VALID_VITAL)
        data["version"] = f"{MAJOR}.0"
        with pytest.raises(ValueError, match="version mismatch"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_schema_version_alias_rejected(self):
        """schema_version alias is not supported; payload must use the 'version' key."""
        data = json.loads(self.VALID_VITAL)
        del data["version"]
        data["schema_version"] = "2.0.0"
        with pytest.raises(ValueError, match="Schema version mismatch"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_numeric_version_rejected(self):
        """Numeric version values are not permitted; string '2.0' is required."""
        data = json.loads(self.VALID_VITAL)
        data["version"] = 2
        with pytest.raises(ValueError, match="Schema version mismatch"):
            mqtt_payload.parse_vital(json.dumps(data))

    # ── missing / invalid field handling ─────────────────────────────────────

    def test_parse_vital_extra_fields_tolerated(self):
        """Payload with unknown fields from a newer MINOR contract must be accepted.

        Unknown fields are stripped with a WARNING instead of causing hard rejection,
        so the pipeline keeps running when a producer is upgraded before this consumer.
        """
        data = json.loads(self.VALID_VITAL)
        data["version"] = f"{MAJOR}.99.0"
        data["new_field_from_minor_upgrade"] = "some_value"
        vital = mqtt_payload.parse_vital(json.dumps(data))
        # Unknown field is stripped, all required fields are preserved
        assert "new_field_from_minor_upgrade" not in vital
        assert vital["hr"] == 80.0

    def test_parse_vital_sepsis_onset_ts_missing_rejected(self):
        """Payload missing sepsis_onset_ts must be rejected (field is required by contract)."""
        data = json.loads(self.VALID_VITAL)
        del data["sepsis_onset_ts"]
        with pytest.raises(ValueError, match="Missing required field: 'sepsis_onset_ts'"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_sepsis_onset_ts_float_rejected(self):
        """A float sepsis_onset_ts must be rejected; only null or integer epoch-ms is valid."""
        data = json.loads(self.VALID_VITAL)
        data["sepsis_onset_ts"] = 1712973620000.5
        with pytest.raises(ValueError, match="sepsis_onset_ts"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_invalid_json(self):
        with pytest.raises(ValueError, match="Invalid JSON"):
            mqtt_payload.parse_vital("{not valid json}")

    def test_parse_vital_missing_fields(self):
        """Payload missing required field (e.g. patient_id) must be rejected."""
        payload = json.dumps({"version": PIN, "timestamp": 1000, "hr": 80.0})
        with pytest.raises(ValueError, match="Missing required field"):
            mqtt_payload.parse_vital(payload)

    def test_parse_vital_missing_respiratory_rate(self):
        data = json.loads(self.VALID_VITAL)
        del data["respiratory_rate"]
        with pytest.raises(ValueError, match="Missing required field: 'respiratory_rate'"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_missing_lactate(self):
        data = json.loads(self.VALID_VITAL)
        del data["lactate"]
        with pytest.raises(ValueError, match="Missing required field: 'lactate'"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_missing_sirs_score(self):
        data = json.loads(self.VALID_VITAL)
        del data["sirs_score"]
        with pytest.raises(ValueError, match="Missing required field: 'sirs_score'"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_missing_qsofa_score(self):
        data = json.loads(self.VALID_VITAL)
        del data["qsofa_score"]
        with pytest.raises(ValueError, match="Missing required field: 'qsofa_score'"):
            mqtt_payload.parse_vital(json.dumps(data))

    # ── range validation ──────────────────────────────────────────────────────

    def test_parse_vital_out_of_range(self):
        data = json.loads(self.VALID_VITAL)
        data["hr"] = 300.1
        with pytest.raises(ValueError, match="out of range"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_o2_out_of_range(self):
        data = json.loads(self.VALID_VITAL)
        data["o2_sat"] = 20.0
        with pytest.raises(ValueError, match="out of range"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_respiratory_rate_out_of_range(self):
        data = json.loads(self.VALID_VITAL)
        data["respiratory_rate"] = 100.0
        with pytest.raises(ValueError, match="out of range"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_lactate_out_of_range(self):
        data = json.loads(self.VALID_VITAL)
        data["lactate"] = 50.0
        with pytest.raises(ValueError, match="out of range"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_sirs_score_out_of_range(self):
        data = json.loads(self.VALID_VITAL)
        data["sirs_score"] = 5.0
        with pytest.raises(ValueError, match="out of range"):
            mqtt_payload.parse_vital(json.dumps(data))

    def test_parse_vital_qsofa_score_out_of_range(self):
        data = json.loads(self.VALID_VITAL)
        data["qsofa_score"] = 4.0
        with pytest.raises(ValueError, match="out of range"):
            mqtt_payload.parse_vital(json.dumps(data))

    # ── prediction serialisation ──────────────────────────────────────────────

    def test_serialize_prediction(self):
        prediction = {
            "risk_score": 25.5,
            "risk_level": "LOW",
            "confidence": 0.255,
            "timestamp_ms": 1712973600000,
            "features_used": 20,
            "model_latency_ms": 5.2,
        }
        result = mqtt_payload.serialize_prediction(prediction)
        parsed = json.loads(result)
        assert parsed["risk_score"] == 25.5
        assert parsed["risk_level"] == "LOW"
        assert "  " in result  # pretty-printed with 2-space indent

    def test_serialize_prediction_with_traceability_fields(self):
        """Prediction payload with traceability fields must serialise cleanly."""
        prediction = {
            "risk_score": 75.0,
            "risk_level": "HIGH",
            "confidence": 0.75,
            "timestamp_ms": 1712973600000,
            "features_used": 20,
            "model_latency_ms": 3.1,
            "patient_id": "patient-001",
            "vitals_version": "2.0.0",
            "vitals_timestamp": 1712973600000,
        }
        result = mqtt_payload.serialize_prediction(prediction)
        parsed = json.loads(result)
        assert parsed["patient_id"] == "patient-001"
        assert parsed["vitals_version"] == "2.0.0"
        assert parsed["vitals_timestamp"] == 1712973600000

    def test_serialize_prediction_missing_field(self):
        with pytest.raises(ValueError, match="Missing required prediction field"):
            mqtt_payload.serialize_prediction({"risk_score": 50.0})


# ── MQTTClient tests ─────────────────────────────────────────────────────────


class TestMQTTClient:
    def test_is_connected_before_connect(self):
        client = MQTTClient("localhost", 1883)
        assert client.is_connected() is False

    def test_connect_while_broker_is_down_keeps_retrying(self):
        """A refused first connection leaves the client disconnected but still trying."""
        client = MQTTClient("127.0.0.1", 19999, client_id="test-fail")
        assert client.connect() is True
        try:
            assert client.is_connected() is False
            assert client._client._thread.is_alive()
        finally:
            client.disconnect()

    def test_subscribe_stores_callback(self):
        client = MQTTClient("localhost", 1883)
        callback = MagicMock()
        result = client.subscribe("test/topic", callback)
        assert result is True
        assert "test/topic" in client._subscriptions

    def test_publish_when_not_connected(self):
        """Publish should handle errors gracefully."""
        client = MQTTClient("localhost", 1883)
        mock_result = MagicMock()
        mock_result.rc = 4  # MQTT_ERR_NO_CONN
        with patch.object(client._client, "publish", return_value=mock_result):
            result = client.publish("test/topic", '{"key": "value"}')
        assert result is False

    def test_disconnect_when_not_connected(self):
        """Disconnect should handle the not-connected case gracefully."""
        client = MQTTClient("localhost", 1883)
        result = client.disconnect()
        assert isinstance(result, bool)

    def test_on_message_dispatch(self):
        """on_message callback should dispatch to registered handler."""
        client = MQTTClient("localhost", 1883)
        received = []

        client._subscriptions["vitals/test"] = lambda payload: received.append(payload)

        mock_msg = MagicMock()
        mock_msg.topic = "vitals/test"
        mock_msg.payload = b'{"hr": 80.0}'

        client._on_message(None, None, mock_msg)
        assert received == ['{"hr": 80.0}']

    def test_on_message_wildcard_dispatch(self):
        """on_message should dispatch to wildcard subscriptions via topic_matches_sub."""
        client = MQTTClient("localhost", 1883)
        received = []
        client._subscriptions["vitals/#"] = lambda payload: received.append(payload)

        mock_msg = MagicMock()
        mock_msg.topic = "vitals/room1/sensor2"
        mock_msg.payload = b'{"hr": 75.0}'

        client._on_message(None, None, mock_msg)
        assert received == ['{"hr": 75.0}']

    def test_on_message_no_duplicate_dispatch(self):
        """Same callback registered to two matching wildcards should only be called once."""
        client = MQTTClient("localhost", 1883)
        received = []

        def callback(payload):
            received.append(payload)

        client._subscriptions["vitals/#"] = callback
        client._subscriptions["vitals/+"] = callback  # same callback object

        mock_msg = MagicMock()
        mock_msg.topic = "vitals/room1"
        mock_msg.payload = b'{"hr": 80.0}'

        client._on_message(None, None, mock_msg)
        assert len(received) == 1  # deduplication by callback identity

    def test_on_connect_sets_connected(self):
        client = MQTTClient("localhost", 1883)
        client._on_connect(client._client, None, {}, 0)
        assert client.is_connected() is True

    def test_on_disconnect_clears_connected(self):
        client = MQTTClient("localhost", 1883)
        client._connected = True
        client._on_disconnect(client._client, None, 0)
        assert client.is_connected() is False

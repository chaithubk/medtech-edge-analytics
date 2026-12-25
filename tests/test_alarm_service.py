"""Alarm service: publishing, restart, stale vitals and acknowledgement over MQTT."""

import json
from unittest.mock import MagicMock

import pytest

from src.alarms import contract, service
from src.alarms.engine import AlarmEngine
from src.alarms.rules import load_rules
from src.utils.config import Config
from src.utils.contract_pin import PINNED_CONTRACT_VERSION as PIN

T0_S = 1_712_973_600.0


class Rig:
    """An alarm service with a fake broker connection and a fake clock."""

    def __init__(self, monkeypatch, degraded=False):
        self.now = T0_S
        self.mqtt = MagicMock()
        monkeypatch.setattr(service.time, "time", lambda: self.now)
        monkeypatch.setattr(service.time, "monotonic", lambda: self.now)
        limits, technical = load_rules()
        self.service = service.AlarmService(
            AlarmEngine(limits, technical, PIN), self.mqtt, stale_after_s=25, degraded=degraded
        )

    def start(self):
        """Connect to a broker that retains no alarm state."""
        self.service.on_connected()
        self.advance(2)
        self.mqtt.publish.reset_mock()
        return self

    def advance(self, seconds):
        self.now += seconds
        self.service.tick()

    def vital(self, age_s=0.0, **values):
        timestamp = int((self.now - age_s) * 1000)
        self.service.on_vital({"patient_id": "p1", "timestamp": timestamp, "hr": 80, **values})

    def published(self, topic):
        return [
            json.loads(c.args[1]) for c in self.mqtt.publish.call_args_list if c.args[0] == topic
        ]

    def events(self):
        found = self.published(Config.MQTT_TOPIC_ALARM_EVENTS)
        return [(e["event"], e["condition"]) for e in found]

    def states(self):
        return self.published(Config.MQTT_TOPIC_ALARM_STATE)

    def raise_hr_high(self):
        for _ in range(2):
            self.advance(10)
            self.vital(hr=130)
        return next(a for a in self.states()[-1]["alarms"] if a["condition"] == "HR_HIGH")

    def ack(self, alarm, **changes):
        request = {
            "version": PIN,
            "ack_id": "k1",
            "alarm_id": alarm["alarm_id"],
            "patient_id": alarm["patient_id"],
            "actor_id": "user-01",
            "timestamp_ms": int(self.now * 1000),
            **changes,
        }
        self.service.on_ack(json.dumps(request))


@pytest.fixture(autouse=True)
def _schemas():
    contract.load()


@pytest.fixture
def rig(monkeypatch):
    return Rig(monkeypatch).start()


def test_change_publishes_the_event_and_a_retained_snapshot(rig):
    alarm = rig.raise_hr_high()
    assert rig.events() == [("RAISED", "HR_HIGH")]
    assert alarm["state"] == "ACTIVE_UNACKED"
    for call in rig.mqtt.publish.call_args_list:
        is_state = call.args[0] == Config.MQTT_TOPIC_ALARM_STATE
        assert call.kwargs.get("retain", False) is is_state


def test_heartbeat_repeats_the_snapshot_every_five_seconds(rig):
    rig.advance(4.9)
    assert rig.states() == []
    rig.advance(0.1)
    rig.advance(0.1)
    assert [s["alarms"] for s in rig.states()] == [[]]


def test_nothing_is_published_before_the_restore_wait_ends(monkeypatch):
    rig = Rig(monkeypatch, degraded=True)
    rig.advance(60)
    rig.service.on_connected()
    rig.vital(hr=130)
    rig.service.on_vital_rejected()
    rig.service.on_risk_score(99, {"patient_id": "p1", "timestamp": int(rig.now * 1000)})
    rig.advance(1.9)
    rig.mqtt.publish.assert_not_called()
    rig.advance(0.1)
    assert rig.events() == [("RAISED", "ANALYTICS_DEGRADED")]


def test_restore_wait_starts_again_after_a_dropped_connection(monkeypatch):
    rig = Rig(monkeypatch)
    rig.service.on_connected()
    rig.mqtt.is_connected.return_value = False
    rig.advance(10)
    rig.mqtt.is_connected.return_value = True
    rig.service.on_connected()
    rig.advance(1)
    rig.mqtt.publish.assert_not_called()


def test_restart_restores_the_retained_alarm(monkeypatch, rig):
    alarm = rig.raise_hr_high()
    retained = json.dumps(rig.states()[-1])

    after = Rig(monkeypatch)
    after.service.on_connected()
    after.service.on_retained_state(retained)
    assert after.states()[0]["alarms"] == [alarm]
    assert after.events() == []


def test_own_snapshot_is_not_restored_again(rig):
    rig.raise_hr_high()
    old = json.dumps({**rig.states()[-1], "alarms": []})
    rig.service.on_retained_state(old)
    rig.service.on_connected()
    assert [a["condition"] for a in rig.states()[-1]["alarms"]] == ["HR_HIGH"]


@pytest.mark.parametrize("payload", ["", "[]", "{}", '{"version": "3.1.0"}'])
def test_unusable_retained_state_starts_empty(monkeypatch, payload):
    rig = Rig(monkeypatch)
    rig.service.on_connected()
    rig.service.on_retained_state(payload)
    assert rig.states()[-1]["alarms"] == []


def test_redelivered_sample_does_not_count_twice(rig):
    for _ in range(3):
        rig.vital(hr=130)
    assert rig.events() == []


def test_vitals_go_stale_and_recover(rig):
    rig.vital()
    rig.advance(24.9)
    assert rig.events() == []
    rig.advance(0.1)
    assert rig.events() == [("RAISED", "VITALS_STALE")]
    rig.vital(age_s=26)  # an old retained sample is not a recovery
    assert len(rig.events()) == 1
    rig.vital()
    assert rig.events()[1:] == [("CLEARED", "VITALS_STALE"), ("ENDED", "VITALS_STALE")]


def test_three_rejected_messages_in_a_row_raise_an_alarm(rig):
    rig.service.on_vital_rejected()
    rig.service.on_vital_rejected()
    rig.vital()
    rig.service.on_vital_rejected()
    rig.service.on_vital_rejected()
    assert rig.events() == []
    rig.service.on_vital_rejected()
    assert rig.events() == [("RAISED", "VITALS_REJECTED")]
    rig.advance(1)
    rig.vital()
    assert rig.events()[-1] == ("ENDED", "VITALS_REJECTED")


def test_high_risk_score_raises_an_alarm(rig):
    for _ in range(2):
        rig.advance(10)
        vital = {"patient_id": "p1", "timestamp": int(rig.now * 1000)}
        rig.service.on_risk_score(71, vital)
    assert ("RAISED", "SEPSIS_RISK_HIGH") in rig.events()


def test_degraded_model_raises_and_ends(rig):
    rig.service.set_degraded(True)
    rig.service.set_degraded(True)
    rig.service.set_degraded(False)
    assert [e for e, _ in rig.events()] == ["RAISED", "CLEARED", "ENDED"]


def test_acknowledgement_is_processed_once(rig):
    alarm = rig.raise_hr_high()
    rig.ack(alarm)
    rig.ack(alarm)
    assert rig.events()[1:] == [("ACKNOWLEDGED", "HR_HIGH")]
    assert rig.states()[-1]["alarms"][0]["state"] == "ACTIVE_ACKED"


@pytest.mark.parametrize("changes", [{"version": "2.0.0"}, {"actor_id": ""}, {"extra": 1}])
def test_invalid_acknowledgement_is_ignored(rig, changes):
    alarm = rig.raise_hr_high()
    rig.ack(alarm, **changes)
    rig.service.on_ack("not json")
    assert rig.events() == [("RAISED", "HR_HIGH")]


def test_acknowledgement_before_restore_is_ignored(monkeypatch):
    rig = Rig(monkeypatch)
    rig.ack({"alarm_id": "a", "patient_id": "p1"})
    rig.mqtt.publish.assert_not_called()


def test_payload_that_violates_the_contract_is_not_published(rig, monkeypatch):
    monkeypatch.setattr(rig.service._engine, "_version", "bad")
    rig.advance(5)
    rig.mqtt.publish.assert_not_called()


def test_unusable_schema_is_refused(monkeypatch, tmp_path):
    path = tmp_path / "schema.json"
    path.write_text("not json")
    monkeypatch.setattr(contract, "_resolve_contract_file", lambda _: path)
    with pytest.raises(ValueError):
        contract.load()

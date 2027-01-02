"""Tests for the service entry point: status publishing and fail-safe suppression."""

import json
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from src.__main__ import _SCENARIOS
from src.mqtt import mqtt_payload
from src.utils.config import Config
from src.utils.contract_pin import PINNED_CONTRACT_VERSION as PIN
from src.utils.schema_loader import resolve_schema_path

_SCHEMA_ENV = "MEDTECH_VITALS_SCHEMA"
_STOPPED = {"hr": 0, "respiratory_rate": 0, "o2_sat": 0, "bp_sys": 0, "bp_dia": 0}


@pytest.fixture
def run_main(monkeypatch):
    """Run main() in scenario mode until the first score is due; return the MQTT mock."""
    monkeypatch.setattr(sys, "argv", ["medtech-edge-analytics", "--scenario", "sepsis"])
    monkeypatch.setattr(Config, "VITAL_INTERVAL_S", 0)

    def _run(
        model_loaded: bool, scorer=None, connect_ok: bool = True, before_loop=None, model_error=None
    ):
        mqtt = MagicMock()

        def connect():
            if before_loop is not None:
                before_loop(mqtt)
            return connect_ok

        mqtt.connect.side_effect = connect
        mqtt.publish.return_value = True
        model = MagicMock()
        model.load.return_value = model_loaded
        model.load.side_effect = model_error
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
            stop.is_set.side_effect = [False] * 5 + [True]  # samples the median filter needs
            if scorer is not None:
                with patches[5]:
                    from src.__main__ import main

                    main()
            else:
                from src.__main__ import main

                main()
        return mqtt

    return _run


def _ok_scorer():
    scorer = MagicMock(degraded=False)
    scorer.score.return_value = {
        "risk_score": 72.0,
        "risk_level": "HIGH",
        "confidence": 0.9,
        "model_latency_ms": 3.2,
        "timestamp_ms": 1712973600000,
        "features_used": 20,
    }
    return scorer


def _fire_on_connected_twice(mqtt):
    callback = mqtt.on_connected.call_args.args[0]
    callback()
    callback()


def _published(mqtt, topic):
    return [c.args[1] for c in mqtt.publish.call_args_list if c.args[0] == topic]


def test_degraded_model_suppresses_prediction_and_reports_status(run_main):
    mqtt = run_main(model_loaded=False)

    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []
    status = [json.loads(p) for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert [s["status"] for s in status] == ["degraded"]
    assert all(s["version"] == PIN for s in status)
    mqtt.disconnect.assert_called_once()


def test_healthy_scorer_publishes_prediction_with_traceability(run_main):
    mqtt = run_main(model_loaded=True, scorer=_ok_scorer())

    status = [json.loads(p)["status"] for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert status == ["ok", "degraded"]  # degraded is the final status on shutdown
    predictions = [json.loads(p) for p in _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS)]
    assert len(predictions) == 1
    assert predictions[0]["risk_score"] == 72.0
    assert predictions[0]["patient_id"] == "demo-sepsis-001"
    assert predictions[0]["vitals_version"] == PIN
    assert predictions[0]["version"] == PIN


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

    scorer.score.assert_called_once()
    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []
    status = [json.loads(p)["status"] for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert status == ["degraded"]
    scorer.score.assert_called_once()


def _status_calls(mqtt):
    return [c for c in mqtt.publish.call_args_list if c.args[0] == Config.MQTT_TOPIC_STATUS]


def test_status_is_retained_and_final_status_is_flushed(run_main):
    mqtt = run_main(model_loaded=True, scorer=_ok_scorer())
    calls = _status_calls(mqtt)
    assert calls and all(c.kwargs["retain"] is True for c in calls)
    assert calls[-1].kwargs["wait_s"] > 0
    names = [c[0] for c in mqtt.mock_calls]
    assert names.index("disconnect") > max(i for i, n in enumerate(names) if n == "publish")


def test_last_will_is_a_contract_valid_degraded_status_set_before_connect(run_main):
    mqtt = run_main(model_loaded=True, scorer=_ok_scorer())
    topic, payload = mqtt.set_last_will.call_args.args
    assert topic == Config.MQTT_TOPIC_STATUS
    assert json.loads(payload)["status"] == "degraded"
    names = [c[0] for c in mqtt.mock_calls]
    assert names.index("set_last_will") < names.index("connect")


@pytest.mark.parametrize("model_loaded,expected", [(True, "ok"), (False, "degraded")])
def test_status_is_published_on_every_connect(run_main, model_loaded, expected):
    mqtt = run_main(model_loaded=model_loaded, before_loop=_fire_on_connected_twice)
    statuses = [json.loads(c.args[1])["status"] for c in _status_calls(mqtt)]
    assert statuses[:2] == [expected, expected]


def test_status_that_failed_to_publish_is_sent_on_connect(run_main):
    """A model failure while the broker is away must not be reported as ok later."""

    def fail_then_connect(mqtt):
        mqtt.publish.return_value = False
        for ts in range(5):
            vital = {**_SCENARIOS["healthy"], "timestamp": ts}
            mqtt.subscribe.call_args.args[1](json.dumps(vital))
        mqtt.publish.return_value = True
        mqtt.publish.reset_mock()
        mqtt.on_connected.call_args.args[0]()

    scorer = MagicMock(degraded=True)
    mqtt = run_main(model_loaded=True, scorer=scorer, before_loop=fail_then_connect)
    assert json.loads(_status_calls(mqtt)[0].args[1])["status"] == "degraded"


def test_invalid_broker_settings_are_fatal(run_main):
    with pytest.raises(SystemExit) as exc:
        run_main(model_loaded=True, connect_ok=False)
    assert exc.value.code == 1


def test_main_loop_feeds_the_systemd_watchdog(run_main):
    with patch("src.__main__.sd_notify") as notify:
        run_main(model_loaded=True, scorer=_ok_scorer())
    notify.ready.assert_called_once_with()
    notify.watchdog.assert_called()


def test_unusable_vitals_schema_is_fatal(run_main, monkeypatch, tmp_path):
    schema_file = tmp_path / "vitals.schema.json"
    schema_file.write_text("not json")
    monkeypatch.setenv(_SCHEMA_ENV, str(schema_file))
    with pytest.raises(SystemExit) as exc:
        run_main(model_loaded=True)
    assert exc.value.code == 1


def test_processing_error_is_contained(run_main):
    scorer = MagicMock()
    scorer.score.side_effect = RuntimeError("boom")

    mqtt = run_main(model_loaded=True, scorer=scorer)

    scorer.score.assert_called_once()
    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []


def test_no_score_before_the_median_filter_is_full(run_main):
    def deliver_four(mqtt):
        for ts in range(4):
            vital = {**_SCENARIOS["critical"], "timestamp": ts}
            mqtt.subscribe.call_args.args[1](json.dumps(vital))
        assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []

    scorer = _ok_scorer()
    run_main(model_loaded=True, scorer=scorer, before_loop=deliver_four)
    scorer.score.assert_called_once()


@pytest.mark.parametrize("content", ["{}", "not json"])
def test_unusable_alarm_rules_are_fatal(run_main, monkeypatch, tmp_path, content):
    path = tmp_path / "rules.json"
    path.write_text(content)
    monkeypatch.setattr(Config, "ALARM_RULES_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        run_main(model_loaded=True)
    assert exc.value.code == 1


def _start_alarms(mqtt):
    """Deliver an empty retained snapshot, which is what makes the alarm service ready."""
    empty = {
        "version": PIN,
        "writer_session_id": "before",
        "sequence": 0,
        "timestamp_ms": 1,
        "alarms": [],
    }
    handlers = {c.args[0]: c.args[1] for c in mqtt.subscribe.call_args_list}
    handlers[Config.MQTT_TOPIC_ALARM_STATE](json.dumps(empty))
    return handlers


def _alarm_events(mqtt):
    events = [json.loads(p) for p in _published(mqtt, Config.MQTT_TOPIC_ALARM_EVENTS)]
    return [(e["event"], e["condition"]) for e in events]


@pytest.fixture
def zero_allowed(monkeypatch, tmp_path):
    """The vitals schema with 0 as the lowest vital sign, as in contract 3.2.0."""
    schema = json.loads(resolve_schema_path().read_text(encoding="utf-8"))
    for field in _STOPPED:
        schema["properties"][field]["minimum"] = 0
    path = tmp_path / "vitals.schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")
    monkeypatch.setenv(_SCHEMA_ENV, str(path))
    yield
    monkeypatch.undo()
    mqtt_payload.load_schema()


def test_a_stopped_heart_raises_high_alarms_and_no_risk_score(run_main, zero_allowed):
    """Two samples are enough for the alarms. The score is withdrawn, never reported as low."""

    def arrest(mqtt):
        vitals = _start_alarms(mqtt)[Config.MQTT_TOPIC_VITALS]
        now = int(time.time() * 1000)

        def deliver(values, count):
            nonlocal now
            for _ in range(count):
                now += 1
                vitals(json.dumps({**_SCENARIOS["healthy"], "timestamp": now, **values}))

        deliver({}, 5)
        assert len(_published(mqtt, Config.MQTT_TOPIC_PREDICTIONS)) == 1
        deliver(_STOPPED, 2)
        assert _alarm_events(mqtt) == [
            ("RAISED", c) for c in ("HR_LOW", "RR_LOW", "SPO2_LOW", "BP_SYS_LOW")
        ]
        state = json.loads(_published(mqtt, Config.MQTT_TOPIC_ALARM_STATE)[-1])
        assert {a["priority"] for a in state["alarms"]} == {"HIGH"}

        mqtt.publish.reset_mock()
        deliver(_STOPPED, 3)
        assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []
        status = json.loads(_published(mqtt, Config.MQTT_TOPIC_STATUS)[-1])
        assert status["status"] == "degraded"

        deliver({}, 3)
        assert len(_published(mqtt, Config.MQTT_TOPIC_PREDICTIONS)) == 1

    scorer = _ok_scorer()
    scorer.score.return_value.update(risk_score=12.0, risk_level="LOW", confidence=0.12)
    run_main(model_loaded=True, scorer=scorer, before_loop=arrest)


def test_limit_alarms_work_without_a_model(run_main):
    def deliver(mqtt):
        vitals = _start_alarms(mqtt)[Config.MQTT_TOPIC_VITALS]
        now = int(time.time() * 1000)
        for i in range(2):
            vitals(json.dumps({**_SCENARIOS["critical"], "timestamp": now + i}))

    mqtt = run_main(model_loaded=False, before_loop=deliver)
    events = _alarm_events(mqtt)
    assert events[0] == ("RAISED", "ANALYTICS_DEGRADED")
    assert {("RAISED", "SPO2_LOW"), ("RAISED", "BP_SYS_LOW"), ("RAISED", "HR_HIGH")} <= set(events)
    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []


def test_shutdown_is_not_reported_as_a_degraded_model(run_main):
    mqtt = run_main(model_loaded=True, scorer=_ok_scorer(), before_loop=_start_alarms)
    assert "ANALYTICS_DEGRADED" not in [condition for _, condition in _alarm_events(mqtt)]


# ── ADR-004: a risk path failure never stops the limit alarms ──────────────


def _deliver_critical(count):
    """Start the alarms, then send ``count`` fresh critical samples."""

    def deliver(mqtt):
        vitals = _start_alarms(mqtt)[Config.MQTT_TOPIC_VITALS]
        now = int(time.time() * 1000)
        for i in range(count):
            vitals(json.dumps({**_SCENARIOS["critical"], "timestamp": now + i}))

    return deliver


def _assert_limit_alarms_and_degraded(mqtt):
    events = _alarm_events(mqtt)
    assert ("RAISED", "ANALYTICS_DEGRADED") in events
    assert {("RAISED", "HR_HIGH"), ("RAISED", "SPO2_LOW"), ("RAISED", "BP_SYS_LOW")} <= set(events)
    assert _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS) == []


def test_scorer_crash_keeps_limit_alarms(run_main):
    scorer = MagicMock()
    scorer.score.side_effect = RuntimeError("LiteRT invoke failed")

    mqtt = run_main(model_loaded=True, scorer=scorer, before_loop=_deliver_critical(6))

    scorer.score.assert_called()
    _assert_limit_alarms_and_degraded(mqtt)
    status = [json.loads(p)["status"] for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert status == ["degraded"]


def test_missing_prediction_schemas_keep_limit_alarms(run_main, monkeypatch, tmp_path):
    monkeypatch.setenv("MEDTECH_PREDICTIONS_SCHEMA_DIR", str(tmp_path))

    mqtt = run_main(model_loaded=True, scorer=_ok_scorer(), before_loop=_deliver_critical(6))

    _assert_limit_alarms_and_degraded(mqtt)
    # No schema to validate a status against: nothing is sent, and no last will is set.
    assert _published(mqtt, Config.MQTT_TOPIC_STATUS) == []
    mqtt.set_last_will.assert_not_called()


def test_inference_import_failure_keeps_limit_alarms(run_main, monkeypatch):
    error = ImportError("numpy ABI mismatch")
    monkeypatch.setattr("src.__main__._INFERENCE_IMPORT_ERROR", error)

    mqtt = run_main(model_loaded=True, before_loop=_deliver_critical(6))

    _assert_limit_alarms_and_degraded(mqtt)
    status = [json.loads(p)["status"] for p in _published(mqtt, Config.MQTT_TOPIC_STATUS)]
    assert status == ["degraded"]


def test_model_load_exception_keeps_limit_alarms(run_main):
    mqtt = run_main(
        model_loaded=False, model_error=OSError("corrupt model"), before_loop=_deliver_critical(6)
    )
    _assert_limit_alarms_and_degraded(mqtt)


def test_alarm_failure_does_not_stop_the_risk(run_main):
    def break_alarms(mqtt):
        with patch("src.alarms.service.AlarmService.on_vital", side_effect=RuntimeError("boom")):
            for ts in range(5):
                vital = {**_SCENARIOS["healthy"], "timestamp": ts}
                mqtt.subscribe.call_args.args[1](json.dumps(vital))

    mqtt = run_main(model_loaded=True, scorer=_ok_scorer(), before_loop=break_alarms)
    predictions = [json.loads(p) for p in _published(mqtt, Config.MQTT_TOPIC_PREDICTIONS)]
    assert [p["patient_id"] for p in predictions].count("demo-healthy-001") == 1

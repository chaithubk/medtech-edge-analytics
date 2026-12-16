"""Unit tests for MQTTClient with the paho client mocked out."""

from unittest.mock import MagicMock, patch

import paho.mqtt.client as mqtt
import pytest

from src.mqtt import mqtt_client as mc


@pytest.fixture
def paho():
    with patch.object(mc.mqtt, "Client") as cls:
        inst = MagicMock()
        cls.return_value = inst
        yield inst


def _msg(topic, payload=b"{}"):
    m = MagicMock()
    m.topic = topic
    m.payload = payload
    return m


def test_connect_succeeds_when_on_connect_fires(paho):
    client = mc.MQTTClient("broker", 1883)
    paho.connect.side_effect = lambda *a, **k: client._on_connect(paho, None, {}, 0)
    assert client.connect() is True
    assert client.is_connected()


def test_connect_times_out_and_stops_loop(paho, monkeypatch):
    monkeypatch.setattr(mc, "_CONNECT_TIMEOUT_S", 0)
    client = mc.MQTTClient("broker", 1883)
    assert client.connect() is False
    paho.loop_stop.assert_called_once()


def test_connect_exception_returns_false_even_if_loop_stop_fails(paho):
    paho.connect.side_effect = OSError("refused")
    paho.loop_stop.side_effect = RuntimeError("not started")
    assert mc.MQTTClient("broker", 1883).connect() is False


def test_disconnect_paths(paho):
    client = mc.MQTTClient("broker", 1883)
    assert client.disconnect() is True
    paho.disconnect.side_effect = RuntimeError("x")
    assert client.disconnect() is False


def test_subscribe_when_connected(paho):
    client = mc.MQTTClient("broker", 1883)
    client._connected = True
    paho.subscribe.return_value = (mqtt.MQTT_ERR_SUCCESS, 1)
    assert client.subscribe("a/b", print) is True
    paho.subscribe.return_value = (mqtt.MQTT_ERR_NO_CONN, 1)
    assert client.subscribe("a/c", print) is False
    paho.subscribe.side_effect = RuntimeError("x")
    assert client.subscribe("a/d", print) is False


def test_publish_paths(paho):
    client = mc.MQTTClient("broker", 1883)
    paho.publish.return_value = MagicMock(rc=mqtt.MQTT_ERR_SUCCESS)
    assert client.publish("t", "{}") is True
    paho.publish.return_value = MagicMock(rc=mqtt.MQTT_ERR_NO_CONN)
    assert client.publish("t", "{}") is False
    paho.publish.side_effect = RuntimeError("x")
    assert client.publish("t", "{}") is False


def test_process_swallows_loop_errors(paho):
    client = mc.MQTTClient("broker", 1883)
    client.process()
    paho.loop.side_effect = RuntimeError("x")
    client.process()
    assert paho.loop.call_count == 2


def test_on_connect_resubscribes_and_reports_failure(paho):
    client = mc.MQTTClient("broker", 1883)
    client.subscribe("medtech/vitals/latest", print)
    client._on_connect(paho, None, {}, 0)
    paho.subscribe.assert_called_with("medtech/vitals/latest", qos=1)
    client._connected = False
    client._on_connect(paho, None, {}, 5)
    assert not client.is_connected()


def test_on_disconnect_clears_state(paho):
    client = mc.MQTTClient("broker", 1883)
    client._connected = True
    client._on_disconnect(paho, None, 1)
    assert not client.is_connected()
    client._on_disconnect(paho, None, 0)


def test_on_message_dispatch_wildcards_and_errors(paho):
    client = mc.MQTTClient("broker", 1883)
    received = []
    client.subscribe("medtech/#", received.append)
    client._on_message(paho, None, _msg("medtech/vitals/latest", b'{"a":1}'))
    assert received == ['{"a":1}']
    client._on_message(paho, None, _msg("other/topic"))
    client._on_message(paho, None, _msg("medtech/x", b"\xff"))
    assert len(received) == 1

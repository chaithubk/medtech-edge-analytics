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


def test_connect_starts_the_retrying_loop_and_returns(paho):
    client = mc.MQTTClient("broker", 1883)
    assert client.connect() is True
    paho.connect_async.assert_called_once_with("broker", 1883, keepalive=60)
    paho.loop_start.assert_called_once_with()
    paho.loop_stop.assert_not_called()
    assert not client.is_connected()


def test_connect_reports_invalid_settings(paho):
    paho.connect_async.side_effect = ValueError("Invalid host.")
    assert mc.MQTTClient("", 1883).connect() is False


def test_last_will_is_retained(paho):
    mc.MQTTClient("broker", 1883).set_last_will("t/status", "{}")
    paho.will_set.assert_called_once_with("t/status", "{}", qos=1, retain=True)


def test_on_connected_runs_on_every_connect_but_not_on_refusal(paho):
    client = mc.MQTTClient("broker", 1883)
    calls = []
    client.on_connected(lambda: calls.append(client.is_connected()))
    client._on_connect(paho, None, {}, 5)
    assert calls == []
    client._on_connect(paho, None, {}, 0)
    client._on_disconnect(paho, None, 1)
    client._on_connect(paho, None, {}, 0)
    assert calls == [True, True]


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


def test_publish_is_dropped_not_queued_while_disconnected(paho):
    assert mc.MQTTClient("broker", 1883).publish("t", "{}") is False
    paho.publish.assert_not_called()


def test_publish_can_wait_for_the_broker(paho):
    client = mc.MQTTClient("broker", 1883)
    client._connected = True
    info = paho.publish.return_value = MagicMock(rc=mqtt.MQTT_ERR_SUCCESS)
    assert client.publish("t", "{}", retain=True, wait_s=2.0) is True
    paho.publish.assert_called_once_with("t", "{}", qos=1, retain=True)
    info.wait_for_publish.assert_called_once_with(2.0)


def test_publish_paths(paho):
    client = mc.MQTTClient("broker", 1883)
    client._connected = True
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

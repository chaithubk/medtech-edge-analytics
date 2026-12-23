"""The real paho client against a broker that starts after the service."""

import socket
import time

from src.mqtt.mqtt_client import MQTTClient

_CONNACK_OK = b"\x20\x02\x00\x00"
_PACKET_SUBSCRIBE = 8
_PACKET_PUBLISH = 3


def _read_packet(conn):
    """Return (type, flags, body) of one MQTT 3.1.1 packet."""
    first = conn.recv(1)[0]
    length = shift = 0
    while True:
        byte = conn.recv(1)[0]
        length |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            break
    body = b""
    while len(body) < length:
        body += conn.recv(length - len(body))
    return first >> 4, first & 0x0F, body


def test_client_connects_to_a_broker_that_starts_later():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))  # reserves the port; connections are refused until listen()
    client = MQTTClient("127.0.0.1", listener.getsockname()[1], client_id="t")
    client.subscribe("in/topic", print)
    client.set_last_will("out/status", "gone")
    client.on_connected(lambda: client.publish("out/status", "here", retain=True))
    try:
        assert client.connect() is True
        time.sleep(0.3)
        assert not client.is_connected()

        listener.listen(1)
        listener.settimeout(10)
        conn, _ = listener.accept()
        conn.settimeout(5)
        _, _, connect_body = _read_packet(conn)
        assert b"out/status" in connect_body and b"gone" in connect_body
        connect_flags = connect_body[7]
        assert connect_flags & 0x04 and connect_flags & 0x20, "last will must be set and retained"
        conn.sendall(_CONNACK_OK)

        packets = [_read_packet(conn), _read_packet(conn)]
        assert [p[0] for p in packets] == [_PACKET_SUBSCRIBE, _PACKET_PUBLISH]
        assert b"in/topic" in packets[0][2]
        assert packets[1][1] & 0x01, "status must be retained"
        assert b"here" in packets[1][2]
    finally:
        client.disconnect()
        listener.close()

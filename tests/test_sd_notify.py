"""sd_notify sends datagrams to NOTIFY_SOCKET and is a no-op without it."""

import socket

from src import sd_notify


def test_noop_without_socket(monkeypatch):
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    assert sd_notify.ready() is False
    assert sd_notify.watchdog() is False


def test_sends_datagrams(monkeypatch, tmp_path):
    path = str(tmp_path / "notify.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    server.bind(path)
    monkeypatch.setenv("NOTIFY_SOCKET", path)
    try:
        assert sd_notify.ready() is True
        assert server.recv(64) == b"READY=1"
        assert sd_notify.watchdog() is True
        assert server.recv(64) == b"WATCHDOG=1"
    finally:
        server.close()


def test_unreachable_socket_is_not_fatal(monkeypatch, tmp_path):
    monkeypatch.setenv("NOTIFY_SOCKET", str(tmp_path / "missing.sock"))
    assert sd_notify.watchdog() is False

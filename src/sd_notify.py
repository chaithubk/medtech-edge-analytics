"""Minimal systemd notification client (sd_notify) using only the standard library.

No-op when ``NOTIFY_SOCKET`` is unset, so the service runs unchanged outside systemd.
"""

import os
import socket


def notify(message: str) -> bool:
    """Send ``message`` (e.g. ``READY=1``) to systemd. Returns True if it was sent."""
    path = os.environ.get("NOTIFY_SOCKET")
    if not path:
        return False
    if path.startswith("@"):  # abstract socket namespace
        path = "\0" + path[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.connect(path)
            sock.sendall(message.encode())
        return True
    except OSError:
        return False


def ready() -> bool:
    """Tell systemd start-up has finished (``Type=notify``)."""
    return notify("READY=1")


def watchdog() -> bool:
    """Reset the ``WatchdogSec=`` timer."""
    return notify("WATCHDOG=1")


def stopping() -> bool:
    """Tell systemd the service is shutting down."""
    return notify("STOPPING=1")

"""Connects the alarm engine to MQTT and to the clock.

Educational demo on synthetic data; not for clinical use.
"""

import threading
import time
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.alarms import contract
from src.alarms.engine import AlarmEngine
from src.mqtt.mqtt_client import MQTTClient
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Seconds between full snapshots when nothing changes. Consumers treat silence as a fault.
_HEARTBEAT_S = 5.0
# How long to wait after connecting for the snapshot this service retained before a restart.
_RESTORE_WAIT_S = 2.0
# Rejected vitals in a row before VITALS_REJECTED.
_REJECTED_COUNT = 3


class AlarmService:
    """Feeds the engine and publishes what it returns.

    Nothing is evaluated until the first connection is up and the retained
    snapshot was restored, or was found missing. Otherwise a fresh, empty
    snapshot would erase the alarms from before the restart.

    The lock covers evaluating and publishing together, so snapshots leave in
    the order of their sequence numbers.
    """

    def __init__(
        self, engine: AlarmEngine, mqtt_client: MQTTClient, stale_after_s: float, degraded: bool
    ) -> None:
        """Create the service.

        Args:
            engine: The alarm engine.
            mqtt_client: Used to publish. The caller subscribes the ``on_`` methods.
            stale_after_s: Vitals older than this are stale.
            degraded: Whether the sepsis model is unavailable at startup.
        """
        self._engine = engine
        self._mqtt = mqtt_client
        self._stale_after_s = stale_after_s
        self._degraded = degraded
        self._lock = threading.RLock()
        self._ready = False
        self._connected_at: Optional[float] = None
        self._last_vital_at = 0.0
        self._last_publish_at = 0.0
        self._last_sample: Optional[Tuple[object, object]] = None
        self._rejected = 0
        self._seen_acks: deque = deque(maxlen=32)

    def on_connected(self) -> None:
        """Publish the current state after every connect, once it is known."""
        with self._lock:
            self._connected_at = time.monotonic()
            if self._ready:
                self._publish([], force=True)

    def on_retained_state(self, payload_str: str) -> None:
        """Restore the snapshot retained before a restart. Later ones are our own echo."""
        with self._lock:
            if self._ready:
                return
            try:
                self._engine.restore(contract.parse("state", payload_str))
            except ValueError as exc:
                logger.error("Retained alarm state ignored: %s", exc)
            self._start()

    def on_vital(self, vital: Mapping[str, Any]) -> None:
        """Check one accepted vitals sample against the limits."""
        with self._lock:
            sample = (vital["patient_id"], vital["timestamp"])
            # The broker redelivers the retained sample on every reconnect. Counting it
            # again would turn one bad sample into two in a row.
            if not self._ready or sample == self._last_sample or not self._is_fresh(vital):
                return
            self._last_sample = sample
            self._last_vital_at = time.monotonic()
            self._rejected = 0
            now = _now_ms()
            events = self._engine.set_technical("VITALS_STALE", False, now)
            events += self._engine.set_technical("VITALS_REJECTED", False, now)
            events += self._engine.observe(vital, vital["patient_id"], now)
            self._publish(events)

    def on_vital_rejected(self) -> None:
        """Count a vitals message that failed validation."""
        with self._lock:
            if not self._ready:
                return
            self._rejected += 1
            if self._rejected >= _REJECTED_COUNT:
                self._publish(self._engine.set_technical("VITALS_REJECTED", True, _now_ms()))

    def on_risk_score(self, risk_score: float, vital: Mapping[str, Any]) -> None:
        """Check a published risk score, computed from ``vital``, against its limit."""
        with self._lock:
            if self._ready and self._is_fresh(vital):
                values = {"risk_score": risk_score}
                self._publish(self._engine.observe(values, vital["patient_id"], _now_ms()))

    def set_degraded(self, degraded: bool) -> None:
        """Report whether the sepsis model is unavailable or failing."""
        with self._lock:
            self._degraded = degraded
            if self._ready:
                self._publish(self._engine.set_technical("ANALYTICS_DEGRADED", degraded, _now_ms()))

    def on_ack(self, payload_str: str) -> None:
        """Handle an acknowledgement request. A repeated delivery is processed once."""
        with self._lock:
            if not self._ready:
                logger.warning("Alarm acknowledgement ignored: alarms are not restored yet")
                return
            try:
                request = contract.parse("ack", payload_str)
            except ValueError as exc:
                logger.warning("Alarm acknowledgement ignored: %s", exc)
                return
            if request["ack_id"] in self._seen_acks:
                return
            self._seen_acks.append(request["ack_id"])
            self._publish(self._engine.acknowledge(request, _now_ms()))

    def tick(self) -> None:
        """Raise the stale alarm and publish the heartbeat. Call from the main loop."""
        with self._lock:
            if not self._mqtt.is_connected() or self._connected_at is None:
                return
            now = time.monotonic()
            if not self._ready:
                if now - self._connected_at >= _RESTORE_WAIT_S:
                    self._start()
                return
            if now - self._last_vital_at >= self._stale_after_s:
                self._publish(self._engine.set_technical("VITALS_STALE", True, _now_ms()))
            if now - self._last_publish_at >= _HEARTBEAT_S:
                self._publish([], force=True)

    def _start(self) -> None:
        self._ready = True
        self._last_vital_at = time.monotonic()
        events = self._engine.set_technical("ANALYTICS_DEGRADED", self._degraded, _now_ms())
        self._publish(events, force=True)

    def _is_fresh(self, vital: Mapping[str, Any]) -> bool:
        age_ms = _now_ms() - vital["timestamp"]
        if abs(age_ms) <= self._stale_after_s * 1000:
            return True
        logger.warning("Vitals not checked for alarms: timestamp is %.0f s off", age_ms / 1000)
        return False

    def _publish(self, events: List[Dict[str, Any]], force: bool = False) -> None:
        if not events and not force:
            return
        try:
            for event in events:
                logger.info(
                    "Alarm %s: %s %s", event["event"], event["condition"], event["reason"] or ""
                )
                self._mqtt.publish(Config.MQTT_TOPIC_ALARM_EVENTS, contract.dump("event", event))
            state = contract.dump("state", self._engine.snapshot(_now_ms()))
            self._mqtt.publish(Config.MQTT_TOPIC_ALARM_STATE, state, retain=True)
        except ValueError as exc:
            logger.error("Alarm not published: %s", exc)
        self._last_publish_at = time.monotonic()


def _now_ms() -> int:
    return int(time.time() * 1000)

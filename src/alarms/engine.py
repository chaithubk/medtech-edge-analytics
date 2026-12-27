"""Alarm rule engine: turns values into alarms with a small, fixed set of states.

Educational demo on synthetic data; not for clinical use. The engine does no
I/O. Methods return the events to publish, and ``snapshot`` returns the current
alarms, both shaped like the alarm payloads of the telemetry contract.

States of an alarm:
  ACTIVE_UNACKED   condition present, not acknowledged
  ACTIVE_ACKED     condition present, acknowledged; ACTIVE_UNACKED again if it gets worse
  LATCHED_UNACKED  patient condition gone, shown until acknowledged
An alarm that has ended is removed.
"""

import math
import threading
import uuid
from typing import Dict, List, Mapping, Optional, Tuple

from src.alarms.rules import PRIORITIES, LimitRule
from src.utils.logger import get_logger

logger = get_logger(__name__)

ACTIVE_UNACKED = "ACTIVE_UNACKED"
ACTIVE_ACKED = "ACTIVE_ACKED"
LATCHED_UNACKED = "LATCHED_UNACKED"

# Most alarms one snapshot may hold (contract maxItems).
MAX_SNAPSHOT_ALARMS = 32

Key = Tuple[str, Optional[str]]


class _Counter:
    """Samples in a row past the limit, back inside it, and worse than when acknowledged."""

    def __init__(self) -> None:
        self.breached = 0
        self.recovered = 0
        self.worsened = 0
        self.last_value: Optional[float] = None
        self.acked_value: Optional[float] = None
        self.last_ms: Optional[int] = None


class AlarmEngine:
    """Holds the current alarms. Safe to call from the MQTT and main threads."""

    def __init__(
        self,
        limits: List[LimitRule],
        technical: Mapping[str, str],
        contract_version: str,
        max_gap_s: float = 60,
        ack_max_age_s: float = 30,
    ) -> None:
        """Create an engine with no alarms.

        Args:
            limits: Limit rules from ``load_rules``.
            technical: Technical alarm code to priority, from ``load_rules``.
            contract_version: Written to the ``version`` field of every payload.
            max_gap_s: A longer time between two samples breaks "in a row".
            ack_max_age_s: An acknowledgement older than this is rejected.
        """
        self._limits = limits
        self._technical = dict(technical)
        self._version = contract_version
        self._max_gap_ms = max_gap_s * 1000
        self._ack_max_age_ms = ack_max_age_s * 1000
        self._session = uuid.uuid4().hex
        self._event_seq = 0
        self._state_seq = 0
        self._patient: Optional[str] = None
        self._alarms: Dict[Key, dict] = {}
        self._counters: Dict[str, _Counter] = {}
        self._lock = threading.RLock()

    def observe(self, values: Mapping[str, object], patient_id: str, now_ms: int) -> List[dict]:
        """Apply the limit rules to one sample.

        A signal that is absent or not a finite number is skipped: it neither
        raises nor clears an alarm.
        """
        with self._lock:
            events = self._change_patient(patient_id, now_ms)
            for rule in self._limits:
                value = values.get(rule.signal)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if math.isfinite(value):
                    events += self._apply(rule, float(value), patient_id, now_ms)
            return events

    def set_technical(self, code: str, present: bool, now_ms: int) -> List[dict]:
        """Report whether a technical condition is present. Repeating a report is harmless."""
        with self._lock:
            priority = self._technical[code]
            key = (code, None)
            alarm = self._alarms.get(key)
            if present and alarm is None:
                return [self._raise(key, "technical", priority, now_ms)]
            if not present and alarm is not None:
                return self._clear(key, now_ms)
            return []

    def acknowledge(self, request: Mapping[str, object], now_ms: int) -> List[dict]:
        """Accept or reject one contract-valid acknowledgement request."""
        with self._lock:
            key = next(
                (k for k, a in self._alarms.items() if a["alarm_id"] == request["alarm_id"]), None
            )
            alarm = self._alarms[key] if key is not None else None
            reason = self._reject_reason(alarm, request, now_ms)
            if key is None or alarm is None or reason:
                return [self._event("ACK_REJECTED", alarm, now_ms, request, reason)]
            events = [self._event("ACKNOWLEDGED", alarm, now_ms, request)]
            if alarm["state"] == LATCHED_UNACKED:
                events.append(self._end(key, now_ms))
            else:
                alarm["state"] = ACTIVE_ACKED
                alarm["ack"] = {
                    "ack_id": request["ack_id"],
                    "actor_id": request["actor_id"],
                    "acked_at_ms": now_ms,
                }
                counter = self._counters.get(key[0])
                if counter is not None:
                    counter.acked_value = counter.last_value
                    counter.worsened = 0
            return events

    def snapshot(self, now_ms: int) -> dict:
        """Return every current alarm, most urgent first."""
        with self._lock:
            alarms = sorted(
                self._alarms.values(),
                key=lambda a: (
                    PRIORITIES.index(a["priority"]),
                    a["state"] == ACTIVE_ACKED,
                    a["raised_at_ms"],
                ),
            )
            if len(alarms) > MAX_SNAPSHOT_ALARMS:
                logger.warning(
                    "%d alarms; publishing the %d most urgent", len(alarms), MAX_SNAPSHOT_ALARMS
                )
            payload = {
                "version": self._version,
                "writer_session_id": self._session,
                "sequence": self._state_seq,
                "timestamp_ms": now_ms,
                "alarms": [
                    {**a, "ack": dict(a["ack"]) if a["ack"] else None}
                    for a in alarms[:MAX_SNAPSHOT_ALARMS]
                ],
            }
            self._state_seq += 1
            return payload

    def restore(self, payload: Mapping[str, object]) -> None:
        """Load alarms from a contract-valid snapshot written before a restart.

        Conditions are then checked again by the next samples. An alarm whose
        rule no longer exists could never clear, so it is dropped. The snapshot does
        not hold the value that was acknowledged, so an acknowledged alarm is compared
        with its limit instead. That can alert once too often, but never too late.
        """
        known = {rule.code for rule in self._limits} | set(self._technical)
        with self._lock:
            for alarm in payload["alarms"]:  # type: ignore[attr-defined]
                if alarm["condition"] not in known:
                    logger.warning("Dropping restored alarm %s: no such rule", alarm["condition"])
                    continue
                self._alarms[(alarm["condition"], alarm["patient_id"])] = dict(alarm)
                if alarm["kind"] == "patient" and alarm["state"] != LATCHED_UNACKED:
                    self._patient = alarm["patient_id"]

    def _apply(self, rule: LimitRule, value: float, patient_id: str, now_ms: int) -> List[dict]:
        counter = self._counters.setdefault(rule.code, _Counter())
        if counter.last_ms is not None and abs(now_ms - counter.last_ms) > self._max_gap_ms:
            counter.breached = counter.recovered = counter.worsened = 0
        counter.last_ms = now_ms
        counter.last_value = value
        counter.breached = counter.breached + 1 if rule.breached(value) else 0
        counter.recovered = counter.recovered + 1 if rule.recovered(value) else 0

        key = (rule.code, patient_id)
        alarm = self._alarms.get(key)
        active = alarm is not None and alarm["state"] != LATCHED_UNACKED
        if not active and counter.breached >= rule.raise_count:
            return [self._raise(key, "patient", rule.priority, now_ms)]
        if active and counter.recovered >= rule.clear_count:
            return self._clear(key, now_ms)
        if alarm is not None and alarm["state"] == ACTIVE_ACKED:
            acked_value = rule.limit if counter.acked_value is None else counter.acked_value
            counter.worsened = counter.worsened + 1 if rule.worsened(value, acked_value) else 0
            if counter.worsened >= rule.raise_count:
                return [self._raise(key, "patient", rule.priority, now_ms)]
        return []

    def _change_patient(self, patient_id: str, now_ms: int) -> List[dict]:
        """Close the previous patient's active alarms; never move them to the new patient."""
        previous, self._patient = self._patient, patient_id
        if previous is None or previous == patient_id:
            return []
        self._counters.clear()
        events: List[dict] = []
        for key, alarm in list(self._alarms.items()):
            if alarm["kind"] == "patient" and alarm["state"] != LATCHED_UNACKED:
                events += self._clear(key, now_ms)
        return events

    def _raise(self, key: Key, kind: str, priority: str, now_ms: int) -> dict:
        alarm = self._alarms.get(key)
        if alarm is None:
            alarm = {
                "alarm_id": uuid.uuid4().hex,
                "condition": key[0],
                "kind": kind,
                "priority": priority,
                "state": ACTIVE_UNACKED,
                "patient_id": key[1],
                "raised_at_ms": now_ms,
                "cleared_at_ms": None,
                "ack": None,
            }
            self._alarms[key] = alarm
        else:  # it returned while latched, or got worse while acknowledged: same alarm
            alarm["state"] = ACTIVE_UNACKED
            alarm["cleared_at_ms"] = None
            alarm["ack"] = None
        return self._event("RAISED", alarm, now_ms)

    def _clear(self, key: Key, now_ms: int) -> List[dict]:
        alarm = self._alarms[key]
        events = [self._event("CLEARED", alarm, now_ms)]
        if alarm["kind"] == "technical" or alarm["state"] == ACTIVE_ACKED:
            events.append(self._end(key, now_ms))
        else:
            alarm["state"] = LATCHED_UNACKED
            alarm["cleared_at_ms"] = now_ms
        return events

    def _end(self, key: Key, now_ms: int) -> dict:
        return self._event("ENDED", self._alarms.pop(key), now_ms)

    def _reject_reason(
        self, alarm: Optional[dict], request: Mapping[str, object], now_ms: int
    ) -> Optional[str]:
        if alarm is None:
            return "UNKNOWN_ALARM"
        if request["patient_id"] != alarm["patient_id"]:
            return "PATIENT_MISMATCH"
        if abs(now_ms - int(request["timestamp_ms"])) > self._ack_max_age_ms:  # type: ignore
            return "EXPIRED"
        if alarm["state"] == ACTIVE_ACKED:
            return "ALREADY_ACKED"
        return None

    def _event(
        self,
        name: str,
        alarm: Optional[dict],
        now_ms: int,
        request: Optional[Mapping[str, object]] = None,
        reason: Optional[str] = None,
    ) -> dict:
        source = alarm or {}
        event = {
            "version": self._version,
            "writer_session_id": self._session,
            "sequence": self._event_seq,
            "timestamp_ms": now_ms,
            "event": name,
            "alarm_id": source.get("alarm_id") or (request or {}).get("alarm_id"),
            "condition": source.get("condition"),
            "priority": source.get("priority"),
            "patient_id": source.get("patient_id"),
            "ack_id": request["ack_id"] if request else None,
            "actor_id": request["actor_id"] if request else None,
            "reason": reason,
        }
        self._event_seq += 1
        return event

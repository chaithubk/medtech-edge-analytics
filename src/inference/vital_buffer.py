"""Vital history circular buffer for sepsis detection."""

import statistics
from collections import deque
from typing import List, Optional

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

HISTORY_FIELDS = (
    "hr",
    "bp_sys",
    "bp_dia",
    "o2_sat",
    "temperature",
    "respiratory_rate",
)
# No history for these: how often a blood test is repeated tells what the staff suspect,
# not how the patient is, and a model trained on hospital records picks that up.
LAB_FIELDS = ("wbc", "lactate")
HISTORY_HOURS = (6, 12, 24)
HISTORY_STATS = ("change", "low", "high", "mean")
_HOUR_MS = 3_600_000
_HOURS_KEPT = max(HISTORY_HOURS) + 1  # the current hour and the ones before it

# Order of the model input. sepsis_scorer normalises by these names.
FEATURE_NAMES = (
    *HISTORY_FIELDS,
    *LAB_FIELDS,
    "sirs_qsofa",
    *(f"{f}_{s}_{h}h" for f in HISTORY_FIELDS for h in HISTORY_HOURS for s in HISTORY_STATS),
)


class HourlyHistory:
    """The last reading of each hour of one patient, for up to 24 hours.

    The current hour holds the newest reading. An hour without readings repeats
    the one before it, because the last known value is the best one available.
    """

    def __init__(self) -> None:
        """Start without history."""
        self._hours: deque = deque(maxlen=_HOURS_KEPT)
        self._first_ms: Optional[float] = None
        self._hour = 0

    def clear(self) -> None:
        """Forget everything, for a new patient or a corrected clock."""
        self._hours.clear()
        self._first_ms = None
        self._hour = 0

    def add(self, vital: dict) -> None:
        """Record ``vital`` as the newest reading of its hour."""
        values = [float(vital[field]) for field in HISTORY_FIELDS]
        timestamp = vital.get("timestamp")
        if self._first_ms is None:
            self._first_ms = timestamp
        hour = self._hour
        if timestamp is not None and self._first_ms is not None:
            hour = int((timestamp - self._first_ms) // _HOUR_MS)
        if not self._hours or hour - self._hour >= _HOURS_KEPT:
            self.clear()
            self._first_ms = timestamp
            self._hours.append(values)
            return
        for _ in range(hour - self._hour):
            self._hours.append(self._hours[-1])
        self._hour = max(hour, self._hour)
        self._hours[-1] = values

    def features(self) -> List[float]:
        """Return change, low, high and mean per field and window, in FEATURE_NAMES order."""
        hours = np.array(self._hours)
        windows = [hours[-(h + 1) :] for h in HISTORY_HOURS]
        stats = [(hours[-1] - w[0], w.min(0), w.max(0), w.mean(0)) for w in windows]
        # window, statistic, field -> field, window, statistic
        flat: List[float] = np.array(stats).transpose(2, 0, 1).ravel().tolist()
        return flat


class VitalBuffer:
    """Circular buffer for vital history (360 points = 1 hour @ 10s).

    Accepts v2 vital payloads which include the following additional clinical
    fields over the original schema: ``respiratory_rate``, ``wbc``,
    ``lactate``, ``sirs_score``, ``qsofa_score``.
    """

    REQUIRED_FIELDS = [
        "hr",
        "bp_sys",
        "bp_dia",
        "o2_sat",
        "temperature",
        "respiratory_rate",
        "wbc",
        "lactate",
        "sirs_score",
        "qsofa_score",
    ]

    def __init__(self, size: int = 360, max_gap_s: float = 60) -> None:
        """Initialize circular buffer.

        Args:
            size: Maximum number of vital readings to store.
            max_gap_s: Longest time between two samples of one window. Must
                exceed the publisher interval.
        """
        self._size = size
        self._max_gap_ms = max_gap_s * 1000
        self._buffer: deque = deque(maxlen=size)
        self._history = HourlyHistory()

    def add_vital(self, vital: dict) -> bool:
        """Add a v2 vital reading to the buffer.

        The buffer only ever holds one patient and one continuous run of
        samples. The hourly history also holds one patient, but survives a gap.

        Args:
            vital: Dict containing at minimum the keys in REQUIRED_FIELDS.

        Returns:
            True if the reading was added, False if it was skipped.
        """
        for field in self.REQUIRED_FIELDS:
            if field not in vital:
                logger.warning("Missing field '%s' in vital, skipping", field)
                return False
            try:
                float(vital[field])
            except (TypeError, ValueError):
                logger.warning("Invalid numeric value for '%s': %s, skipping", field, vital[field])
                return False
        if self._buffer and not self._continues_window(vital):
            return False
        self._buffer.append(vital)
        self._history.add(vital)
        return True

    def _continues_window(self, vital: dict) -> bool:
        """Clear the window if ``vital`` starts a new one; return False to drop ``vital``."""
        last = self._buffer[-1]
        if vital.get("patient_id") != last.get("patient_id"):
            logger.info("Patient changed; starting a new scoring window")
            self._buffer.clear()
            self._history.clear()
            return True
        if vital.get("timestamp") is None or last.get("timestamp") is None:
            return True
        elapsed_ms = vital["timestamp"] - last["timestamp"]
        if abs(elapsed_ms) > self._max_gap_ms:
            # A large step back is a clock correction. Dropping it as "old" would
            # reject every later sample until the clock caught up again.
            logger.warning(
                "Gap of %.0f s between samples; starting a new scoring window", elapsed_ms / 1000
            )
            self._buffer.clear()
            if elapsed_ms < 0:
                self._history.clear()  # its hours no longer match the clock
            return True
        if elapsed_ms < 0:
            logger.warning("Out-of-order sample (%.0f s old), skipping", -elapsed_ms / 1000)
            return False
        return True

    def is_full(self) -> bool:
        """Return True if buffer contains the maximum number of points."""
        return len(self._buffer) >= self._size

    def get_stats(self, window_size: int = 60) -> dict:
        """Compute rolling statistics over last window_size points.

        Args:
            window_size: Number of most recent points to include.

        Returns:
            Dict with mean, std, min, max, trend for core vitals plus mean
            values for the new v2 clinical fields (respiratory_rate, lactate,
            sirs_score, qsofa_score).
        """
        history = list(self._buffer)
        window = history[-window_size:] if len(history) >= window_size else history
        if not window:
            return {}

        def _arr(key: str) -> np.ndarray:
            return np.array([v[key] for v in window], dtype=np.float64)

        def _trend(arr: np.ndarray) -> float:
            if len(arr) < 2:
                return 0.0
            coeffs = np.polyfit(np.arange(len(arr)), arr, 1)
            return float(coeffs[0])

        hr = _arr("hr")
        bp_sys = _arr("bp_sys")
        bp_dia = _arr("bp_dia")
        o2 = _arr("o2_sat")
        temp = _arr("temperature")
        rr = _arr("respiratory_rate")
        wbc = _arr("wbc")
        lactate = _arr("lactate")
        sirs = _arr("sirs_score")
        qsofa = _arr("qsofa_score")

        return {
            "hr_mean": float(np.mean(hr)),
            "hr_std": float(np.std(hr)),
            "hr_min": float(np.min(hr)),
            "hr_max": float(np.max(hr)),
            "hr_trend": _trend(hr),
            "bp_sys_mean": float(np.mean(bp_sys)),
            "bp_sys_std": float(np.std(bp_sys)),
            "bp_sys_min": float(np.min(bp_sys)),
            "bp_sys_max": float(np.max(bp_sys)),
            "bp_sys_trend": _trend(bp_sys),
            "bp_dia_mean": float(np.mean(bp_dia)),
            "bp_dia_std": float(np.std(bp_dia)),
            "bp_dia_min": float(np.min(bp_dia)),
            "bp_dia_max": float(np.max(bp_dia)),
            "bp_dia_trend": _trend(bp_dia),
            "o2_mean": float(np.mean(o2)),
            "o2_std": float(np.std(o2)),
            "o2_min": float(np.min(o2)),
            "o2_max": float(np.max(o2)),
            "o2_trend": _trend(o2),
            "temp_mean": float(np.mean(temp)),
            "temp_std": float(np.std(temp)),
            "temp_min": float(np.min(temp)),
            "temp_max": float(np.max(temp)),
            "temp_trend": _trend(temp),
            # v2 clinical fields
            "rr_mean": float(np.mean(rr)),
            "rr_trend": _trend(rr),
            "wbc_mean": float(np.mean(wbc)),
            "lactate_mean": float(np.mean(lactate)),
            "sirs_score_mean": float(np.mean(sirs)),
            "qsofa_score_mean": float(np.mean(qsofa)),
        }

    def get_history(self) -> list:
        """Return all vitals currently in the buffer."""
        return list(self._buffer)

    def median_sample(self) -> dict:
        """Return the newest sample with each numeric field replaced by its median.

        The other fields, such as patient and timestamp, stay those of the newest sample.
        """
        sample = dict(self._buffer[-1])
        for field in self.REQUIRED_FIELDS:
            sample[field] = statistics.median(float(v[field]) for v in self._buffer)
        return sample

    def get_size(self) -> int:
        """Return the maximum capacity of this buffer."""
        return self._size

    def get_all_features(self) -> np.ndarray:
        """Return the model input: the newest reading and the patient's last 24 hours.

        The order is ``FEATURE_NAMES`` and must match the model.

        Returns:
            np.ndarray of shape (1, len(FEATURE_NAMES)) dtype float32.
        """
        if not self._buffer:
            logger.warning("Empty buffer, returning zero features")
            return np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
        newest = self._buffer[-1]
        now = [float(newest[field]) for field in (*HISTORY_FIELDS, *LAB_FIELDS)]
        scores = float(newest["sirs_score"]) + float(newest["qsofa_score"])
        return np.array([[*now, scores, *self._history.features()]], dtype=np.float32)

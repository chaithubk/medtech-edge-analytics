"""Vital history circular buffer for sepsis detection."""

import statistics
from collections import deque
from typing import Dict, List, Tuple

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Values the sepsis model can be used on, inclusive. Narrower than the contract, which also
# accepts 0 so that a cardiac arrest can raise an alarm. The model never saw such a patient.
MODEL_INPUT_RANGES: Dict[str, Tuple[float, float]] = {
    "hr": (20.0, 300.0),
    "bp_sys": (30.0, 300.0),
    "bp_dia": (10.0, 200.0),
    "o2_sat": (30.0, 100.0),
    "temperature": (25.0, 45.0),
    "respiratory_rate": (2.0, 80.0),
    "wbc": (0.1, 500.0),
    "lactate": (0.1, 30.0),
    "creatinine": (0.1, 30.0),
    "sirs_score": (0.0, 4.0),
    "qsofa_score": (0.0, 3.0),
}


def outside_model_range(vital: dict) -> List[str]:
    """Return the fields of ``vital`` that the sepsis model must not be given."""
    return [f for f, (lo, hi) in MODEL_INPUT_RANGES.items() if not lo <= float(vital[f]) <= hi]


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

    def add_vital(self, vital: dict) -> bool:
        """Add a v2 vital reading to the buffer.

        The buffer only ever holds one patient and one continuous run of
        samples, so features never mix patients or bridge an outage.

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
        return True

    def _continues_window(self, vital: dict) -> bool:
        """Clear the window if ``vital`` starts a new one; return False to drop ``vital``."""
        last = self._buffer[-1]
        if vital.get("patient_id") != last.get("patient_id"):
            logger.info("Patient changed; starting a new scoring window")
            self._buffer.clear()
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
        """Return 20-feature vector shaped (1, 20) for LiteRT model input.

        Feature order (CRITICAL - must match model normalization constants):
          0-4:   hr_mean, hr_std, hr_min, hr_max, hr_trend
          5-9:   bp_sys_mean, bp_sys_std, bp_sys_min, bp_sys_max, bp_sys_trend
          10:    bp_dia_mean
          11-13: temp_mean, temp_std, temp_trend
          14:    wbc_mean
          15:    o2_mean
          16:    rr_mean           (respiratory rate — v2 clinical field)
          17:    rr_trend          (respiratory rate dynamics — v2 clinical field)
          18:    lactate_mean      (lactate level — v2 clinical field)
          19:    sirs_qsofa_mean   (mean SIRS + mean qSOFA composite — v2 clinical field)

        Returns:
            np.ndarray of shape (1, 20) dtype float32.
        """
        stats = self.get_stats()
        if not stats:
            logger.warning("Empty buffer, returning zero features")
            return np.zeros((1, 20), dtype=np.float32)

        features = np.array(
            [
                stats["hr_mean"],
                stats["hr_std"],
                stats["hr_min"],
                stats["hr_max"],
                stats["hr_trend"],
                stats["bp_sys_mean"],
                stats["bp_sys_std"],
                stats["bp_sys_min"],
                stats["bp_sys_max"],
                stats["bp_sys_trend"],
                stats["bp_dia_mean"],
                stats["temp_mean"],
                stats["temp_std"],
                stats["temp_trend"],
                stats["wbc_mean"],
                stats["o2_mean"],
                stats["rr_mean"],
                stats["rr_trend"],
                stats["lactate_mean"],
                stats["sirs_score_mean"] + stats["qsofa_score_mean"],  # composite 0-7
            ],
            dtype=np.float32,
        ).reshape(1, 20)
        return features

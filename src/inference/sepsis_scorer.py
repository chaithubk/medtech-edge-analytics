"""Sepsis risk scoring using a LiteRT model and engineered features."""

import time
from typing import TYPE_CHECKING, Tuple

import numpy as np

from src.inference.vital_buffer import FEATURE_NAMES
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.inference.tflite_model import TFLiteModel
    from src.inference.vital_buffer import VitalBuffer

logger = get_logger(__name__)

# Mean, spread and spread of the change over some hours, per field. Rounded figures of the
# training patients. They only put the model inputs on one scale; they are not clinical
# reference values.
_FIELD_SCALE = {
    "hr": (85.0, 17.0, 12.0),
    "bp_sys": (120.0, 21.0, 17.0),
    "bp_dia": (66.0, 13.0, 8.0),
    "o2_sat": (97.0, 3.0, 2.8),
    "temperature": (37.0, 0.7, 0.7),
    "respiratory_rate": (19.0, 5.0, 5.0),
    "wbc": (11.0, 6.0, 0.0),  # a blood test has no history, so no change either
    "lactate": (1.6, 1.0, 0.0),
}
_SCORES_SCALE = (1.5, 1.3)  # SIRS + qSOFA points
# One extreme input must not stretch the int8 range of all the others.
_NORM_LIMIT = 4.0


def _scale(feature: str) -> Tuple[float, float]:
    """Return the mean and spread that normalise ``feature``."""
    if feature == "sirs_qsofa":
        return _SCORES_SCALE
    field = next(f for f in _FIELD_SCALE if feature == f or feature.startswith(f"{f}_"))
    mean, spread, change_spread = _FIELD_SCALE[field]
    return (0.0, change_spread) if "_change_" in feature else (mean, spread)


_NORM_MEANS, _NORM_STDS = np.array([_scale(f) for f in FEATURE_NAMES], dtype=np.float32).T


def _classify_risk(risk_score: float) -> str:
    """Classify risk level from percentage score.

    The 30/70 cut-offs are illustrative demo thresholds. They are not clinically
    validated and are not derived from any published guideline.

    Args:
        risk_score: Float 0-100.

    Returns:
        'LOW', 'MODERATE', or 'HIGH'.
    """
    if risk_score < 30.0:
        return "LOW"
    if risk_score <= 70.0:
        return "MODERATE"
    return "HIGH"


class SepsisScorer:
    """Sepsis risk scoring using engineered features and LiteRT inference."""

    def __init__(self, model: "TFLiteModel") -> None:
        """Initialize scorer with a loaded TFLiteModel.

        Args:
            model: A TFLiteModel instance (may or may not be loaded).
        """
        self._model = model
        self.degraded = False

    def score(self, vital_buffer: "VitalBuffer") -> dict:
        """Run the full inference pipeline and return a risk assessment.

        Args:
            vital_buffer: VitalBuffer with recent vital history.

        Returns:
            Dict with keys: risk_score, risk_level, confidence, timestamp_ms,
            features_used, model_latency_ms.
        """
        self.degraded = True
        if not self._model.is_loaded():
            logger.error("Model not loaded, returning default risk (degraded)")
            return self._default_result()

        if not vital_buffer.get_history():
            logger.warning("Vital buffer is empty, returning default risk")
            return self._default_result()

        if not vital_buffer.is_full():
            logger.warning(
                "Buffer not full (%d/%d), scoring with available data",
                len(vital_buffer.get_history()),
                vital_buffer.get_size(),
            )

        try:
            features = vital_buffer.get_all_features()
            normalized = self._normalize(features)

            start = time.time()
            raw_score = self._model.infer(normalized)
            latency_ms = (time.time() - start) * 1000

            risk_score = float(raw_score) * 100.0
            risk_level = _classify_risk(risk_score)
            self.degraded = False

            return {
                "risk_score": round(risk_score, 2),
                "risk_level": risk_level,
                "confidence": round(float(raw_score), 4),
                "timestamp_ms": int(time.time() * 1000),
                "features_used": len(FEATURE_NAMES),
                "model_latency_ms": round(latency_ms, 2),
            }
        except Exception as exc:
            logger.error("Scoring failed: %s", exc)
            return self._default_result()

    @staticmethod
    def _normalize(features: np.ndarray) -> np.ndarray:
        """Normalize features using pre-computed statistics.

        Args:
            features: np.ndarray of shape (n, len(FEATURE_NAMES)).

        Returns:
            Normalized np.ndarray of the same shape, limited to +/- _NORM_LIMIT.
        """
        scaled: np.ndarray = np.clip(
            (features - _NORM_MEANS) / _NORM_STDS, -_NORM_LIMIT, _NORM_LIMIT
        )
        return scaled

    @staticmethod
    def _default_result() -> dict:
        """Return a default moderate-risk result when scoring fails."""
        return {
            "risk_score": 50.0,
            "risk_level": "MODERATE",
            "confidence": 0.5,
            "timestamp_ms": int(time.time() * 1000),
            "features_used": len(FEATURE_NAMES),
            "model_latency_ms": 0.0,
        }

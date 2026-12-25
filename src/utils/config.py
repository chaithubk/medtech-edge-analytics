"""Configuration management."""

import os
from typing import Mapping, Optional, Tuple


def mqtt_credentials(env: Optional[Mapping[str, str]] = None) -> Optional[Tuple[str, str]]:
    """Broker credentials from the environment, or None for an anonymous connection.

    MQTT_USERNAME selects the account. The password is read from the file named by
    MQTT_PASSWORD_FILE (systemd LoadCredential), else MQTT_PASSWORD, so no secret is
    baked into an image or a repo.
    """
    env = os.environ if env is None else env
    user = env.get("MQTT_USERNAME", "")
    if not user:
        return None
    path = env.get("MQTT_PASSWORD_FILE", "")
    if path:
        with open(path, encoding="utf-8") as fh:
            return user, fh.read().strip()
    return user, env.get("MQTT_PASSWORD", "")


class Config:
    """Configuration constants from environment variables."""

    # MQTT
    MQTT_BROKER: str = os.getenv("MQTT_BROKER", "localhost")
    MQTT_PORT: int = int(os.getenv("MQTT_PORT", "1883"))
    MQTT_TOPIC_VITALS: str = os.getenv("MQTT_TOPIC_VITALS", "medtech/vitals/latest")
    MQTT_TOPIC_PREDICTIONS: str = os.getenv("MQTT_TOPIC_PREDICTIONS", "medtech/predictions/sepsis")
    # Retained model health status; single writer = edge-analytics.
    MQTT_TOPIC_STATUS: str = os.getenv("MQTT_TOPIC_STATUS", "medtech/predictions/status")
    # Alarms: edge writes state (retained) and events, and reads acknowledgements.
    MQTT_TOPIC_ALARM_STATE: str = os.getenv("MQTT_TOPIC_ALARM_STATE", "medtech/alarms/state")
    MQTT_TOPIC_ALARM_EVENTS: str = os.getenv("MQTT_TOPIC_ALARM_EVENTS", "medtech/alarms/events")
    MQTT_TOPIC_ALARM_ACK: str = os.getenv("MQTT_TOPIC_ALARM_ACK", "medtech/alarms/ack")
    MQTT_QOS: int = int(os.getenv("MQTT_QOS", "1"))

    # Contract schema
    MEDTECH_VITALS_SCHEMA: str = os.getenv(
        "MEDTECH_VITALS_SCHEMA", "/usr/share/medtech/contracts/vitals/vitals.schema.json"
    )

    # Model & Inference
    MODEL_PATH: str = os.getenv("MODEL_PATH", "models/imx8-compatible-sepsis.tflite")
    INFERENCE_TIMEOUT_MS: int = int(os.getenv("INFERENCE_TIMEOUT_MS", "100"))

    # Vital Buffer
    BUFFER_SIZE: int = int(os.getenv("BUFFER_SIZE", "360"))  # 1 hour @ 10s
    # Longest gap between samples in one scoring window; must exceed the publisher interval.
    MAX_VITAL_GAP_S: int = int(os.getenv("MAX_VITAL_GAP_S", "60"))
    VITAL_INTERVAL_S: int = int(os.getenv("VITAL_INTERVAL_S", "10"))

    # Alarms
    ALARM_RULES_PATH: str = os.getenv("ALARM_RULES_PATH", "")  # empty: src/alarms/rules.json
    # Vitals older than this are stale. Must exceed twice the publisher interval.
    VITALS_STALE_AFTER_S: int = int(os.getenv("VITALS_STALE_AFTER_S", "25"))

    # Scoring (illustrative demo value; not clinically validated)
    SEPSIS_THRESHOLD: float = float(os.getenv("SEPSIS_THRESHOLD", "0.5"))

    # Logging
    LOG_LEVEL: str = os.getenv("LOGLEVEL", "INFO")
    LOG_FORMAT: str = "[%(asctime)s] [%(levelname)s] %(message)s"

    @classmethod
    def validate(cls) -> None:
        """Validate configuration."""
        assert cls.MQTT_PORT > 0, "MQTT_PORT must be > 0"
        assert cls.BUFFER_SIZE > 0, "BUFFER_SIZE must be > 0"
        assert cls.MAX_VITAL_GAP_S > 0, "MAX_VITAL_GAP_S must be > 0"
        assert cls.VITALS_STALE_AFTER_S > 0, "VITALS_STALE_AFTER_S must be > 0"
        assert 0 <= cls.SEPSIS_THRESHOLD <= 1, "SEPSIS_THRESHOLD must be 0-1"

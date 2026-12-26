"""Entry point for edge analytics application."""

import argparse
import json
import signal
import sys
import threading
import time
from typing import Optional

from src import sd_notify
from src.alarms import contract as alarm_contract
from src.alarms.engine import AlarmEngine
from src.alarms.rules import DEFAULT_RULES_PATH, load_rules
from src.alarms.service import AlarmService
from src.inference.sepsis_scorer import SepsisScorer
from src.inference.tflite_model import TFLiteModel
from src.inference.vital_buffer import VitalBuffer, outside_model_range
from src.mqtt import mqtt_payload, prediction_contract
from src.mqtt.mqtt_client import MQTTClient
from src.utils.config import Config
from src.utils.contract_pin import PINNED_CONTRACT_VERSION
from src.utils.logger import setup_logger

# Scenario vital presets; "version" follows the pinned contract so a pin bump cannot strand them
# Seconds between systemd watchdog heartbeats (unit WatchdogSec must be several times this).
_WATCHDOG_BEAT_S = 5.0
# Longest shutdown wait for the broker to acknowledge the final status.
_FINAL_STATUS_WAIT_S = 2.0
# Samples in the median filter ahead of the model. One or two bad samples in five are ignored.
_FILTER_SAMPLES = 5

_SCENARIOS = {
    "healthy": {
        "version": PINNED_CONTRACT_VERSION,
        "patient_id": "demo-healthy-001",
        "scenario": "healthy",
        "scenario_stage": "healthy",
        "hr": 80.0,
        "bp_sys": 120.0,
        "bp_dia": 80.0,
        "o2_sat": 97.0,
        "temperature": 37.0,
        "respiratory_rate": 16.0,
        "wbc": 7.5,
        "lactate": 0.8,
        "creatinine": 0.9,
        "altered_mentation": False,
        "sirs_score": 0,
        "qsofa_score": 0,
        "sepsis_stage": "none",
        "sepsis_onset_ts": None,
        "quality": "good",
        "source": "simulator",
    },
    "sepsis": {
        "version": PINNED_CONTRACT_VERSION,
        "patient_id": "demo-sepsis-001",
        "scenario": "sepsis",
        "scenario_stage": "sepsis_onset",
        "hr": 125.0,
        "bp_sys": 95.0,
        "bp_dia": 55.0,
        "o2_sat": 88.0,
        "temperature": 39.5,
        "respiratory_rate": 26.0,
        "wbc": 14.5,
        "lactate": 3.2,
        "creatinine": 2.2,
        "altered_mentation": True,
        "sirs_score": 3,
        "qsofa_score": 2,
        "sepsis_stage": "sepsis",
        "sepsis_onset_ts": None,
        "quality": "degraded",
        "source": "simulator",
    },
    "critical": {
        "version": PINNED_CONTRACT_VERSION,
        "patient_id": "demo-critical-001",
        "scenario": "critical",
        "scenario_stage": "septic_shock",
        "hr": 140.0,
        "bp_sys": 80.0,
        "bp_dia": 40.0,
        "o2_sat": 75.0,
        "temperature": 40.5,
        "respiratory_rate": 34.0,
        "wbc": 18.0,
        "lactate": 5.5,
        "creatinine": 4.1,
        "altered_mentation": True,
        "sirs_score": 4,
        "qsofa_score": 3,
        "sepsis_stage": "septic_shock",
        "sepsis_onset_ts": None,
        "quality": "poor",
        "source": "simulator",
    },
}

_stop_event = threading.Event()


def _signal_handler(sig, frame):
    _stop_event.set()


def main():
    """Main entry point for edge analytics."""
    parser = argparse.ArgumentParser(description="MedTech Edge Analytics - Sepsis Detection")
    parser.add_argument(
        "--scenario",
        choices=["healthy", "sepsis", "critical"],
        help="Generate synthetic vitals for this scenario (no MQTT broker required)",
    )
    parser.add_argument(
        "--model-path",
        default=Config.MODEL_PATH,
        help="Path to the LiteRT (.tflite) model",
    )
    parser.add_argument(
        "--mqtt-broker",
        default=Config.MQTT_BROKER,
        help="MQTT broker host",
    )
    parser.add_argument(
        "--mqtt-port",
        type=int,
        default=Config.MQTT_PORT,
        help="MQTT broker port",
    )
    parser.add_argument(
        "--loglevel",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=Config.LOG_LEVEL,
        help="Logging level",
    )

    args = parser.parse_args()

    logger = setup_logger("medtech.analytics", args.loglevel)
    logger.info("MedTech Edge Analytics - Stage 1")
    logger.info("Scenario: %s", args.scenario)
    logger.info("Model path: %s", args.model_path)

    # Resolve vitals contract schema — hard-fail if missing/unreadable.
    # The system is not backward-compatible; running without a schema is not
    # a defined state.
    try:
        schema_path = mqtt_payload.load_schema()
        logger.info("Vitals contract schema loaded from: %s", schema_path)
    except (OSError, ValueError) as exc:
        logger.error("FATAL: %s", exc)
        sys.exit(1)

    # Outbound payloads are validated against the pinned prediction contract.
    try:
        prediction_dir = prediction_contract.load()
        logger.info("Prediction contract schemas loaded from: %s", prediction_dir)
    except FileNotFoundError as exc:
        logger.error("FATAL: %s", exc)
        sys.exit(1)

    # Alarms need their schemas and a complete rule set.
    try:
        alarm_contract.load()
        limits, technical = load_rules(Config.ALARM_RULES_PATH or DEFAULT_RULES_PATH)
    except (OSError, ValueError) as exc:
        logger.error("FATAL: %s", exc)
        sys.exit(1)

    # Load LiteRT model
    model = TFLiteModel(args.model_path)
    if not model.load():
        logger.warning(
            "Failed to load model from %s - running in degraded mode "
            "(predictions will be neutral 50%%)",
            args.model_path,
        )

    # Create pipeline components
    buffer = VitalBuffer(size=Config.BUFFER_SIZE, max_gap_s=Config.MAX_VITAL_GAP_S)
    recent = VitalBuffer(size=_FILTER_SAMPLES, max_gap_s=Config.MAX_VITAL_GAP_S)
    scorer = SepsisScorer(model)
    mqtt_client = MQTTClient(args.mqtt_broker, args.mqtt_port, client_id="medtech-edge")
    alarms = AlarmService(
        AlarmEngine(limits, technical, PINNED_CONTRACT_VERSION, max_gap_s=Config.MAX_VITAL_GAP_S),
        mqtt_client,
        stale_after_s=Config.VITALS_STALE_AFTER_S,
        degraded=not model.is_loaded(),
    )
    # "current" is what this service last decided, "published" what the broker last accepted.
    status_state: dict = {"current": "ok" if model.is_loaded() else "degraded", "published": None}
    shutting_down = threading.Event()

    def build_status(status: str) -> str:
        return prediction_contract.build_status(status, args.model_path, int(time.time() * 1000))

    def publish_status(status: str, wait_s: Optional[float] = None) -> None:
        """Publish retained model status on change (ok | degraded)."""
        if shutting_down.is_set() and status != "degraded":
            return  # a late message must not overwrite the final status
        status_state["current"] = status
        if not shutting_down.is_set():
            alarms.set_degraded(status == "degraded")
        if status_state["published"] == status:
            return
        if mqtt_client.publish(
            Config.MQTT_TOPIC_STATUS, build_status(status), retain=True, wait_s=wait_s
        ):
            status_state["published"] = status

    def on_connected() -> None:
        """Replace whatever the broker retains: nothing after a restart, or our last will."""
        status_state["published"] = None
        publish_status(status_state["current"])
        alarms.on_connected()

    def on_vital_message(payload_str: str) -> None:
        """Handle incoming vital sign message."""
        try:
            logger.debug("Received vital payload: %s", payload_str)
            try:
                vital = mqtt_payload.parse_vital(payload_str)
            except ValueError as exc:
                logger.warning("Vital parsing error: %s", exc)
                alarms.on_vital_rejected()
                return
            logger.debug("Parsed vital data: %s", vital)
            if not recent.add_vital(vital):
                return
            # Limit alarms use the unfiltered sample and do not depend on the model.
            alarms.on_vital(vital)
            if not recent.is_full():
                return
            sample = recent.median_sample()
            unusable = outside_model_range(sample)
            if unusable:
                # For example a stopped heart. A sepsis risk would be meaningless, or falsely low.
                publish_status("degraded")
                logger.warning("Prediction suppressed: outside the model's range: %s", unusable)
                return
            if not buffer.add_vital(sample):
                return
            result = scorer.score(buffer)
            if scorer.degraded:
                # Fail safe: never publish a placeholder risk score as a real prediction.
                publish_status("degraded")
                logger.error(
                    "Prediction suppressed: scorer degraded (model unavailable or inference failed)"
                )
                return
            try:
                prediction_json = prediction_contract.build_prediction(result, vital)
            except prediction_contract.PredictionContractError as exc:
                publish_status("degraded")
                logger.error("Prediction suppressed: %s", exc)
                return
            publish_status("ok")
            mqtt_client.publish(Config.MQTT_TOPIC_PREDICTIONS, prediction_json)
            alarms.on_risk_score(result["risk_score"], vital)
            logger.info(
                "Prediction: risk=%.1f%% (%s) latency=%.1fms",
                result["risk_score"],
                result["risk_level"],
                result["model_latency_ms"],
            )
        except Exception as exc:
            logger.error("Processing error: %s", exc)

    # Alarm state first, so alarms from before a restart are back before new vitals arrive.
    mqtt_client.subscribe(Config.MQTT_TOPIC_ALARM_STATE, alarms.on_retained_state)
    mqtt_client.subscribe(Config.MQTT_TOPIC_ALARM_ACK, alarms.on_ack)
    mqtt_client.subscribe(Config.MQTT_TOPIC_VITALS, on_vital_message)
    # The contract has no "offline" status, so a crash is reported as degraded.
    # timestamp_ms in the will is the service start time, not the time of the crash.
    mqtt_client.set_last_will(Config.MQTT_TOPIC_STATUS, build_status("degraded"))
    mqtt_client.on_connected(on_connected)

    if not mqtt_client.connect():
        logger.error("FATAL: MQTT client could not start")
        sys.exit(1)

    logger.info("Ready to receive vital sign messages on MQTT topic: %s", Config.MQTT_TOPIC_VITALS)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    scenario_vitals = _SCENARIOS.get(args.scenario) if args.scenario else None
    last_publish = 0.0

    logger.info("Running... Press Ctrl+C to stop")
    sd_notify.ready()
    last_beat = 0.0

    while not _stop_event.is_set():
        now = time.time()
        # Liveness heartbeat for systemd WatchdogSec: a hung main loop stops pinging and is restarted.
        if now - last_beat >= _WATCHDOG_BEAT_S:
            sd_notify.watchdog()
            last_beat = now
        alarms.tick()
        if scenario_vitals and (now - last_publish) >= Config.VITAL_INTERVAL_S:
            vital = dict(scenario_vitals)
            vital["timestamp"] = int(now * 1000)
            payload_str = json.dumps(vital)
            # In scenario mode process vitals directly to avoid duplicate predictions
            # if the broker echoes the publish back to the subscribed topic.
            on_vital_message(payload_str)
            last_publish = now

        # loop_start() drives the MQTT network loop in a background thread;
        # do NOT also call process() (client.loop()) from the main thread to
        # avoid racey callback execution.
        time.sleep(0.1)

    logger.info("Shutting down...")
    sd_notify.stopping()
    shutting_down.set()
    # A clean disconnect cancels the last will, so report the outage explicitly.
    publish_status("degraded", wait_s=_FINAL_STATUS_WAIT_S)
    mqtt_client.disconnect()
    logger.info("Shutdown complete")


if __name__ == "__main__":
    main()

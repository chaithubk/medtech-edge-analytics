"""Contract-fixture vitals publisher for the image smoke test.

Replays the first payload of tests/fixtures/sample_vitals.json (validated against the
vendored contract by tests/test_contract_schema_v2.py) on medtech/vitals/latest, stamped
with the contract version from contracts/vitals/contract-pin.json, so the smoke test
depends only on this repo's pinned contract and never on another service image.
"""

import json
import os
import sys
import time
from pathlib import Path

import paho.mqtt.client as mqtt

FIXTURE = Path(os.environ.get("VITALS_FIXTURE", "/smoke/sample_vitals.json"))
PIN = Path(os.environ.get("CONTRACT_PIN", "/smoke/contract-pin.json"))
TOPIC = os.environ.get("MQTT_TOPIC_VITALS", "medtech/vitals/latest")


def main() -> int:
    vitals = json.loads(FIXTURE.read_text())[0]
    vitals["version"] = json.loads(PIN.read_text())["tag"].lstrip("v")
    client = mqtt.Client(client_id="smoke-stub-publisher")
    client.connect(os.environ["MQTT_BROKER"], int(os.environ.get("MQTT_PORT", "1883")))
    client.loop_start()
    interval = float(os.environ.get("PUBLISH_INTERVAL_S", "1"))
    while True:
        vitals["timestamp"] = int(time.time() * 1000)
        client.publish(TOPIC, json.dumps(vitals), qos=1)
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())

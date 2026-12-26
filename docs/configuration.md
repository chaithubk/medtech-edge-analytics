# Configuration

Moved from the root README.

## Configuration

Environment variables are defined in `src/utils/config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `MQTT_BROKER` | `localhost` | MQTT broker hostname/IP |
| `MQTT_PORT` | `1883` | MQTT broker port |
| `MQTT_TOPIC_VITALS` | `medtech/vitals/latest` | Input telemetry topic |
| `MQTT_TOPIC_PREDICTIONS` | `medtech/predictions/sepsis` | Output prediction topic |
| `MODEL_PATH` | `models/sepsis_model.tflite` | Active LiteRT model (`.tflite`) |
| `BUFFER_SIZE` | `360` | Number of buffered vital samples |
| `MAX_VITAL_GAP_S` | `60` | Longest time between two samples of one scoring window. A longer gap starts a new window. Must exceed the publisher interval |
| `VITAL_INTERVAL_S` | `10` | Synthetic scenario publish interval |
| `MQTT_TOPIC_ALARM_STATE` | `medtech/alarms/state` | Output: retained snapshot of every current alarm |
| `MQTT_TOPIC_ALARM_EVENTS` | `medtech/alarms/events` | Output: one message per alarm change |
| `MQTT_TOPIC_ALARM_ACK` | `medtech/alarms/ack` | Input: acknowledgement requests from the bedside UI |
| `ALARM_RULES_PATH` | empty | Alarm rules file. Empty uses `src/alarms/rules.json` |
| `VITALS_STALE_AFTER_S` | `25` | Vitals older than this are stale. Must exceed twice the publisher interval |
| `LOGLEVEL` | `INFO` | Logging level |
| `MEDTECH_VITALS_SCHEMA` | `/usr/share/medtech/contracts/vitals/vitals.schema.json` | Path to the canonical vitals JSON schema on the device rootfs. For local runs see below. |

### Runtime contract schema resolution

At startup the service resolves the vitals JSON schema through the following
priority chain:

1. `MEDTECH_VITALS_SCHEMA` environment variable (if set and non-empty).
2. Default Yocto rootfs path: `/usr/share/medtech/contracts/vitals/vitals.schema.json`.

If the resolved file is **missing or unreadable the service hard-fails** (exits
with a non-zero code) and the systemd unit reports a failure.  This is
intentional — the system is not backward-compatible and running without a
contract file is not a defined state.

For local development, download the schemas at the pinned contract commit:

```bash
export MEDTECH_CONTRACTS_DIR="$(python scripts/contract_schemas.py)"
export MEDTECH_VITALS_SCHEMA="$MEDTECH_CONTRACTS_DIR/vitals/vitals.schema.json"
python -m src --scenario healthy
```


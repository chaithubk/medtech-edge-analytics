# MedTech Edge Analytics

> Educational project for learning and practising systems engineering, built on public standards. The service and its tests use synthetic data only. Models may be trained and [evaluated](docs/real-patient-evaluation.md) offline on a public, de-identified dataset; the current one was trained on it. Not a clinical device.

Reads patient vitals from MQTT, scores sepsis risk with a LiteRT model (`.tflite`), and publishes the result. It is the only writer on `medtech/predictions/sepsis` and `medtech/predictions/status`.

It is for development and evaluation. It must not be used as the basis for clinical decisions. The risk bands (LOW below 30, MODERATE 30 to 70, HIGH above 70) and model constants are illustrative demo values.

```mermaid
flowchart LR
    A["Vitals Publisher<br/>medtech/vitals/latest"] --> B["Vital buffer<br/>360 points"]
    B --> C["20 features"]
    C --> D["LiteRT model"]
    D --> E["Risk level"]
    E --> F["medtech/predictions/sepsis"]
```

## Quick start

Needs Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# No broker needed: built-in scenarios
python -m src --scenario sepsis

# With a broker
python -m src --mqtt-broker localhost --mqtt-port 1883
```

The service needs the message schemas. For local runs, download them at the pinned contract commit:

```bash
export MEDTECH_CONTRACTS_DIR="$(python scripts/contract_schemas.py)"
export MEDTECH_VITALS_SCHEMA="$MEDTECH_CONTRACTS_DIR/vitals/vitals.schema.json"
```

## Main settings

| Variable | Default | Purpose |
|---|---|---|
| `MQTT_BROKER` | `localhost` | Broker host |
| `MQTT_PORT` | `1883` | Broker port |
| `MODEL_PATH` | `models/sepsis_model.tflite` | Model file |
| `MEDTECH_VITALS_SCHEMA` | `/usr/share/medtech/contracts/vitals/vitals.schema.json` | Vitals schema |

All settings are in [docs/configuration.md](docs/configuration.md).

## Tests and checks

```bash
tools/check_ci.sh                  # formatting, lint, types, tests
pytest tests/ -v --cov=src
```

## More documentation

| Topic | Where |
|---|---|
| All settings and schema lookup | [docs/configuration.md](docs/configuration.md) |
| Contract pinning, topics, payload fields | [docs/contract-and-payloads.md](docs/contract-and-payloads.md) |
| The 20 model features | [docs/feature-engineering.md](docs/feature-engineering.md) |
| Repo layout, quality gates, Docker | [docs/development.md](docs/development.md) |
| How the model is trained, and each version's scores | [docs/model-history.md](docs/model-history.md) |
| Offline evaluation on real, de-identified patients | [docs/real-patient-evaluation.md](docs/real-patient-evaluation.md) |
| Project state, plans, thresholds, references | [docs/status-and-references.md](docs/status-and-references.md) |
| Training details and Yocto | [docs/pipeline-internals.md](docs/pipeline-internals.md), [docs/YOCTO_INTEGRATION.md](docs/YOCTO_INTEGRATION.md) |
| Everything else | [docs/README.md](docs/README.md) |

## License

Apache 2.0. See [LICENSE](LICENSE).

# MedTech Edge Analytics

> **Disclaimer.** Educational project for learning and practising systems engineering, built on public standards (IEC 60601-1-8, HL7 FHIR, MQTT, Yocto, PhysioNet 2019, Synthea) with synthetic data only. Not a clinical device.

Edge inference service for sepsis risk scoring using TensorFlow Lite and MQTT.

## Clinical Disclaimer

This repository is for development and evaluation workflows. It is not a certified medical device and must not be used as a standalone basis for clinical decisions.

## Current Project State

- Stable edge inference pipeline with MQTT ingest and MQTT prediction publishing
- Contract-pinned telemetry validation (tag + commit) with canonical schema path
- SemVer-aware runtime compatibility (`2.x.x` accepted, MAJOR mismatch rejected)
- 20-feature model input vector with respiratory and lactate-based clinical signals
- Local quality gates for formatting, linting, typing, and tests
- Containerized runtime supported via Docker

## System Architecture

```mermaid
flowchart TD
        A["Vitals Publisher (MQTT v2)"]
        B["Edge Analytics Service"]
        C["Vital Buffer (360 points)"]
        D["Feature Engineering (20 features)"]
        E["TFLite Model Inference"]
        F["Risk Classification"]
        G["Prediction Consumer (UI / downstream service)"]

        A --> B
        B --> C
        C --> D
        D --> E
        E --> F
        F --> G
```

## Repository Layout

- `src/inference/`: model wrapper, feature extraction, sepsis scoring
- `src/mqtt/`: payload validation/serialization and MQTT client
- `src/utils/`: configuration and logging helpers
- `tests/`: unit and integration tests
- `models/`: TFLite artifacts and model documentation
- `tools/`: local developer and CI utility scripts

## Prerequisites

- Python 3.10+
- pip
- Optional: Docker (for containerized execution)
- Optional: local MQTT broker (for live topic integration)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Running the Service

### Scenario mode (no broker required)

```bash
python -m src --scenario healthy
python -m src --scenario sepsis
python -m src --scenario critical
```

### MQTT mode (broker-backed)

```bash
python -m src --mqtt-broker localhost --mqtt-port 1883
```

### Use canonical model artifact

```bash
MODEL_PATH=models/imx8-compatible-sepsis.tflite python -m src --scenario healthy
```

## Configuration

Environment variables are defined in `src/utils/config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `MQTT_BROKER` | `localhost` | MQTT broker hostname/IP |
| `MQTT_PORT` | `1883` | MQTT broker port |
| `MQTT_TOPIC_VITALS` | `medtech/vitals/latest` | Input telemetry topic |
| `MQTT_TOPIC_PREDICTIONS` | `medtech/predictions/sepsis` | Output prediction topic |
| `MODEL_PATH` | `models/imx8-compatible-sepsis.tflite` | Active TFLite artifact |
| `BUFFER_SIZE` | `360` | Number of buffered vital samples |
| `VITAL_INTERVAL_S` | `10` | Synthetic scenario publish interval |
| `LOGLEVEL` | `INFO` | Logging level |
| `MEDTECH_VITALS_SCHEMA` | `/usr/share/medtech/contracts/vitals/vitals.schema.json` | Path to the canonical vitals JSON schema on the device rootfs. Set to vendored copy (`contracts/vitals/vitals.schema.json`) for local development and CI. |

### Runtime contract schema resolution

At startup the service resolves the vitals JSON schema through the following
priority chain:

1. `MEDTECH_VITALS_SCHEMA` environment variable (if set and non-empty).
2. Default Yocto rootfs path: `/usr/share/medtech/contracts/vitals/vitals.schema.json`.

If the resolved file is **missing or unreadable the service hard-fails** (exits
with a non-zero code) and the systemd unit reports a failure.  This is
intentional — the system is not backward-compatible and running without a
contract file is not a defined state.

For local development and CI, point the env var at the vendored schema:

```bash
export MEDTECH_VITALS_SCHEMA=contracts/vitals/vitals.schema.json
python -m src --scenario healthy
```

## Telemetry Contract Pinning

The canonical telemetry contract lives in the central contract repository:

> **[chaithubk/medtech-telemetry-contract](https://github.com/chaithubk/medtech-telemetry-contract)**
> — pinned at tag **[v2.1.1](https://github.com/chaithubk/medtech-telemetry-contract/releases/tag/v2.1.1)**

This repo vendors the canonical schema and metadata for reproducible builds:

- `contracts/vitals/vitals.schema.json`
- `contracts/vitals/vitals.schema-manifest.yml`

Pinned revision metadata:

- Tag: `contracts/vitals/contract-pin.json` (`tag`)
- Commit SHA: `contracts/vitals/contract-pin.json` (`commit_sha`)
- Compatibility: `contracts/vitals/contract-pin.json` (`compatibility.classification`)

The `Contract Drift Check` workflow runs daily and fails with a clear message
when a newer contract tag is available upstream.  The `Vendor Telemetry
Contract` workflow (manual trigger) downloads the new schema and opens a PR
automatically.  See `contracts/README.md` for the full update procedure.

Runtime payload compatibility rules:

- `version` must be SemVer (`MAJOR.MINOR.PATCH`).
- Any `2.x.x` payload is accepted.
- Legacy `2.0` is accepted during migration with a warning.
- Different MAJOR versions are rejected and logged as incompatible.
- Unknown fields are stripped with warning to tolerate non-breaking schema growth.
- Missing required fields and type/range errors are rejected with clear errors.

Detailed upgrade and compatibility policy: `docs/contract-pinning.md`.

### MQTT topics

| Direction | Topic |
|---|---|
| Subscribe | `medtech/vitals/latest` |
| Publish | `medtech/predictions/sepsis` |

### Required input fields

`version`, `patient_id`, `scenario`, `scenario_stage`, `timestamp`, `hr`, `bp_sys`, `bp_dia`, `o2_sat`, `temperature`, `respiratory_rate`, `wbc`, `lactate`, `creatinine`, `altered_mentation`, `sirs_score`, `qsofa_score`, `sepsis_stage`, `sepsis_onset_ts` (nullable), `quality`, `source`

### Input validation ranges

- `hr`: 30 to 180
- `bp_sys`: 60 to 200
- `bp_dia`: 30 to 130
- `o2_sat`: 50 to 100
- `temperature`: 32 to 42
- `respiratory_rate`: 5 to 60
- `wbc`: 0.5 to 100
- `lactate`: 0.1 to 30
- `sirs_score`: 0 to 4
- `qsofa_score`: 0 to 3

### Prediction payload fields

- `risk_score` (0 to 100)
- `risk_level` (`LOW`, `MODERATE`, `HIGH`)
- `confidence` (0 to 1)
- `timestamp_ms`
- `features_used` (always `20`)
- `model_latency_ms`
- `patient_id`
- `vitals_version`
- `vitals_timestamp`

## Feature Engineering

The model input is a `(1, 20)` float32 vector:

- 0 to 4: heart rate mean/std/min/max/trend
- 5 to 9: systolic BP mean/std/min/max/trend
- 10 to 14: diastolic BP mean/std/min/max/trend
- 15: oxygen saturation mean
- 16: respiratory rate mean
- 17: respiratory rate trend
- 18: lactate mean
- 19: SIRS mean + qSOFA mean composite

Temperature and extended oxygen statistics are retained for monitoring statistics but excluded from the 20-feature model vector.

## Quality and CI Workflow

Run all quality gates locally:

```bash
tools/check_ci.sh
```

Behavior of `tools/check_ci.sh`:

- Default mode applies safe auto-fixes (Black + isort) before checks
- Runs Black, isort, Flake8, MyPy, and Pytest gates
- Returns non-zero exit code if any gate still fails

Optional modes:

```bash
tools/check_ci.sh --check-only
tools/check_ci.sh --fix
```

## Test Commands

```bash
pytest tests/ -v --cov=src
```

## Docker

```bash
docker build -t medtech-edge-analytics .
docker run --rm medtech-edge-analytics
```

## Model Documentation

Detailed model-card and artifact guidance is available in `models/README.md`.

## Model Training and Yocto Integration

- CI training and artifact/version flow: `docs/pipeline-internals.md`
- Yocto consumption and recipe snippet: `docs/YOCTO_INTEGRATION.md`

## Planned Enhancements

- Explainability outputs for clinician review
- Validation with real-world cohorts and external datasets
- Retraining and model version governance pipeline
- Ensemble and temporal modeling exploration
## Thresholds and References

The LOW (< 30), MODERATE (30-70) and HIGH (> 70) risk bands in `src/inference/sepsis_scorer.py` are illustrative demo
thresholds. They are not clinically validated, and the score is advisory only. The 20-feature layout, the
normalisation constants (`_NORM_MEANS`, `_NORM_STDS`), `SEPSIS_THRESHOLD` and the 360 x 10 s window are likewise
illustrative and are not clinically derived.

- Singer M, et al. *The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3)*. JAMA 2016;315(8):801-810. [doi:10.1001/jama.2016.0287](https://doi.org/10.1001/jama.2016.0287)
- Reyna MA, et al. *Early Prediction of Sepsis from Clinical Data: the PhysioNet/Computing in Cardiology Challenge 2019*. [physionet.org/content/challenge-2019](https://physionet.org/content/challenge-2019/1.0.0/)
- Walonoski J, et al. *Synthea: An approach, method, and software mechanism for generating synthetic patients*. JAMIA 2018;25(3):230-238.

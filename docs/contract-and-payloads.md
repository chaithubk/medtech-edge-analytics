# Contract pinning and payloads

Moved from the root README. For the upgrade policy see [contract-pinning.md](contract-pinning.md).

## Telemetry Contract Pinning

The canonical telemetry contract lives in the central contract repository:

> **[chaithubk/medtech-telemetry-contract](https://github.com/chaithubk/medtech-telemetry-contract)**

This repo keeps no copy of the schemas, only the pin. See
[contracts/README.md](../contracts/README.md).

Pinned revision metadata:

- Tag: `contracts/contract-pin.json` (`tag`)
- Commit SHA: `contracts/contract-pin.json` (`commit_sha`)
- Compatibility: `contracts/contract-pin.json` (`compatibility.classification`)

A contract release starts the `Update Telemetry Contract` workflow, which opens a PR with
the new pin. A weekly check catches missed releases.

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
| Publish (retained, last will) | `medtech/predictions/status` |
| Publish (retained, on change and every 5 s) | `medtech/alarms/state` |
| Publish | `medtech/alarms/events` |
| Subscribe | `medtech/alarms/ack` |
| Subscribe (own snapshot, read once after a restart) | `medtech/alarms/state` |

The status is published on every broker connection and on change. It is `ok`
while predictions can be published and `degraded` otherwise, including after a
clean shutdown. If the process dies, the broker publishes `degraded` as the last
will; that message carries the service start time in `timestamp_ms`.

### Required input fields

`version`, `patient_id`, `scenario`, `scenario_stage`, `timestamp`, `hr`, `bp_sys`, `bp_dia`, `o2_sat`, `temperature`, `respiratory_rate`, `wbc`, `lactate`, `creatinine`, `altered_mentation`, `sirs_score`, `qsofa_score`, `sepsis_stage`, `sepsis_onset_ts` (nullable), `quality`, `source`

### Input validation ranges

The limits are the `minimum` and `maximum` of the pinned `vitals.schema.json`. A message with a value outside them is rejected as a whole. The reasons are in the contract repo, `docs/adr/0002-vitals-validity-ranges.md`.

The sepsis model has its own, narrower limits: `MODEL_INPUT_RANGES` in `src/inference/vital_buffer.py`. A sample outside them is still checked for alarms but not scored.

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


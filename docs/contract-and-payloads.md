# Contract pinning and payloads

Moved from the root README. For the upgrade policy see [contract-pinning.md](contract-pinning.md).

## Telemetry Contract Pinning

The canonical telemetry contract lives in the central contract repository:

> **[chaithubk/medtech-telemetry-contract](https://github.com/chaithubk/medtech-telemetry-contract)**
> — pinned at tag **[v2.1.1](https://github.com/chaithubk/medtech-telemetry-contract/releases/tag/v2.1.1)**

This repo keeps a copy of the canonical schema and metadata for reproducible builds:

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


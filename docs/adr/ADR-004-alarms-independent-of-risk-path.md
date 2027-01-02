# ADR-004 — Limit Alarms Do Not Depend on the Risk Path

| Field | Value |
|---|---|
| **ADR ID** | ADR-004 |
| **Title** | Limit Alarms Do Not Depend on the Risk Path |
| **Status** | Accepted |
| **Date** | 2027-01-02 |
| **Affected Repos** | `medtech-edge-analytics` |
| **Related** | [ADR-003](ADR-003-on-device-tflite-inference.md), [PRD-003 FR-003](../prd/PRD-003-edge-analytics.md), [alarm rules](../alert-debouncing-logic.md) |

---

## Context

The service is the single writer for both the sepsis risk (`medtech/predictions/sepsis`,
`medtech/predictions/status`) and the vital-sign limit alarms (`medtech/alarms/state`,
`medtech/alarms/events`). Before this decision the two shared one start-up and one message
handler in `src/__main__.py`:

- missing or unusable prediction schemas exited the process, which also stopped the alarms;
- `numpy` and LiteRT were imported at module load, so a runtime mismatch on the device
  (for example a numpy ABI change) stopped the service before the alarms started;
- samples reached the alarm engine only after the risk path's median filter accepted them.

The limit alarms need none of this. They need the vitals schema, the alarm schemas and the
rule set, and they use plain Python.

## Decision

Keep one process, and isolate the risk path inside it:

1. Vitals schema, alarm schemas and alarm rules stay fatal at start-up.
2. Prediction schemas, the inference imports and the model load are each guarded. A failure
   disables the risk output, raises the `ANALYTICS_DEGRADED` technical alarm and keeps the
   service running.
3. Each accepted sample goes to the alarm engine first. Scoring runs after it in its own
   `try`; any exception there suppresses the risk, reports `degraded` and leaves the alarms
   untouched.
4. Without prediction schemas no status can be validated, so nothing is sent on
   `medtech/predictions/status` and no last will is set. `ANALYTICS_DEGRADED` carries the
   state instead. A stale retained `ok` cannot remain from the previous run: that run ended
   with `degraded`, either on shutdown or through its last will, and the device broker keeps
   no retained messages across its own restart (`persistence false`).

## Alternatives

- **Alarms as their own process and systemd unit** (`python -m src.alarms`). Also survives a
  native crash or a hang in LiteRT. It needs a second unit and MQTT account in device-os, a
  second Compose service and a split of topic ownership in the contract. Deferred until
  the residual risks below are shown to matter.
- **Run inference in a child process.** Same protection for the alarms, at the cost of IPC
  on every sample and a restart policy inside the service.

## Consequences

- Tests in `tests/test_main_loop.py` cover a crashing scorer, missing prediction schemas, a
  failed inference import and a model that raises on load; in each case HR, SpO2 and systolic
  BP alarms are still raised.
- Samples that the scoring window drops (out of order within the freshness limit) now reach
  the alarm engine. The engine already ignores stale and repeated samples.
- PRD-003 FR-003 asked the service to exit on a bad model, which would also stop the alarms.
  FR-003 now requires the degraded behaviour above.

## Residual risk

- A native crash in LiteRT ends the process and the alarms with it. systemd restarts the unit
  after 5 s (`Restart=on-failure`, `RestartSec=5s` in device-os).
- A hang inside `invoke()` blocks the MQTT callback thread, so no sample reaches the alarms,
  while the main loop keeps feeding the systemd watchdog. The watchdog does not catch this
  case today, and consumers see only that `medtech/alarms/state` stops arriving. Either
  alternative above closes it.
- No device scenario yet stops inference alone on a running image; the evidence is the unit
  tests above.

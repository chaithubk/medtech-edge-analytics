# Alert Debouncing Logic

> **Status: planned (Phase 3, alarms). Not implemented.** No code in this repository debounces, suppresses or latches alerts today. The service publishes each scored window as it is produced. This page records the intended direction only; it is a design placeholder, not a description of current behaviour.

## Planned scope (Phase 3)

- Suppress transient single-window spikes before an alert state changes.
- Define parameters in configuration, not constants, and validate them against synthetic data only.
- Treat alarm behaviour as a concept informed by IEC 60601-1-8 (alarm conditions, delays). No compliance is claimed.

Design and acceptance criteria will be written as an RCTF spec before implementation. For the current pipeline, see `docs/pipeline-internals.md`.

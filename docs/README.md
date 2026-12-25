# Documentation Map

Use this index to find the canonical document for each operational topic.

## Core Operations

- How the model is trained, scored and versioned: `model-history.md`
- Training pipeline details: `pipeline-internals.md`
- Yocto model integration and recipe usage: `YOCTO_INTEGRATION.md`
- Telemetry contract pinning and upgrade policy: `contract-pinning.md`

## Supporting Notes

- Quantization overview: `model-quantization.md`
- What the model needs from the hardware, and next steps: `edge-inference-benchmarking.md`
- Explainability note: `SHAP-explainability.md`
- Validation note: `clinical-ml-validation.md`
- Offline evaluation on real, de-identified patients: `real-patient-evaluation.md`
- Alert debouncing note: `alert-debouncing-logic.md`
- Case study context: `sepsis-prediction-case-study.md`

## Read Order for New Engineers

1. `model-history.md`
2. `pipeline-internals.md`
3. `YOCTO_INTEGRATION.md`
4. `contract-pinning.md`
## Moved from the root README

- Configuration and schema resolution: `configuration.md`
- Contract pinning, MQTT topics, payload fields and ranges: `contract-and-payloads.md`
- Feature vector: `feature-engineering.md`
- Repository layout, quality gates, tests, Docker: `development.md`
- Project state, planned work, thresholds and references: `status-and-references.md`

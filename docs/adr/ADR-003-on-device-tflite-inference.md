# ADR-003 — On-Device TFLite Inference for Sepsis Risk Detection

| Field | Value |
|---|---|
| **ADR ID** | ADR-003 |
| **Title** | On-Device TFLite Inference for Sepsis Risk Detection |
| **Status** | Accepted |
| **Date** | 2026-05-13 |
| **Deciders** | MedTech R&D, Systems Architect, Clinical Informatics Lead |
| **Affected Repos** | `medtech-edge-analytics`, `medtech-device-os` |
| **Amended** | 2026-12-20: the runtime is LiteRT (`ai_edge_litert`), the supported successor to TFLite; the `.tflite` model format is unchanged. The device build runs the builtin kernels without XNNPACK, and hosts use the same resolver. See [device-os ADR-007](https://github.com/chaithubk/medtech-device-os/blob/main/docs/adr/ADR-007-litert-device-runtime.md). |
| **Amended** | 2026-12-24: statements about latency evidence, CI model validation and model version logging corrected to match the code. The service raises no alarm conditions today, so "alarm path" below means the intended design. The decision is unchanged. See [PRD-003](../prd/PRD-003-edge-analytics.md) for status per requirement. |
| **Amended** | 2026-12-25: board names removed; hardware choices are kept in medtech-device-os. The decision is unchanged. |
| **Amended** | 2027-01-02: the service now raises limit alarms and `SEPSIS_RISK_HIGH` (`src/alarms/`), so the 2026-12-24 note that it raises no alarm conditions no longer holds. Limit alarms do not depend on inference: see [ADR-004](ADR-004-alarms-independent-of-risk-path.md). The decision is unchanged. |

---

## Context

The MedTech sepsis detection system must continuously evaluate incoming vitals and produce a risk score. The fundamental architectural question is: **where should inference execute?**

Three options were considered:

### Option A: Cloud Inference

Vitals are forwarded to a cloud-hosted ML inference endpoint (e.g., AWS SageMaker, Azure ML, or a custom FastAPI inference service). The risk score is returned to the device and displayed on the clinician dashboard.

### Option B: On-Device Full TensorFlow Inference

The full TensorFlow (non-Lite) runtime is deployed on the edge device. The model is loaded and inference runs locally without any cloud dependency.

### Option C: On-Device TensorFlow Lite (TFLite) Inference

A quantized TFLite model is deployed on the edge device. Inference runs locally using the TFLite interpreter, which is optimized for ARM architecture and runs within a minimal memory footprint.

---

## Decision

**On-device TensorFlow Lite inference (Option C) is selected.**

The sepsis risk model is compiled to `.tflite` format, packaged as `/app/models/sepsis_model.tflite`, and invoked by the `medtech-edge-analytics` service using the TFLite Python interpreter. Inference never leaves the device boundary. Results are published locally over MQTT. The cloud backend receives prediction events asynchronously, but the alarm path is entirely local.

---

## Rationale

### 1. HIPAA Privacy-by-Design

Patient vitals are Protected Health Information (PHI). Transmitting vitals to a cloud inference endpoint over a potentially shared hospital network — even encrypted — creates a data-at-rest risk on cloud infrastructure, a de-identification failure risk if cloud logging captures payloads, and a HIPAA BAA obligation with every cloud provider in the inference path.

On-device inference eliminates all three risks architecturally. No vitals leave the device boundary. Privacy is not a policy control or a contractual guarantee — it is a physical constraint.

> **Note:** All vitals in the running platform are synthetic. The model is trained offline on public, de-identified records (`docs/real-patient-evaluation.md`), which never reach the device. In a production deployment, this architectural decision becomes a patient-safety and regulatory compliance control, not merely a design preference.

### 2. Deterministic Sub-100ms Latency

An alarm is only useful if its delay is known and bounded. The < 100 ms inference latency is a project target, not a value from a standard. Cloud inference introduces three latency variables that cannot be deterministically bounded: network round-trip time, cloud endpoint queue depth, and cold-start latency.

TFLite inference on ARM64 hardware is expected to complete well within the < 100 ms target. This has not been measured: CI times one scoring call with a mocked model on the CI host. A p99 latency test on QEMU ARM64 is planned.

### 3. Offline Resilience

Clinical networks are unreliable. Planned maintenance windows, VLAN misconfigurations, and network hardware failures are routine. A cloud-inference architecture silences the sepsis alarm system during every network outage. On-device inference means the alarm system continues to function in complete network isolation — even air-gapped environments.

This directly addresses the ISO 14971 hazard: **"cloud network unavailability causes missed sepsis alarm."** On-device inference eliminates this hazard class entirely rather than mitigating it.

### 4. TFLite vs. Full TensorFlow

Full TensorFlow cannot run within the memory budget of a constrained ARM64 device (target: < 256 MB RSS for the full `medtech-edge-analytics` service). TFLite's quantized INT8 model format reduces the sepsis model size by approximately 4× versus FP32, enabling it to run within Yocto image constraints without a dedicated ML accelerator. TFLite also provides ARM-optimized XNNPACK delegate support for NEON SIMD acceleration.

### 5. Model Swappability

The `MODEL_PATH` environment variable enables model updates without code changes. A new `.tflite` artifact can be deployed via OTA update to the Yocto image, passing the same CI input-shape and sanity checks (an accuracy gate is planned), without modifying the inference service binary. The FDA's Predetermined Change Control Plan idea for AI/ML software informed this approach.

---

## Consequences

### Positive

- Zero PHI leaves the device during inference (privacy-by-design, not policy-dependent)
- No network variability in inference latency; the < 100 ms target can be tested in CI (planned)
- Alarm system operates fully offline — zero dependency on cloud availability
- Model updates via `MODEL_PATH` without code change
- NEON-optimized builtin kernels (ruy) on ARM64; XNNPACK is not enabled on the device (amended 2026-12-20)
- Small footprint enables deployment within Yocto image memory budget

### Negative

- Model accuracy is bounded by the training data and the quantization loss from FP32 → INT8 conversion (estimated at ~1–2%; not measured for this model)
- Model retraining and deployment requires a formal OTA workflow (planned for v3.x)
- TFLite does not support all TensorFlow ops natively; model architecture is constrained to ops in the TFLite op subset

### Neutral

- The cloud backend (`medtech-telemetry-cloud`) receives prediction events asynchronously for population analytics; it is not in the alarm path

---

## Alternatives Considered

| Alternative | Reason Rejected |
|---|---|
| Cloud inference (AWS SageMaker / custom endpoint) | Network latency cannot be bounded, so the alarm delay would be unknown; PHI transmission risk; offline failure mode unacceptable |
| Full TensorFlow on-device | Memory footprint exceeds Yocto image budget on constrained ARM64; startup time excessive |
| ONNX Runtime on-device | Viable alternative, but TFLite provides better ARM64 optimization and broader MedTech edge deployment precedent |
| Rule-based threshold alerting (no ML) | Insufficient sensitivity for early sepsis onset; misses multi-variate patterns not captured by simple thresholds; not aligned with SOFA/NEWS2 scoring clinical evidence base |

---

## Model Governance Considerations

The last column shows what a real product would need. This project does not plan to meet it.

| Governance Area | Current State | Production Requirement |
|---|---|---|
| Model training data | Public, de-identified PhysioNet 2019 records since v6 (`docs/real-patient-evaluation.md`); generated patients up to v5 | Retrospective clinical data with IRB approval |
| Model validation | CI sanity check only: one healthy profile scores `LOW` and one septic shock profile scores `HIGH`. An offline evaluation on public, de-identified patients is in `docs/real-patient-evaluation.md`; it is not a CI gate | Clinical validation study (sensitivity/specificity on holdout set) |
| Model version tracking | Not implemented. Startup logs the model path only | `model_version` field in every prediction payload; fleet version audit |
| Model update mechanism | Manual `MODEL_PATH` update + image rebuild | OTA signed model artifact delivery |
| Regulatory classification | Not submitted | FDA 510(k) or De Novo for AI/ML-based SaMD (Class II) |

---

## Standards References

These standards and guidance documents are learning references. The concepts are described in our own words. The project is not a medical device, makes no regulatory submission and claims no conformity.

| Standard | Relationship to This Decision |
|---|---|
| **IEC 60601-1-8 (Ed. 2.2, 2006+AMD1:2012+AMD2:2020)** | Clause 6.4 is titled "Disclosure of delays". That idea is why latency is measured and published in the payload. The < 100 ms target is our own. |
| **HIPAA §164.312 (Technical Safeguards)** | On-device inference eliminates the transmission security and access control obligations associated with cloud PHI processing. |
| **ISO 14971:2019 §7** | On-device inference eliminates the hazard "cloud unavailability causes missed sepsis alarm." This is a hazard elimination, not a risk mitigation — the highest-priority risk control. |
| **FDA AI/ML-Based SaMD Action Plan (2021)** | Informs publishing `model_latency_ms` in every prediction. Model version logging is planned. |
| **IEC 62304:2015 §8 (configuration management)** | Informs treating `MODEL_PATH` and the runtime version as items under change control. |

---

## Review Date

This decision should be revisited if:
- The target hardware includes an NPU (Neural Processing Unit), which may warrant a switch from CPU to NPU inference
- The model complexity grows beyond the TFLite op subset (e.g., transformer architectures), requiring ONNX Runtime or full TF
- A federated learning requirement is introduced, necessitating a cloud-coordinated inference architecture

# Project state, plans and references

Moved from the root README.

## Current Project State

- Stable edge inference pipeline with MQTT ingest and MQTT prediction publishing
- Contract-pinned telemetry validation (tag + commit) with canonical schema path
- SemVer-aware runtime compatibility (`2.x.x` accepted, MAJOR mismatch rejected)
- 20-feature model input vector with respiratory and lactate-based clinical signals
- Local quality gates for formatting, linting, typing, and tests
- Containerized runtime supported via Docker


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

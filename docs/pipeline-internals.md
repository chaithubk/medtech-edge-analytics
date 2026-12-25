# Training pipeline details

Start with [model-history.md](model-history.md): it explains the steps and lists every version. This page covers what happens inside them.

## Steps

`src/train_pipeline.py` trains in an empty temporary folder, so a failed step leaves the shipped model alone.

1. `src/generated_patients.py` generates 20,000 patients, half with sepsis. Each is one 10-minute window of 10-second samples, held in the service's own `VitalBuffer`, so the 20 inputs are computed by the same code as on the device.
2. `src/train_and_convert.py` normalises the inputs with `SepsisScorer._normalize()` and trains a small network until the loss on the last fifth of the patients stops improving.
3. Export uses LiteRT tooling: Keras `Model.export(format="litert")` writes the float model, the LiteRT Quantizer (`static_wi8_ai8`) quantizes it with 2,000 patients as one calibration batch, and the `ai_edge_litert` interpreter validates shape and dtypes. The result is int8 in and out, as an NPU needs.
4. `src/evaluate_model.py` scores the exported file on 5,000 patients generated with a different seed.
5. The model is copied to its three paths in `models/`, and the version is added to `models/history.json` and `docs/model-history.md`.

Training dependencies live in `requirements-train.txt` (TensorFlow, NumPy 2), separate from the runtime's `requirements.txt` (numpy<2, no TensorFlow).

## Synthea is not a training source

Runs before v5 also generated 10,000 Synthea patients, but none of them reached the 20-input model: `src/flatten_fhir.py` writes one snapshot row per patient, and the model needs a time series. The pipeline no longer generates them. `src/flatten_fhir.py` stays as a tested FHIR example.

## Workflow

`.github/workflows/train-model.yml` is started by hand, never on a schedule, so a model update is always a decision. It opens or updates the pull request `model-update-sepsis-model`; nothing is pushed to `main`. If the trained model is identical to the current one, no version is recorded.

A version is identified by its number and SHA-256 in `models/history.json`. Yocto pins the commit that added it. The older `models/3.3.0-*` tags point at v2 and v3.

Recommended local gate before pushing changes:

```bash
tools/check_ci.sh
```

## Related Documents

- Yocto consumption and recipe example: `docs/YOCTO_INTEGRATION.md`
- Contract lifecycle and compatibility policy: `docs/contract-pinning.md`
- Runtime model card: `models/README.md`

# Training pipeline details

Start with [model-history.md](model-history.md): it explains the steps and lists every version. This page covers what happens inside them.

## Steps

`src/train_pipeline.py` trains in an empty temporary folder, so a failed step leaves the shipped model alone.

1. `src/train_and_convert.py` reads the training set and computes the inputs with the service's own `VitalBuffer` and `SepsisScorer._normalize()`, one reading an hour.
2. Until a value is first measured, it is replaced by a value drawn from another patient. A fixed value would tell the model that a test was not ordered, and staff order a lactate test when they already suspect sepsis.
3. Five small networks are trained, each without a different fifth of the patients, and stop when the loss on that fifth stops improving. They are merged into one network that gives their average.
4. The output is stretched so that the runtime's bands have a fixed meaning: of the hours of patients without sepsis, 12% are at 70 or above and half are below 30.
5. Export uses LiteRT tooling: Keras `Model.export(format="litert")` writes the float model, the LiteRT Quantizer (`static_wi8_ai8`) quantizes it with 2,000 hours as one calibration batch, and the `ai_edge_litert` interpreter validates shape and dtypes. The result is int8 in and out, as integer accelerators need.
6. `src/evaluate_model.py` scores the exported file on 5,000 generated patients, to check that the export works.
7. The model is copied to `models/sepsis_model.tflite`, and the version is added to `models/history.json` and `docs/model-history.md`.

Training dependencies live in `requirements-train.txt` (TensorFlow, NumPy 2), separate from the runtime's `requirements.txt` (no TensorFlow; numpy<2 on Python 3.12, as on the device, and NumPy 2 in the Python 3.14 image).

## Synthea is not a training source

Runs before v5 also generated 10,000 Synthea patients, but none of them reached the 20-input model: `src/flatten_fhir.py` writes one snapshot row per patient, and the model needs a time series. The pipeline no longer generates them. `src/flatten_fhir.py` stays as a tested FHIR example.

## Workflow

`.github/workflows/train-model.yml` is started by hand, never on a schedule, so a model update is always a decision. It opens or updates a pull request from the branch `chore/update-sepsis-model`; nothing is pushed to `main`. The records exist only in the runner's temporary folder and are deleted before anything is uploaded, also when a step fails. If the trained model is identical to the current one, no version is recorded.

A version is identified by its number and SHA-256 in `models/history.json`. Yocto pins the commit that added it. The older `models/3.3.0-*` tags point at v2 and v3.

Recommended local gate before pushing changes:

```bash
tools/check_ci.sh
```

## Related Documents

- Yocto consumption and recipe example: `docs/YOCTO_INTEGRATION.md`
- Contract lifecycle and compatibility policy: `docs/contract-pinning.md`
- Runtime model card: `models/README.md`

# Training pipeline details

Start with [model-history.md](model-history.md): it explains the steps and lists every version. This page covers what happens inside them.

## Steps

`src/train_pipeline.py` runs everything in an empty temporary folder, so old data cannot leak in and a failed step leaves the shipped model alone.

1. `scripts/generate_sample_data.py --seed 42` writes 25 healthy and 20 sepsis series.
2. `src/process_fallback.py` turns them into one table, one row per patient and time step, and adds SIRS and qSOFA.
3. `src/train_and_convert.py` computes the 20 rolling-window inputs the service uses, normalises them with `SepsisScorer._normalize()`, trains, and exports. It stops if only one class is present or the input count is not 20.
4. Export uses LiteRT tooling: Keras `Model.export(format="litert")` writes the float model, the LiteRT Quantizer (`static_wi8_ai8`) quantizes it with the representative set as one calibration batch, and the `ai_edge_litert` interpreter validates shape and dtypes. The result is int8 in and out, as an NPU needs.
5. `src/evaluate_model.py` scores the exported file on 45 patients generated with a different seed.
6. The model is copied to its three paths in `models/`, and the version is added to `models/history.json` and `docs/model-history.md`.

Training dependencies live in `requirements-train.txt` (TensorFlow, NumPy 2), separate from the runtime's `requirements.txt` (numpy<2, no TensorFlow).

## Synthea is not a training source

Earlier runs also generated 10,000 Synthea patients, but none of them reach the 20-input model. `src/flatten_fhir.py` writes one snapshot row per patient, and the model needs a time series, so `src/process_fallback.py` skipped every row. The pipeline no longer generates them. `src/flatten_fhir.py` stays as a tested FHIR example.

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

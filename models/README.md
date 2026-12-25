# Sepsis Model Artifact Guide

This directory contains the deployable LiteRT model (`.tflite`) used by the edge
inference service and Yocto images.

## Canonical Artifact

- `imx8-compatible-sepsis.tflite`

`train_and_convert.py` also writes byte-identical copies to the paths consumers
load today: `sepsis_model.tflite` (docker-compose, device-os recipe) and
`sepsis_model_qemu.tflite` (device-os QEMU env). Collapse these to one path once
the consumers are updated.

## Lifecycle

- `src/train_pipeline.py` trains the model, scores it and adds a version to `history.json`.
- The **Train Sepsis Model** workflow runs the same command and opens a pull request.
- Each version and its scores: `docs/model-history.md`.

## Consumption

- Local/service runtime: set `MODEL_PATH` to this file.
- Yocto: install this file in the image during recipe `do_install`.

See `docs/YOCTO_INTEGRATION.md` for recipe example and pinning guidance.

## Model Interface

- Input shape: `(1, 20)` int8, the `VitalBuffer.get_all_features()` vector after
  `SepsisScorer._normalize()`; `tests/test_model_runtime_contract.py` fails the
  build if any model in this directory takes a different shape
- Output shape: `(1, 1)`
- Output semantics: risk probability-like score in `[0, 1]`

## Clinical and Regulatory Note

This artifact is for engineering validation and edge analytics workflows. It is
not a certified medical device and must not be used as standalone clinical
decision authority.
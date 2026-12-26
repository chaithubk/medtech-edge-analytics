# Sepsis Model Artifact Guide

This directory contains the deployable LiteRT model (`.tflite`) used by the edge
inference service and Yocto images.

## Model file

`sepsis_model.tflite` is the only model file. The name carries no version and no board: the version and checksum are in `history.json`.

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

## Training data

The current model, v5, was trained on generated patients. The training workflow now trains on the public PhysioNet sepsis data, so any later model contains information from [Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). The training code is `src/train_and_convert.py`. Terms and full credit: [docs/real-patient-evaluation.md](../docs/real-patient-evaluation.md#data-terms-and-credit).

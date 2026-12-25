# What the sepsis model needs from the hardware

This service does not depend on a specific board. It needs a 64-bit processor, Python and the LiteRT
runtime. Board choices and board setup are kept in
[medtech-device-os](https://github.com/chaithubk/medtech-device-os).

## Does the model need a GPU or TPU?

No. The model is very small: 1,345 numbers in a 6 KB file, with 20 inputs and four small layers.
It scores one patient about every 10 seconds.

| Question | Answer |
|---|---|
| How long does one score take? | About 3 microseconds (0.003 ms) on one core of a 2.1 GHz Intel cloud server, 2026-12-25 |
| How long on a small device? | Not measured yet. It will be slower, but the project target is 100 ms, so there is a lot of room |
| Will a small device give worse predictions? | We do not expect it. It runs the same model file with the same runtime, so the scores should match. To be checked on real hardware |
| Would a GPU or TPU improve predictions? | No. It makes large models faster, not a small one more accurate. Accuracy depends on the model and its data ([model history](model-history.md)) |

The server figure is the median of 20,000 runs of model v5 with random inputs, on LiteRT 2.5.0
with the plain built-in kernels that the device uses. It covers the model only, not reading MQTT
messages or preparing the inputs.

A GPU or AI chip would matter only for a much larger model, such as one that reads raw waveforms.

## Future idea: turn the sepsis score off on weak hardware

Not built. A later version could check the hardware when the service starts:

1. Run a few test scores and measure the time and memory used.
2. If the results are correct and fast enough, run as normal.
3. If not, turn off the sepsis score only, and say why on `medtech/predictions/status`.

Two rules would apply:

- Never publish a guessed or placeholder score. The bedside page should show that the score is
  not available.
- Vital-sign alarms keep working. Only the sepsis risk alarm uses the model, and it would show as
  not available.

Measuring keeps the service free of board names: it reacts to what the hardware can do, not to
what it is called.

## To do in the next revision

- Use one model file name with no board in it. `imx8-compatible-sepsis.tflite`,
  `sepsis_model.tflite` and `sepsis_model_qemu.tflite` are identical copies. Keep
  `sepsis_model.tflite` and update everything that loads the others: this repo, the device image
  and the contract example.
- Remove board names from the comments in `src/train_and_convert.py`.
- Measure score time and memory on real hardware, and compare its scores with QEMU.

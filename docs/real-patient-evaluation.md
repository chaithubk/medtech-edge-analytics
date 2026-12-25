# Offline evaluation on real, de-identified patients

Educational result on public data. Not a clinical validation, and not evidence that the model is fit for any clinical use.

## Result

The shipped model does not transfer from generated data to real patients. It ranks septic hours only slightly better than chance, and worse than adding up the SIRS and qSOFA points it already receives as an input.

| Data | Score | AUROC (95% CI) | AUPRC (95% CI) |
|---|---|---|---|
| Generated, new seed (45 patients) | Model | 1.000 | 0.999 |
| Real, all 40,336 patients | Model | 0.594 (0.586 to 0.603) | 0.024 (0.023 to 0.025) |
| Real, all 40,336 patients | SIRS + qSOFA, no model | 0.642 (0.634 to 0.650) | 0.030 (0.029 to 0.032) |
| Real, set A (20,336) | Model | 0.596 (0.584 to 0.607) | 0.028 (0.026 to 0.030) |
| Real, set A (20,336) | SIRS + qSOFA, no model | 0.625 (0.615 to 0.635) | 0.033 (0.031 to 0.035) |
| Real, set B (20,000) | Model | 0.590 (0.576 to 0.603) | 0.018 (0.017 to 0.020) |
| Real, set B (20,000) | SIRS + qSOFA, no model | 0.653 (0.641 to 0.666) | 0.028 (0.025 to 0.031) |

An AUROC of 0.5 is chance. The AUPRC of a random score equals the share of septic hours, which is 0.018 over all 1,552,210 hours (2,932 patients with sepsis).

Alerts at the runtime's risk bands, all real patients:

| Threshold | Sensitivity | Specificity | PPV | Hours alerting | Challenge utility |
|---|---|---|---|---|---|
| 30 (MODERATE) | 0.658 | 0.494 | 0.023 | 51% | -0.139 |
| 70 (HIGH) | 0.594 | 0.555 | 0.024 | 45% | -0.105 |

At the HIGH band the model alerts in almost half of all hours, and about 1 alerting hour in 42 is septic. Utility is the Challenge's own score: 1 is the best possible timing, and 0 is a system that never alerts. The model scores below that.

The near-perfect score on generated data shows that the generated patients are too easy to separate, not that the model is good. The accuracy printed by `src/train_and_convert.py` has the same problem, and is also measured on the training rows.

Model: `imx8-compatible-sepsis.tflite`, SHA-256 `1f02b8e4c1cde97aeb5ff6073b7af7e639ec657bb5972f21fb09c907b67fced9`. Run on 2026-12-25.

## Method

`src/evaluate_model.py` scores every hour with the runtime's own `VitalBuffer`, `SepsisScorer` and `TFLiteModel`, so features, normalisation and int8 inference are the deployed ones.

- **Label:** `SepsisLabel`, which turns 1 six hours before the onset defined by the Challenge. The model is therefore scored on early detection.
- **Missing values:** the last earlier value is carried forward, never a later one. Until the first measurement, a fixed healthy value from `scripts/generate_sample_data.py` is used.
- **Contract ranges:** a value outside the telemetry contract range counts as not measured (794 values).
- **Feature window:** hourly rows, as in training. At runtime the same window holds 60 samples taken 10 seconds apart, so the trend and spread features mean something different on the device. Holding each hourly value constant, which mimics a 10-minute device window, gives an AUROC of 0.591 (0.584 to 0.598).
- **Baseline:** SIRS + qSOFA from the same filled values, computed as in training.
- **Confidence intervals:** 500 bootstrap resamples of whole patients, because the hours of one patient are not independent.

No threshold, constant or model was tuned on this data.

## Limits

- **Hourly data:** it cannot test the 10-second behaviour of the device.
- **Sparse labs:** in a sample of 4,000 patients, lactate was present in 2.7% of hours and white cell count in 6.4%. Restricting the evaluation to hours after a patient's first lactate result does not help: AUROC 0.548 for the model and 0.604 for the baseline.
- **No mental status:** the dataset has no such field, so qSOFA is scored 0 to 2, as in training.
- **Lactate unit:** the Challenge paper lists mg/dL, but the values (median 1.8 in the sample) only make sense as mmol/L, the contract unit. They are used unconverted.
- **Public training files only:** the Challenge's hidden test sets are not public, so these figures are not comparable with its leaderboard.

## Reproduce

Keep the data outside the repo. It is about 315 MB, and scoring took about 7 minutes on 4 cores.

```bash
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ ~/challenge-2019/training/
python src/evaluate_model.py --data-dir ~/challenge-2019/training --output artifacts/evaluation.json
```

The report holds aggregate metrics only. CI does not download the data; its tests use made-up patients.

## Data terms and credit

The [dataset page](https://physionet.org/content/challenge-2019/1.0.0/) states Creative Commons Attribution 4.0. The `LICENSE.txt` distributed with the files is the Open Database License (ODbL), which adds share-alike duties for republished data. This project stays within both:

- use the data for offline evaluation only, with credit
- never commit, publish or redistribute records or anything derived per patient
- never train a published model on it, and never send it over MQTT
- never try to identify a patient

Contains information from [Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). This project filled gaps in the data and computed the metrics above; the dataset authors do not endorse it.

- Reyna M, Josef C, Jeter R, Shashikumar S, Moody B, Westover MB, Sharma A, Nemati S, Clifford GD. *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (version 1.0.0). PhysioNet, 2019. [doi:10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857)
- Reyna MA, Josef CS, Jeter R, et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. Critical Care Medicine 2020;48(2):210-217. [doi:10.1097/CCM.0000000000004145](https://doi.org/10.1097/CCM.0000000000004145)
- Pollard T, Moody BE, Lehman L, et al. *PhysioNet as a global platform for biomedical research*. Nature Health 2026;1. [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z)

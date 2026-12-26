# Offline evaluation on real, de-identified patients

Educational result on public data. Not a clinical validation, and not evidence that the model is fit for any clinical use.

## Result

The current model, v6, was trained on the training set with the same inputs as v5. On the test set it met all three marks of the rule used to replace v5:

| Test set, 20,000 patients | SIRS + qSOFA | v5 | v6 | Rule |
|---|---|---|---|---|
| AUROC at the same hour of stay | 0.642 | 0.635 | 0.665 | Higher than both |
| AUROC overall | 0.653 | 0.668 | 0.695 | None |
| False alarm hours per patient per day | | 2.27 | 2.00 | No more than v5 |
| Patients with sepsis warned in the 12 hours before onset | | 52.7% | 54.2% | No fewer than v5 |

v6 is far from useful in practice: about 95% of its HIGH hours are false alarms.

**What the differences show.** These intervals were calculated after v6 was merged, from 1,000 resamples of the test set patients:

| Difference | Value (95% CI) | Reading |
|---|---|---|
| Same-hour AUROC, v6 minus v5 | +0.030 (0.019 to 0.042) | v6 ranks patients better than v5 |
| Same-hour AUROC, v6 minus SIRS + qSOFA | +0.023 (0.014 to 0.033) | A small lead over using no model |
| False alarm hours per patient per day, v6 minus v5 | -0.26 (-0.31 to -0.23) | Fewer false alarms |
| Patients with sepsis warned, v6 minus v5 | +1.5 points (-0.8 to +4.0) | **Not shown:** the gain could be chance |

**How far to trust the rule:**

- **The repo cannot prove that the rule came first.** The rule was written in private project notes 12 minutes before the scoring run. This repo first states it after the run, so a reader cannot check the order. The next rule should be committed before scoring.
- **The rule was easier than the one before it.** An earlier candidate with 24 hours of history ([#78](https://github.com/chaithubk/medtech-edge-analytics/pull/78), closed) had to lead the better of v5 and SIRS + qSOFA by 0.03 and warn at least 5 points more patients than v5. v6 misses both marks, with 0.023 and 1.5 points. #78 met both but was closed because it raised 29% more false alarm hours than v5.
- **The test set was not fresh.** v4, v5, the baseline, offline trials and #78 had already been scored on it, and the rule was chosen after those results were known.

The next section covers v5, which was trained on generated patients.

## Result of v5

v5 ranks septic hours better than adding up SIRS and qSOFA points, by a small margin.

**The margin disappears at the same hour of stay.** Compared only with patients at the same hour in intensive care, v5 and the baseline are level: 0.635 and 0.642 on the test set, difference -0.007 (95% CI -0.022 to 0.007). See [Time in intensive care is a shortcut](#time-in-intensive-care-is-a-shortcut).

The public dataset has two parts. This project calls `training_setA` the **training set**: it is used to compare settings, and from now on to train. It calls `training_setB` the **test set**: the rule is to score it once per final version.

| Data | Score | AUROC (95% CI) | AUPRC (95% CI) |
|---|---|---|---|
| **Test set, final check (20,000 patients)** | **Model v5** | **0.668 (0.654 to 0.683)** | **0.035 (0.032 to 0.040)** |
| Test set | SIRS + qSOFA, no model | 0.653 (0.641 to 0.666) | 0.028 (0.025 to 0.031) |
| Test set | Model v4 | 0.598 (0.586 to 0.610) | 0.019 (0.018 to 0.021) |
| Training set, used to choose v5 (20,336) | Model v5 | 0.637 (0.627 to 0.648) | 0.041 (0.038 to 0.044) |
| Training set | SIRS + qSOFA, no model | 0.625 (0.615 to 0.635) | 0.033 (0.031 to 0.035) |
| Training set | Model v4 | 0.584 (0.575 to 0.594) | 0.027 (0.026 to 0.029) |
| Both (40,336) | Model v5 | 0.653 (0.645 to 0.661) | 0.038 (0.036 to 0.041) |

An AUROC of 0.5 is chance. The AUPRC of a random score equals the share of septic hours: 0.022 in the training set, 0.014 in the test set and 0.018 over all 1,552,210 hours (2,932 patients with sepsis).

The intervals of v5 and the baseline overlap, so the difference was also resampled on the same patients: v5 leads by 0.016 AUROC on the test set (95% CI 0.004 to 0.026).

Alerts at the runtime's risk bands, both sets:

| Model | Threshold | Sensitivity | Specificity | PPV | Hours alerting | Challenge utility |
|---|---|---|---|---|---|---|
| v5 | 70 (HIGH) | 0.315 | 0.875 | 0.044 | 13% | 0.116 |
| v4 | 70 (HIGH) | 0.534 | 0.619 | 0.025 | 38% | -0.070 |
| v5 | 30 (MODERATE) | 0.863 | 0.261 | 0.021 | 74% | -0.312 |
| v4 | 30 (MODERATE) | 0.573 | 0.580 | 0.024 | 42% | -0.094 |

- **HIGH** is the band that raises an alarm. v5 raises it a third as often as v4, and catches fewer septic hours. Utility is the Challenge's own score: 1 is the best possible timing, and 0 is a system that never alerts. v5 is the first version above 0.
- **MODERATE** says little about an intensive care patient: three quarters of their hours reach it. v5 learned from equal numbers of patients with and without sepsis, so an average intensive care patient scores near 50.

## Method

`src/evaluate_model.py` scores every hour with the runtime's own `VitalBuffer`, `SepsisScorer` and `TFLiteModel`, so features, normalisation and int8 inference are the deployed ones.

- **Label:** `SepsisLabel`, which turns 1 six hours before the onset defined by the Challenge. The model is therefore scored on early detection.
- **Missing values:** the last earlier value is carried forward, never a later one. Until the first measurement, a fixed healthy value is used.
- **Contract ranges:** a value outside the telemetry contract range counts as not measured.
- **Feature window:** the current hour's values held constant. That is what the device's 10-minute window contains when vitals are known once an hour.
- **Baseline:** SIRS + qSOFA from the same filled values.
- **Same-hour AUROC, early warning and false alarms:** the report also gives the AUROC at the same hour of stay, the share of patients with sepsis who get a HIGH score in the 12 hours before onset, and the HIGH hours per day of patients without sepsis.
- **Confidence intervals:** 500 bootstrap resamples of whole patients, because the hours of one patient are not independent.

### How real patients influenced v5

No real record was used to train it. The training set did guide it: its summary figures were looked at, and about 25 settings of the generated patients and the network were compared on it before one was chosen. So the training set score is optimistic.

The test set was scored once with v5, after it was fixed. It is not a perfectly clean test: v4 and the baseline had been scored on it earlier.

## Time in intensive care is a shortcut

In this dataset, patients who stay longer are far more likely to be labelled septic, because of how it was built. Time in intensive care alone scores as well as v5. Same-hour AUROC removes that advantage: it compares septic and non-septic patients only at the same hour of stay, so time alone scores 0.5. Use it next to the overall AUROC when judging a version.

## Limits

- **Hourly data:** it cannot test the 10-second behaviour of the device.
- **Sparse labs:** in a sample of 4,000 patients, lactate was present in 2.7% of hours and white cell count in 6.4%. In the hours after a patient's first lactate result, v5 scores 0.611 and the baseline 0.604.
- **No mental status:** the dataset has no such field, so qSOFA is scored 0 to 2.
- **Lactate unit:** the Challenge paper lists mg/dL, but the values (median 1.8 in the sample) only make sense as mmol/L, the contract unit. They are used unconverted.
- **Little headroom in these inputs:** as a reference, a gradient-boosted model trained directly on half of the training set reached 0.69 on the other half with the same vitals and labs. It could partly tell which patients had a lactate test ordered, so the real headroom is smaller. It is not shipped.
- **Public training files only:** the Challenge's hidden test sets are not public, so these figures are not comparable with its leaderboard.

## Reproduce

Keep the data outside the repo. It is about 315 MB, and scoring takes about 5 minutes on 4 cores.

```bash
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ ~/challenge-2019/training/
python src/evaluate_model.py --data-dir ~/challenge-2019/training --output artifacts/evaluation.json
```

The report holds aggregate metrics only. Pull request and `main` checks do not download the data; their tests use made-up patients.

## Data terms and credit

The [dataset page](https://physionet.org/content/challenge-2019/1.0.0/) states Creative Commons Attribution 4.0. The `LICENSE.txt` distributed with the files is the Open Database License (ODbL), which adds share-alike duties for republished data. Both allow reuse with credit. This project follows both:

- use the data for offline training and evaluation only, with credit
- never commit, publish or redistribute records or anything derived per patient; a trained model and aggregate figures may be published
- train and compare settings on the training set only, and keep the test set for one final score per version
- publish the training code with any model trained on these records, and credit the dataset next to the model
- download them in CI only in the manually started training workflow, and delete them before the run uploads anything: no cache, no artifact, no patient rows in logs
- never send the records over MQTT
- never try to identify a patient

Contains information from [Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). This project filled gaps in the data and computed the metrics above; the dataset authors do not endorse it.

- Reyna M, Josef C, Jeter R, Shashikumar S, Moody B, Westover MB, Sharma A, Nemati S, Clifford GD. *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019* (version 1.0.0). PhysioNet, 2019. [doi:10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857)
- Reyna MA, Josef CS, Jeter R, et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. Critical Care Medicine 2020;48(2):210-217. [doi:10.1097/CCM.0000000000004145](https://doi.org/10.1097/CCM.0000000000004145)
- Pollard T, Moody BE, Lehman L, et al. *PhysioNet as a global platform for biomedical research*. Nature Health 2026;1. [doi:10.1038/s44360-026-00096-z](https://doi.org/10.1038/s44360-026-00096-z)

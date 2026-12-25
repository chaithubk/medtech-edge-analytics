# Training Data Setup

The shipped model is trained on generated data only. No patient recordings are used, stored or needed for training.

## Generate the data and train

```bash
pip install -r requirements-train.txt
python src/train_pipeline.py --note "what changed and why"
```

This generates 25 healthy and 20 sepsis series of random numbers, trains, exports, scores and records the model. [docs/model-history.md](docs/model-history.md) explains each step.

The generated files use the column names and pipe-separated layout of the PhysioNet/CinC Challenge 2019 files. They contain none of its data, although the output folder is named `data/physionet_sample/`.

## Real patient datasets are not training data

Do not add patient recordings to the repo, the training pipeline or a published model:

- **PhysioNet/CinC Challenge 2019:** de-identified data from real patients. Allowed for offline evaluation only, under the terms in [docs/real-patient-evaluation.md](docs/real-patient-evaluation.md).
- **MIMIC-IV:** real patients, available only to credentialed users under a data use agreement. Not used here.

`src/load_dataset.py` can still pick up files in `data/raw_physionet/`. Leave that folder empty, and keep evaluation data outside the repo.

## Troubleshooting

- **Only one class in the dataset:** `scripts/generate_sample_data.py` must produce both healthy and sepsis patients.

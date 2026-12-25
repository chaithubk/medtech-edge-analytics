# Training Data Setup

The shipped model is trained on generated data only. No patient recordings are used, stored or needed for training.

## Generate the data and train

```bash
pip install -r requirements-train.txt
python scripts/generate_sample_data.py --seed 42   # 25 healthy and 20 sepsis series, random numbers
python src/process_fallback.py                     # writes data/processed/dataset.csv
python src/train_and_convert.py                    # trains and exports the LiteRT model
```

`.github/workflows/synthea_sepsis_pipeline.yml` runs the same steps and also generates Synthea records.

The generated files use the column names and pipe-separated layout of the PhysioNet/CinC Challenge 2019 files. They contain none of its data, although the output folder is named `data/physionet_sample/`.

## Real patient datasets are not training data

Do not add patient recordings to the repo, the training pipeline or a published model:

- **PhysioNet/CinC Challenge 2019:** de-identified data from real patients. Allowed for offline evaluation only, under the terms in [docs/real-patient-evaluation.md](docs/real-patient-evaluation.md).
- **MIMIC-IV:** real patients, available only to credentialed users under a data use agreement. Not used here.

`src/load_dataset.py` can still pick up files in `data/raw_physionet/`. Leave that folder empty, and keep evaluation data outside the repo.

## Troubleshooting

- **"No dataset available!":** run the generate and process steps above first.
- **Only one class in the dataset:** the generated files are missing, so run `scripts/generate_sample_data.py` again.

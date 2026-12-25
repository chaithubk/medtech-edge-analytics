# Training Data Setup

The shipped model is trained on generated data only. No patient recordings are used, stored or needed for training.

## Generate the data and train

```bash
pip install -r requirements-train.txt
python src/train_pipeline.py --note "what changed and why"
```

This generates 20,000 patients from random numbers, trains, exports, scores and records the model. `src/generated_patients.py` describes the patients, and [docs/model-history.md](docs/model-history.md) explains each step.

## Real patient datasets are not training data

Do not add patient recordings to the repo, the training pipeline or a published model:

- **PhysioNet/CinC Challenge 2019:** de-identified data from real patients. Allowed for offline evaluation only, under the terms in [docs/real-patient-evaluation.md](docs/real-patient-evaluation.md).
- **MIMIC-IV:** real patients, available only to credentialed users under a data use agreement. Not used here.

Keep evaluation data outside the repo.

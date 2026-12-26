# Training Data Setup

The shipped model, v5, is trained on generated data only. Later versions may also be trained on the public dataset below. Vitals sent over MQTT are always synthetic.

## Generate the data and train

```bash
pip install -r requirements-train.txt
python src/train_pipeline.py --note "what changed and why"
```

This generates 20,000 patients from random numbers, trains, exports, scores and records the model. `src/generated_patients.py` describes the patients, and [docs/model-history.md](docs/model-history.md) explains each step.

## Real patient datasets

Training on real records runs locally or in the manually started training workflow, never in the service. Never add the records to the repo, an image, a CI cache or a CI artifact:

- **PhysioNet/CinC Challenge 2019:** de-identified data from real patients. Allowed for offline training and evaluation, under the terms in [docs/real-patient-evaluation.md](docs/real-patient-evaluation.md).
- **MIMIC-IV:** real patients, available only to credentialed users under a data use agreement. Not used here.

Keep the data outside the repo.

# Training Data Setup

The shipped model, v5, is trained on generated data only. The training code now uses the public dataset below, so the next version will be trained on it. Vitals sent over MQTT are always synthetic.

## Train

The **Train Sepsis Model** workflow downloads the training set to a temporary folder, trains, deletes the records and opens a pull request with the new model. To do the same locally:

```bash
pip install -r requirements-train.txt
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/training_setA/ ~/challenge-2019/training/training_setA/
python src/train_pipeline.py --data-dir ~/challenge-2019/training --note "what changed and why"
```

[docs/model-history.md](docs/model-history.md) explains each step. `src/generated_patients.py` generates the patients that the exported model is checked with.

## Real patient datasets

Training on real records runs locally or in the manually started training workflow, never in the service. Never add the records to the repo, an image, a CI cache or a CI artifact:

- **PhysioNet/CinC Challenge 2019:** de-identified data from real patients. Allowed for offline training and evaluation, under the terms in [docs/real-patient-evaluation.md](docs/real-patient-evaluation.md).
- **MIMIC-IV:** real patients, available only to credentialed users under a data use agreement. Not used here.

Keep the data outside the repo.

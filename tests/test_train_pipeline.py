"""Tests for the one-command training pipeline and the model history."""

import json
import shutil

import numpy as np
import pytest

import src.train_pipeline as tp
from src.evaluate_model import evaluate

HISTORY = json.loads((tp.REPO / "models/history.json").read_text("utf-8"))
SHIPPED = tp.REPO / "models" / tp.MODEL_NAME
DATA = ["--data-dir", "unused"]


GENERATED = {
    "patients": 5000,
    "auroc": 0.99,
    "baseline_auroc": 0.6,
    "same_hour_auroc": 0.99,
    "baseline_same_hour_auroc": 0.6,
    "hours_alerting_high": 0.25,
    "ppv_high": 0.05,
}


def _report(checksum, auroc=0.7, baseline=0.6):
    alarms = {"false_alarm_hours_per_day": 1.234, "warned_before_onset": 0.6}
    thresholds = {"70": {"hours_alerting": 0.25, "ppv": 0.05, **alarms}}
    scores = {
        "model": {"auroc": auroc, "same_hour_auroc": auroc, "thresholds": thresholds},
        "sirs_qsofa": {"auroc": baseline, "same_hour_auroc": baseline},
    }
    group = {"patients": 1234, "scores": scores}
    return {"model_sha256": checksum, "groups": {tp.TEST_SITE: group}}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    (root / "docs").mkdir()
    shutil.copy(tp.REPO / "models/history.json", root / "models")
    shutil.copy(tp.REPO / "docs/model-history.md", root / "docs")
    shutil.copy(SHIPPED, root / "models")
    return root


@pytest.fixture
def fake_training(monkeypatch):
    """Replace the slow training step; the returned dict holds the model bytes."""
    trained = {"bytes": SHIPPED.read_bytes() + b"\0"}

    def train(workdir, _data_dir):
        (workdir / "models").mkdir()
        path = workdir / "models" / tp.MODEL_NAME
        path.write_bytes(trained["bytes"])
        return path

    monkeypatch.setattr(tp, "train", train)
    monkeypatch.setattr(tp, "score_holdout", lambda *_: GENERATED)
    return trained


def test_shipped_model_is_the_latest_recorded_version():
    assert tp._checksum(SHIPPED) == HISTORY[-1]["sha256"]
    assert [p.name for p in (tp.REPO / "models").glob("*.tflite")] == [tp.MODEL_NAME]
    assert [e["version"] for e in HISTORY] == list(range(1, len(HISTORY) + 1))


def test_history_page_matches_the_record():
    page = (tp.REPO / "docs/model-history.md").read_text("utf-8")
    assert tp.update_page(page, HISTORY) == page


def test_training_records_a_version_and_installs_the_model(
    repo, fake_training, monkeypatch, tmp_path
):
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert tp.main(["--note", "wider | overlap\nof patients", *DATA], repo) == 0

    history = json.loads((repo / "models/history.json").read_text())
    entry = history[-1]
    assert history[:-1] == HISTORY
    assert entry["change"] == "wider | overlap of patients"
    assert entry["real"] is None
    assert tp._checksum(repo / "models" / tp.MODEL_NAME) == entry["sha256"]
    page = (repo / "docs/model-history.md").read_text()
    assert f"**Current model: v{entry['version']}.** It has not been scored" in page
    assert "wider \\| overlap of patients | 0.990 | not run | not run | not run |" in page
    assert outputs.read_text() == f"version={entry['version']}\n"


def test_identical_model_is_not_recorded(repo, fake_training, monkeypatch, tmp_path):
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    fake_training["bytes"] = SHIPPED.read_bytes()
    assert tp.main(["--note", "no change", *DATA], repo) == 0
    assert json.loads((repo / "models/history.json").read_text()) == HISTORY
    assert outputs.read_text() == "version=\n"


def test_failed_training_leaves_the_shipped_model(repo, monkeypatch):
    def fail(*_, **__):
        raise tp.subprocess.CalledProcessError(1, "train")

    monkeypatch.setattr(tp.subprocess, "run", fail)
    with pytest.raises(tp.subprocess.CalledProcessError):
        tp.main(["--note", "x", *DATA], repo)
    assert tp._checksum(repo / "models" / tp.MODEL_NAME) == HISTORY[-1]["sha256"]


def test_real_report_goes_to_the_matching_version(repo, tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report(HISTORY[-1]["sha256"])))
    assert tp.main(["--add-real-report", str(report)], repo) == 0
    page = (repo / "docs/model-history.md").read_text()
    assert "On the 1,234 patients of the test set it scores 0.700 at the same hour" in page
    assert "with no model, scores 0.600." in page

    report.write_text(json.dumps(_report("unknown")))
    with pytest.raises(ValueError, match="No version"):
        tp.main(["--add-real-report", str(report)], repo)

    training_only = _report(HISTORY[-1]["sha256"])
    training_only["groups"] = {"training_setA": training_only["groups"][tp.TEST_SITE]}
    report.write_text(json.dumps(training_only))
    with pytest.raises(ValueError, match="only the test set"):
        tp.main(["--add-real-report", str(report)], repo)


def test_comparison_applies_the_rule_for_replacing_a_model(capsys):
    def version(number, auroc, alarms, warned):
        real = {**GENERATED, "same_hour_auroc": auroc}
        real |= {"false_alarm_hours_per_day": alarms, "warned_before_onset": warned}
        return {"version": number, "real": real}

    old = version(1, 0.65, 2.0, 0.5)
    better = tp.render_comparison([old, version(2, 0.66, 2.0, 0.5)])
    assert better.count("| Met |") == 3
    assert "| 0.600 | 0.650 | 0.660 |" in better
    worse = tp.render_comparison([old, version(2, 0.65, 2.1, 0.49)])
    assert worse.count("**Not met**") == 3
    assert "Do not merge" in tp.render_comparison([old, {"version": 2, "real": None}])
    assert "no complete" in tp.render_comparison([{"version": 1, "real": None}, old])

    assert tp.main(["--compare"]) == 0
    assert f"v{HISTORY[-1]['version']}" in capsys.readouterr().out


def test_note_and_data_are_required(repo):
    for args in (DATA, ["--note", "  ", *DATA], ["--note", "x"]):
        with pytest.raises(SystemExit):
            tp.main(args, repo)


def _write_made_up_patients(folder, patients=120, hours=30):
    """Write random patients in the dataset's file format; every second one becomes ill."""
    rng = np.random.default_rng(0)
    folder.mkdir(parents=True)
    well = np.array([80, 97, 36.8, 120, 70, 17, 9, 1.5])
    change = np.array([35, -6, 1.8, -30, -20, 10, 8, 3])
    for i in range(patients):
        ill = np.zeros(hours)
        if i % 2:
            ill = np.clip((np.arange(hours) - rng.integers(0, 15)) / 10, 0, 1)
        values = well + ill[:, None] * change + rng.normal(0, 0.1, (hours, 8)) * np.abs(change)
        cells = np.where(rng.random((hours, 8)) < 0.2, "NaN", values.round(1).astype(str))
        rows = [
            "|".join([*row, str(int(x > 0.3)), str(hour)])
            for hour, (row, x) in enumerate(zip(cells, ill), 1)
        ]
        header = "HR|O2Sat|Temp|SBP|DBP|Resp|WBC|Lactate|SepsisLabel|ICULOS"
        (folder / f"p{i:03}.psv").write_text("\n".join([header, *rows]) + "\n")


def test_full_training_run(repo, tmp_path):
    """Real training on made-up patients; runs in the Training Export CI job."""
    pytest.importorskip("keras")
    pytest.importorskip("litert_quantizer")
    _write_made_up_patients(tmp_path / "data" / "training_setA")
    args = ["--note", "end-to-end check", "--data-dir", str(tmp_path / "data")]
    assert tp.main(args, repo) == 0
    entry = json.loads((repo / "models/history.json").read_text())[-1]
    assert entry["change"] == "end-to-end check"
    assert entry["generated"]["patients"] == tp.HOLDOUT_PATIENTS
    # The made-up patients are easy to tell apart, so a model that learned must do it.
    report = evaluate(tmp_path / "data", str(repo / "models" / tp.MODEL_NAME), bootstrap=0)
    assert report["groups"]["all"]["scores"]["model"]["same_hour_auroc"] > 0.9

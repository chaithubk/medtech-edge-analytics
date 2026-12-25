"""Tests for the one-command training pipeline and the model history."""

import json
import shutil

import pytest

import src.train_pipeline as tp

HISTORY = json.loads((tp.REPO / "models/history.json").read_text("utf-8"))
SHIPPED = tp.REPO / "models" / tp.MODEL_NAME


def _report(checksum, auroc=0.7, baseline=0.6):
    thresholds = {"70": {"hours_alerting": 0.25, "ppv": 0.05}}
    scores = {
        "model": {"auroc": auroc, "thresholds": thresholds},
        "sirs_qsofa": {"auroc": baseline},
    }
    return {"model_sha256": checksum, "groups": {"all": {"patients": 1234, "scores": scores}}}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "models").mkdir(parents=True)
    (root / "docs").mkdir()
    shutil.copy(tp.REPO / "models/history.json", root / "models")
    shutil.copy(tp.REPO / "docs/model-history.md", root / "docs")
    for name in (tp.MODEL_NAME, *tp.ALIAS_NAMES):
        shutil.copy(SHIPPED, root / "models" / name)
    return root


@pytest.fixture
def fake_training(monkeypatch):
    """Replace the slow training step; the returned dict holds the model bytes."""
    trained = {"bytes": SHIPPED.read_bytes() + b"\0"}

    def train(workdir):
        (workdir / "models").mkdir()
        path = workdir / "models" / tp.MODEL_NAME
        path.write_bytes(trained["bytes"])
        return path

    monkeypatch.setattr(tp, "train", train)
    monkeypatch.setattr(tp, "score_holdout", lambda *_: tp.summarize_group(_report("x", 0.99)))
    return trained


def test_shipped_models_are_the_latest_recorded_version():
    for name in (tp.MODEL_NAME, *tp.ALIAS_NAMES):
        assert tp._checksum(tp.REPO / "models" / name) == HISTORY[-1]["sha256"]
    assert [e["version"] for e in HISTORY] == list(range(1, len(HISTORY) + 1))


def test_history_page_matches_the_record():
    page = (tp.REPO / "docs/model-history.md").read_text("utf-8")
    assert tp.update_page(page, HISTORY) == page


def test_training_records_a_version_and_installs_the_model(
    repo, fake_training, monkeypatch, tmp_path
):
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    assert tp.main(["--note", "wider | overlap\nof patients"], repo) == 0

    history = json.loads((repo / "models/history.json").read_text())
    entry = history[-1]
    assert history[:-1] == HISTORY
    assert entry["change"] == "wider | overlap of patients"
    assert entry["real"] is None
    for name in (tp.MODEL_NAME, *tp.ALIAS_NAMES):
        assert tp._checksum(repo / "models" / name) == entry["sha256"]
    page = (repo / "docs/model-history.md").read_text()
    assert f"**Current model: v{entry['version']}.** It has not been scored" in page
    assert "wider \\| overlap of patients | 0.990 | not run | not run |" in page
    assert outputs.read_text() == f"version={entry['version']}\n"


def test_identical_model_is_not_recorded(repo, fake_training, monkeypatch, tmp_path):
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    fake_training["bytes"] = SHIPPED.read_bytes()
    assert tp.main(["--note", "no change"], repo) == 0
    assert json.loads((repo / "models/history.json").read_text()) == HISTORY
    assert outputs.read_text() == "version=\n"


def test_failed_training_leaves_the_shipped_model(repo, monkeypatch):
    def fail(*_, **__):
        raise tp.subprocess.CalledProcessError(1, "train")

    monkeypatch.setattr(tp.subprocess, "run", fail)
    with pytest.raises(tp.subprocess.CalledProcessError):
        tp.main(["--note", "x"], repo)
    assert tp._checksum(repo / "models" / tp.MODEL_NAME) == HISTORY[-1]["sha256"]


def test_real_report_goes_to_the_matching_version(repo, tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report(HISTORY[-1]["sha256"])))
    assert tp.main(["--add-real-report", str(report)], repo) == 0
    page = (repo / "docs/model-history.md").read_text()
    assert "On 1,234 real patients it scores 0.700" in page
    assert "so the model beats the baseline" in page

    report.write_text(json.dumps(_report("unknown")))
    with pytest.raises(ValueError, match="No version"):
        tp.main(["--add-real-report", str(report)], repo)


def test_note_is_required(repo):
    for args in ([], ["--note", "  "]):
        with pytest.raises(SystemExit):
            tp.main(args, repo)


def test_holdout_patients_differ_from_training_patients():
    assert tp.HOLDOUT_SEED != tp.RANDOM_SEED


def test_full_training_run(repo):
    """Real training; runs in the Training Export CI job (requirements-train.txt)."""
    pytest.importorskip("keras")
    pytest.importorskip("litert_quantizer")
    # Training is repeatable, so forget the current version or nothing new is recorded.
    (repo / "models/history.json").write_text(json.dumps(HISTORY[:-1]))
    assert tp.main(["--note", "end-to-end check"], repo) == 0
    entry = json.loads((repo / "models/history.json").read_text())[-1]
    assert entry["change"] == "end-to-end check"
    assert entry["generated"]["patients"] == tp.HOLDOUT_PATIENTS
    assert entry["generated"]["auroc"] > 0.7

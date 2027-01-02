"""The same windows must score the same on the device runtime and the container runtime.

Until device-os #135 moves the device to Python 3.14 and NumPy 2, the device runs Python
3.12 with numpy 1.26 and the image runs Python 3.14 with numpy 2. CI runs this test on both,
against scores stored from one run, so a difference in feature engineering or inference
between the two fails here. The windows are committed, not generated, so a change in
numpy's random streams cannot move them. After a model change, run
``python scripts/score_windows.py --write``.
"""

import json

import pytest

from scripts import score_windows


@pytest.fixture(scope="module")
def expected():
    return json.loads(score_windows.EXPECTED.read_text(encoding="utf-8"))


def test_expected_scores_belong_to_the_committed_model(expected):
    hint = "models/sepsis_model.tflite changed: run python scripts/score_windows.py --write"
    assert expected["model_sha256"] == score_windows.model_sha256(), hint


def test_windows_cover_low_and_high_risk(expected):
    scores = expected["scores"]
    assert len(scores) == 100
    assert min(scores) < 0.3 and max(scores) > 0.7


def test_scores_match_the_stored_scores(expected):
    scores = score_windows.score_all()
    pairs = enumerate(zip(expected["scores"], scores))
    differ = [(i, want, got) for i, (want, got) in pairs if want != got]
    assert len(scores) == len(expected["scores"])
    assert differ == [], f"{len(differ)} of {len(scores)} windows score differently: {differ[:5]}"

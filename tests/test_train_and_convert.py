"""Tests for the training steps that need no TensorFlow."""

import numpy as np
import pytest

import src.train_and_convert as tc
from src.evaluate_model import COLUMNS

FIELDS = [field for field, _ in COLUMNS.values()]


def _relu_logit(weights, X):
    for i in range(0, len(weights) - 2, 2):
        X = np.maximum(X @ weights[i] + weights[i + 1], 0)
    return X @ weights[-2] + weights[-1]


def test_merged_network_gives_the_mean_logit():
    rng = np.random.default_rng(0)
    shapes = [(6, 4), (4,), (4, 3), (3,), (3, 1), (1,)]
    networks = [[rng.normal(size=s) for s in shapes] for _ in range(3)]
    X = rng.normal(size=(50, 6))
    mean = np.mean([_relu_logit(n, X) for n in networks], axis=0)
    np.testing.assert_allclose(_relu_logit(tc.merge_networks(networks), X), mean, atol=1e-5)


def test_unmeasured_values_come_from_other_patients():
    """A fixed value would tell the model that the test was not ordered."""
    known = [{f: float(i) for f in FIELDS} for i in range(1, 21)]
    never = [{**known[0], "lactate": float("nan")} for _ in range(200)]
    drawn = [d["lactate"] for d in tc._draw_unmeasured(known + never)]
    assert set(drawn) <= set(range(1, 21))
    assert len(set(drawn[20:])) > 10
    assert drawn == [d["lactate"] for d in tc._draw_unmeasured(known + never)]


def test_a_patient_is_in_one_fold_and_sepsis_is_spread():
    patient = np.repeat(np.arange(100), 5)
    labels = (patient < 20).astype(int)
    fold = tc.patient_folds(labels, patient)
    assert all(len(set(fold[patient == p])) == 1 for p in range(100))
    for i in range(tc.NETWORKS):
        assert labels[fold == i].sum() == 20 / tc.NETWORKS * 5


class _FakeModel:
    """Last layer only: one input, which is the logit."""

    def __init__(self):
        self.weights = [np.array([[1.0]]), np.array([0.0])]
        self.layers = [self]

    def get_weights(self):
        return self.weights

    def set_weights(self, weights):
        self.weights = weights

    def predict(self, X, **_):
        return 1 / (1 + np.exp(-(X @ self.weights[0] + self.weights[1])))


def test_risk_bands_hold_the_chosen_share_of_quiet_hours():
    X = np.random.default_rng(1).normal(-2, 0.7, (10_000, 1))
    model = _FakeModel()
    before = model.predict(X).ravel().argsort()
    tc.set_risk_bands(model, X)
    scores = model.predict(X).ravel()
    assert (scores >= 0.7).mean() == pytest.approx(tc.HIGH_SHARE, abs=0.002)
    assert (scores >= 0.3).mean() == pytest.approx(1 - tc.LOW_SHARE, abs=0.002)
    np.testing.assert_array_equal(before, scores.argsort())


def test_missing_training_set_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        tc.load_training_set(tmp_path)

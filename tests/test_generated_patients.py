"""Tests for the generated patients."""

import numpy as np

import src.generated_patients as gp
from src.inference.vital_buffer import MODEL_INPUT_RANGES


def _vital(**changes):
    normal = {"temperature": 37.0, "hr": 70, "respiratory_rate": 16, "wbc": 7.0, "bp_sys": 120}
    return {**normal, **changes}


def _features(patients, seed):
    windows, labels = gp.generate_windows(patients, seed)
    return np.concatenate([w.get_all_features() for w in windows]), labels


def test_clinical_scores_at_their_limits():
    assert gp.sirs_score(_vital()) == gp.qsofa_score(_vital()) == 0
    assert gp.sirs_score(_vital(temperature=38.1, hr=91, respiratory_rate=21, wbc=12.1)) == 4
    assert gp.sirs_score(_vital(temperature=35.9, wbc=3.9)) == 2
    assert gp.sirs_score(_vital(temperature=38.0, hr=90, respiratory_rate=20, wbc=12.0)) == 0
    assert gp.qsofa_score(_vital(respiratory_rate=22, bp_sys=100)) == 2


def test_same_seed_gives_the_same_patients():
    (first, labels), (again, _), (other, _) = (_features(40, seed) for seed in (3, 3, 4))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert labels.sum() == 20


def test_windows_look_like_device_windows():
    windows, _ = gp.generate_windows(300, seed=1)
    lengths = [len(w.get_history()) for w in windows]
    assert min(lengths) >= gp.MIN_SAMPLES and max(lengths) <= gp.WINDOW_SAMPLES
    for window in windows:
        for vital in window.get_history():
            for field, value in vital.items():
                low, high = MODEL_INPUT_RANGES[field]
                assert low <= value <= high, (field, value)


def test_groups_overlap():
    """Patients that one vital sign separates cleanly are too easy a check."""
    X, labels = _features(2000, seed=2)
    heart_rate = X[:, 0]
    assert heart_rate[labels == 1].mean() > heart_rate[labels == 0].mean()
    slowest_septic = np.quantile(heart_rate[labels == 1], 0.25)
    assert (heart_rate[labels == 0] > slowest_septic).mean() > 0.3

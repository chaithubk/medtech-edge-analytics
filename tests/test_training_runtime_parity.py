"""Training features must match the runtime VitalBuffer feature vector (CLAUDE.md invariant)."""

import numpy as np
import pandas as pd
import pytest

tc = pytest.importorskip("src.train_and_convert")

from src.inference.vital_buffer import VitalBuffer  # noqa: E402


def _series(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "patient_id": ["p1"] * n,
            "timestamp": list(range(n)),
            "hr": 80 + rng.normal(0, 5, n).cumsum() / 4,
            "bp_sys": 120 + rng.normal(0, 3, n),
            "bp_dia": 80 + rng.normal(0, 2, n),
            "o2_sat": 97 + rng.normal(0, 0.5, n),
            "temperature": 37 + rng.normal(0, 0.2, n),
            "respiratory_rate": 16 + rng.normal(0, 1, n),
            "wbc": [7.5] * n,
            "lactate": 1 + rng.normal(0, 0.1, n),
            "creatinine": [1.0] * n,
            "sirs_score": rng.integers(0, 3, n),
            "qsofa_score": rng.integers(0, 2, n),
            "sepsis": [0] * n,
        }
    )


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    path = tmp_path / "dataset.csv"
    monkeypatch.setattr(tc, "DATASET_PATH", path)
    monkeypatch.setattr(tc, "PROCESSED_DIR", tmp_path)
    return path


def test_rolling_features_match_vital_buffer(dataset):
    df = _series(90)
    df.to_csv(dataset, index=False)

    _, X, y = tc.load_dataset()

    assert X.shape == (90, tc.RUNTIME_FEATURE_COUNT)
    assert y.sum() == 0
    buf = VitalBuffer(size=360)
    for rec in df.drop(columns=["patient_id", "sepsis"]).to_dict("records"):
        buf.add_vital(rec)
    runtime = buf.get_all_features().reshape(-1)
    assert runtime.shape[0] == X.shape[1]
    np.testing.assert_allclose(X[-1], runtime, rtol=1e-4, atol=1e-4)


def test_snapshot_dataset_uses_legacy_columns(dataset):
    pd.DataFrame({"hr": [80.0, 90.0], "bp_sys": [120.0, 110.0]}).to_csv(dataset, index=False)
    _, X, y = tc.load_dataset()
    assert X.shape == (2, 2)
    assert list(y) == [0, 0]


def test_missing_dataset_without_sources_raises(dataset, monkeypatch):
    monkeypatch.chdir(dataset.parent)
    with pytest.raises(FileNotFoundError, match="could not load"):
        tc.load_dataset()


def test_calibration_data_is_one_float32_batch():
    X = np.ones((70, tc.RUNTIME_FEATURE_COUNT), dtype=np.float64)
    data = tc.calibration_data(X, "keras_tensor")
    assert list(data) == [tc.EXPORT_SIGNATURE]
    (sample,) = data[tc.EXPORT_SIGNATURE]
    assert sample["keras_tensor"].shape == (70, tc.RUNTIME_FEATURE_COUNT)
    assert sample["keras_tensor"].dtype == np.float32


def test_build_model_input_shape():
    pytest.importorskip("keras")
    model = tc.build_model(tc.RUNTIME_FEATURE_COUNT)
    assert model.input_shape == (None, tc.RUNTIME_FEATURE_COUNT)
    assert model.output_shape == (None, 1)

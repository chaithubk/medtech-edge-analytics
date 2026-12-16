"""Tests for the offline training data preparation scripts."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import load_dataset  # noqa: E402
import process_fallback as pf  # noqa: E402

_PSV_HEADER = "HR|SBP|DBP|O2Sat|Temp|Resp|WBC|Lactate|Creatinine|SepsisLabel"


def _write_psv(path: Path, rows):
    path.write_text(_PSV_HEADER + "\n" + "\n".join("|".join(map(str, r)) for r in rows) + "\n")


@pytest.fixture
def sample_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "physionet_sample" / "training_setA"
    d.mkdir(parents=True)
    _write_psv(d / "p001.psv", [[80, 120, 80, 98, 37.0, 16, 7.5, 1.0, 0.9, 0]] * 3)
    _write_psv(
        d / "p002.psv",
        [
            [120, 90, 55, 91, 39.0, 26, 15.0, 4.0, 2.0, 1],
            [125, "", 50, 90, 39.2, 28, 16, 4.2, 2.1, 1],
        ],
    )
    (d / "p003.psv").write_text(_PSV_HEADER + "\n")
    (d / "p004.psv").write_text("garbage\n1\n")
    return tmp_path


def test_scores():
    assert pf.compute_sirs({"temperature": 39, "hr": 100, "respiratory_rate": 25, "wbc": 2}) == 4
    assert pf.compute_sirs({}) == 0
    assert pf.compute_qsofa({"respiratory_rate": 22, "bp_sys": 100}) == 2
    assert pf.compute_qsofa({}) == 0


def test_process_sample_data_keeps_time_series(sample_dir, capsys):
    df = pf.process_sample_data()
    assert set(df["patient_id"]) == {"p001", "p002"}
    assert len(df) == 5
    assert df.loc[df["patient_id"] == "p002", "sepsis"].eq(1).all()
    assert "Failed to parse p004.psv" in capsys.readouterr().out


def test_process_sample_data_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert pf.process_sample_data() is None
    (tmp_path / "data" / "physionet_sample" / "training_setA").mkdir(parents=True)
    assert pf.process_sample_data() is None


def test_process_sample_data_no_valid_records(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "data" / "physionet_sample" / "training_setA"
    d.mkdir(parents=True)
    (d / "empty.psv").write_text(_PSV_HEADER + "\n")
    assert pf.process_sample_data() is None


def test_merge_with_synthea_variants(sample_dir):
    df = pf.process_sample_data()
    assert pf.merge_with_synthea(df) is df

    out = Path("data/processed/dataset.csv")
    out.parent.mkdir(parents=True)
    pd.DataFrame({"hr": [0.1], "sepsis": [0]}).to_csv(out, index=False)
    assert pf.merge_with_synthea(df) is df

    prior = df.copy()
    prior["patient_id"] = prior["patient_id"] + "-old"
    pd.concat([prior, df]).drop(columns=["lactate"]).to_csv(out, index=False)
    merged = pf.merge_with_synthea(df)
    assert len(merged) == 2 * len(df)
    assert merged["lactate"].notna().all()

    out.write_text("\x00not,a\ncsv")
    assert pf.merge_with_synthea(df) is df


def test_main_writes_imputed_dataset(sample_dir):
    assert pf.main() is True
    df = pd.read_csv("data/processed/dataset.csv")
    assert df["bp_sys"].notna().all()
    assert df["patient_id"].nunique() == 2


def test_main_fails_without_samples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert pf.main() is False


def test_load_dataset_raises_without_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="No dataset available"):
        load_dataset.load_dataset()


def test_load_dataset_prefers_physionet_then_falls_back(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw_physionet").mkdir(parents=True)
    (tmp_path / "data" / "raw_physionet" / "a.csv").write_text("x\n")
    fhir = tmp_path / "data" / "raw_fhir" / "fhir"
    fhir.mkdir(parents=True)
    (fhir / "b.json").write_text("{}")

    frame = pd.DataFrame({"sepsis": [0, 1]})
    fake_phys = type(sys)("load_physionet_data")
    fake_phys.load_physionet_to_dataframe = lambda: (frame, {})
    fake_phys.apply_imputation_and_scaling = lambda df: (df, None)
    monkeypatch.setitem(sys.modules, "load_physionet_data", fake_phys)
    df, source = load_dataset.load_dataset()
    assert source == "PhysioNet Challenge 2019"

    def broken():
        raise ValueError("bad physionet")

    fake_phys.load_physionet_to_dataframe = broken
    fake_fhir = type(sys)("flatten_fhir")
    fake_fhir.load_fhir_bundles = lambda: []
    fake_fhir.flatten_fhir_to_dataframe = lambda bundles: (frame, None)
    fake_fhir.apply_imputation_and_scaling = lambda df: (df, None)
    monkeypatch.setitem(sys.modules, "flatten_fhir", fake_fhir)
    df, source = load_dataset.load_dataset()
    assert source == "FHIR (Synthea)"

    def broken_fhir():
        raise ValueError("bad fhir")

    fake_fhir.load_fhir_bundles = broken_fhir
    with pytest.raises(RuntimeError):
        load_dataset.load_dataset()

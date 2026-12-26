"""Tests for the offline model evaluation. All patient files here are made up."""

import json
from pathlib import Path

import numpy as np
import pytest

import src.evaluate_model as ev

MODEL = str(Path(__file__).resolve().parents[1] / ev.DEFAULT_MODEL_PATH)
_HEADER = "HR|O2Sat|Temp|SBP|DBP|Resp|WBC|Lactate|SepsisLabel"
_WELL = "72|98|37|118|76|16|7|1.5|0"
_SEPTIC = "118|88|39.4|84|52|29|17|5.2|1"


def _write(path: Path, rows, first_hour=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{_HEADER}|ICULOS", *(f"{row}|{hour}" for hour, row in enumerate(rows, first_hour))]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def data_dir(tmp_path):
    for site in ("training_setA", "training_setB"):
        for i in range(3):
            _write(tmp_path / site / f"well{i}.psv", [_WELL] * 6)
            _write(tmp_path / site / f"septic{i}.psv", [_SEPTIC] * 6)
    return tmp_path


def test_gaps_use_only_earlier_values(tmp_path):
    path = _write(
        tmp_path / "s" / "p.psv",
        ["NaN|NaN|NaN|NaN|NaN|NaN|NaN|NaN|0", "110|NaN|NaN|95|NaN|24|NaN|3.1|0", "NaN|" * 8 + "1"],
    )
    vitals, labels, lactate_known, rejected = ev.load_patient(path)
    assert vitals["hr"].tolist() == [72.0, 110.0, 110.0]
    assert vitals["lactate"].tolist() == [1.5, 3.1, 3.1]
    assert lactate_known.tolist() == [False, True, True]
    assert vitals["qsofa_score"].tolist() == [0, 2, 2]
    assert vitals["sirs_score"].tolist() == [0, 2, 2]
    assert labels.tolist() == [0, 0, 1]
    assert rejected == 0


def test_value_outside_contract_range_counts_as_not_measured(tmp_path):
    path = _write(tmp_path / "s" / "p.psv", [_WELL, _WELL.replace("98", "20", 1)])
    vitals, _, _, rejected = ev.load_patient(path)
    assert vitals["o2_sat"].tolist() == [98.0, 98.0]
    assert rejected == 1


def test_auroc_and_average_precision():
    labels = np.array([0, 0, 1, 1])
    ones = np.ones(4)
    assert ev.auroc_auprc(np.array([1, 2, 3, 4]), labels, ones) == pytest.approx((1.0, 1.0))
    assert ev.auroc_auprc(np.array([5, 5, 5, 5]), labels, ones) == pytest.approx((0.5, 0.5))
    # Pairs won: 3 of 4. Precision at the two positives: 1/1 and 2/3.
    auroc, auprc = ev.auroc_auprc(np.array([1, 3, 2, 4]), labels, ones)
    assert (auroc, auprc) == pytest.approx((0.75, (1 + 2 / 3) / 2))
    assert np.isnan(ev.auroc_auprc(np.array([1, 2]), np.zeros(2), np.ones(2))[0])


def test_weights_equal_repeated_rows():
    scores, labels = np.array([1, 3, 2, 4]), np.array([0, 0, 1, 1])
    weights = np.array([2, 1, 3, 1])
    repeated = ev.auroc_auprc(np.repeat(scores, weights), np.repeat(labels, weights), np.ones(7))
    assert ev.auroc_auprc(scores, labels, weights.astype(float)) == pytest.approx(repeated)


def test_hourly_utility_follows_the_challenge_curve():
    labels = np.array([0] * 10 + [1] * 12)  # label at hour 10, so onset at hour 16
    alert, silent = ev.hourly_utility(labels)
    assert alert[0] == pytest.approx(-0.05)  # far too early
    assert alert[4] == pytest.approx(0.0)  # 12 hours before onset
    assert alert[10] == pytest.approx(1.0)  # 6 hours before onset: best
    assert alert[19] == pytest.approx(0.0)  # 3 hours after onset
    assert silent[10] == pytest.approx(0.0)
    assert silent[19] == pytest.approx(-2.0)
    assert alert[20] == silent[20] == 0.0
    well_alert, well_silent = ev.hourly_utility(np.zeros(3, dtype=int))
    assert well_alert.tolist() == [-0.05] * 3
    assert well_silent.tolist() == [0.0] * 3


def test_normalized_utility_is_zero_for_silence_and_one_for_best_alerts():
    labels = np.array([0] * 10 + [1] * 12)
    alert, silent = ev.hourly_utility(labels)
    known = np.ones(22, dtype=bool)
    scores = {"best": np.where(alert > silent, 100.0, 0.0), "never": np.zeros(22)}
    results = [ev.PatientResult("A", labels, scores, known, 0, np.arange(22))]
    assert ev.normalized_utility(results, "best", 70) == pytest.approx(1.0)
    assert ev.normalized_utility(results, "never", 70) == pytest.approx(0.0)


def test_report_has_aggregates_only(data_dir, tmp_path, capsys):
    out = tmp_path / "out" / "report.json"
    args = ["--data-dir", str(data_dir), "--model-path", MODEL, "--output", str(out)]
    assert ev.main([*args, "--workers", "1", "--bootstrap", "20"]) == 0

    report = json.loads(out.read_text())
    assert set(report["groups"]) == {"all", "training_setA", "training_setB", "lactate_measured"}
    everyone = report["groups"]["all"]
    assert (everyone["patients"], everyone["patients_with_sepsis"]) == (12, 6)
    assert everyone["hours"] == 72
    for name in ("model", "sirs_qsofa"):
        assert everyone["scores"][name]["auroc"] == 1.0
        assert everyone["scores"][name]["auroc_ci95"] == [1.0, 1.0]
    assert everyone["scores"]["model"]["thresholds"]["70"]["ppv"] == 1.0
    assert "septic0" not in out.read_text()
    alarms = capsys.readouterr().out.split("model at HIGH")[1].splitlines()[1:]
    assert [line.split()[0] for line in alarms] == ["all", "training_setA", "training_setB"]


def test_parallel_run_matches_serial(data_dir):
    runs = [ev.evaluate(data_dir, MODEL, workers=n) for n in (1, 2)]
    # As text, because NaN (one hour group without septic patients) is not equal to itself.
    assert json.dumps(runs[0]) == json.dumps(runs[1])


def test_hours_count_from_admission_not_from_the_first_row(tmp_path):
    path = _write(tmp_path / "s" / "p.psv", [_WELL] * 3, first_hour=5)
    model = ev.TFLiteModel(MODEL)
    assert model.load()
    scorer = ev.SepsisScorer(model)
    assert ev.score_patient(path, scorer).hours.tolist() == [5, 6, 7]


def test_refuses_placeholder_scores(data_dir):
    scorer = ev.SepsisScorer(ev.TFLiteModel("missing.tflite"))
    with pytest.raises(RuntimeError, match="degraded"):
        ev.score_patient(data_dir / "training_setA" / "well0.psv", scorer)


def test_missing_data_or_model_fails(data_dir, tmp_path):
    with pytest.raises(FileNotFoundError):
        ev.evaluate(tmp_path / "empty", MODEL)
    with pytest.raises(RuntimeError, match="Could not load"):
        ev.evaluate(data_dir, str(tmp_path / "missing.tflite"))


def test_generated_patients_use_the_same_metrics():
    report = ev.evaluate_generated(MODEL, patients=200, seed=5)
    everyone = report["groups"]["all"]
    assert (everyone["patients"], everyone["patients_with_sepsis"]) == (200, 100)
    assert 0.5 < everyone["scores"]["model"]["auroc"] < 1.0


def test_unmeasured_values_can_be_replaced(tmp_path):
    path = _write(tmp_path / "s" / "p.psv", ["NaN|" * 8 + "0", _WELL])
    vitals, _, _, _ = ev.load_patient(path, {f: 50.0 for f, _ in ev.COLUMNS.values()})
    assert vitals["hr"].tolist() == [50.0, 72.0]


def test_same_hour_auroc_gives_no_credit_for_time():
    hours = np.tile(np.arange(4), 3)
    labels = np.array([0] * 4 + [0, 0, 1, 1] * 2)
    ones = np.ones(12)
    assert ev.auroc_auprc(hours, labels, ones)[0] > 0.8
    assert ev.SameHourAuroc(hours.astype(float), labels, hours)(ones) == pytest.approx(0.5)


def test_same_hour_auroc_counts_pairs_within_an_hour():
    hours = np.array([0, 0, 0, 1, 1])
    labels = np.array([1, 0, 0, 1, 0])
    scores = np.array([5.0, 1.0, 9.0, 2.0, 2.0])  # wins 1 of 2, then ties 1
    score = ev.SameHourAuroc(scores, labels, hours)
    assert score(np.ones(5)) == pytest.approx(1.5 / 3)
    assert score(np.array([1.0, 2, 1, 1, 1])) == pytest.approx(2.5 / 4)
    assert np.isnan(ev.SameHourAuroc(scores, np.zeros(5), hours)(np.ones(5)))


def _result(labels, scores):
    hours = np.arange(len(labels))
    known = np.ones(len(labels), dtype=bool)
    return ev.PatientResult(
        "A", np.array(labels), {"model": np.array(scores, dtype=float)}, known, 0, hours
    )


def test_early_warning():
    quiet = _result([0] * 4, [80, 10, 10, 10])
    warned = _result([0] * 20 + [1] * 10, [10] * 25 + [80] * 5)  # onset at hour 26
    too_early = _result([0] * 20 + [1] * 10, [80] * 10 + [10] * 20)
    too_late = _result([0] * 20 + [1] * 10, [10] * 26 + [80] * 4)
    unknown_onset = _result([1] * 5, [80] * 5)
    result = ev.early_warning([quiet, warned, too_early, too_late, unknown_onset], "model", 70)
    assert result["false_alarm_hours_per_day"] == pytest.approx(6.0)
    assert result["warned_before_onset"] == pytest.approx(1 / 3)

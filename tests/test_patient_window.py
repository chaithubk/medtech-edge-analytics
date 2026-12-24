"""The scoring window holds one patient and one continuous run of samples."""

import json

import pytest

from src.__main__ import _SCENARIOS
from src.inference.sepsis_scorer import SepsisScorer
from src.inference.tflite_model import TFLiteModel
from src.inference.vital_buffer import VitalBuffer

T0 = 1712973600000
STEP_MS = 10_000


def _vital(preset="healthy", patient="A", at_ms=0, **overrides):
    return {**_SCENARIOS[preset], "patient_id": patient, "timestamp": T0 + at_ms, **overrides}


def _fill(buf, count, start_ms=0, **kwargs):
    for i in range(count):
        assert buf.add_vital(_vital(at_ms=start_ms + i * STEP_MS, **kwargs))
    return start_ms + count * STEP_MS


@pytest.fixture(scope="module")
def scorer():
    model = TFLiteModel("models/sepsis_model.tflite")
    assert model.load()
    return SepsisScorer(model)


def test_next_patient_is_not_scored_on_the_previous_patients_vitals(scorer):
    alone = VitalBuffer()
    alone.add_vital(_vital(patient="B"))
    shared = VitalBuffer()
    end = _fill(shared, 59, preset="critical", patient="A")
    assert scorer.score(shared)["risk_level"] == "HIGH"
    shared.add_vital(_vital(patient="B", at_ms=end))
    assert scorer.score(shared)["risk_score"] == scorer.score(alone)["risk_score"]


def test_window_does_not_bridge_a_day_long_gap():
    buf = VitalBuffer()
    end = _fill(buf, 59, preset="critical")
    assert buf.add_vital(_vital(at_ms=end + 24 * 3600 * 1000))
    assert len(buf.get_history()) == 1


@pytest.mark.parametrize("gap_ms,kept", [(60_000, 2), (60_001, 1)])
def test_gap_limit_is_inclusive(gap_ms, kept):
    buf = VitalBuffer(max_gap_s=60)
    buf.add_vital(_vital())
    buf.add_vital(_vital(at_ms=gap_ms))
    assert len(buf.get_history()) == kept


def test_out_of_order_sample_is_dropped():
    buf = VitalBuffer()
    end = _fill(buf, 3)
    assert buf.add_vital(_vital(at_ms=end - 2 * STEP_MS)) is False
    assert len(buf.get_history()) == 3


def test_clock_stepped_back_starts_a_new_window_instead_of_blocking():
    """One far-future sample must not make every later sample look too old."""
    buf = VitalBuffer()
    buf.add_vital(_vital(at_ms=24 * 3600 * 1000))
    assert buf.add_vital(_vital())
    assert [v["timestamp"] for v in buf.get_history()] == [T0]


def test_out_of_order_sample_is_not_scored(monkeypatch):
    """The service publishes nothing for a sample the buffer refused."""
    import sys
    from unittest.mock import MagicMock, patch

    from src.__main__ import main
    from src.utils.config import Config

    monkeypatch.setattr(sys, "argv", ["edge", "--model-path", "models/sepsis_model.tflite"])
    mqtt = MagicMock()

    def deliver():
        handler = mqtt.subscribe.call_args.args[1]
        for i in range(5):  # the median filter needs 5 samples before the first score
            handler(json.dumps(_vital(at_ms=i * STEP_MS)))
        handler(json.dumps(_vital(at_ms=3 * STEP_MS)))
        return True

    mqtt.connect.side_effect = deliver
    with patch("src.__main__.MQTTClient", return_value=mqtt), patch(
        "src.__main__._stop_event"
    ) as stop, patch("src.__main__.signal.signal"):
        stop.is_set.return_value = True
        main()
    predictions = [
        c for c in mqtt.publish.call_args_list if c.args[0] == Config.MQTT_TOPIC_PREDICTIONS
    ]
    assert len(predictions) == 1


def _median(*samples):
    buf = VitalBuffer(size=5)
    for sample in samples:
        assert buf.add_vital(sample)
    return buf.median_sample()


@pytest.mark.parametrize("bad", [1, 2])
def test_median_sample_ignores_up_to_two_bad_samples(bad):
    good = [_vital(at_ms=i * STEP_MS) for i in range(5 - bad)]
    spikes = [_vital("critical", at_ms=(5 - bad + i) * STEP_MS) for i in range(bad)]
    sample = _median(*good, *spikes)
    assert {f: sample[f] for f in VitalBuffer.REQUIRED_FIELDS} == {
        f: good[0][f] for f in VitalBuffer.REQUIRED_FIELDS
    }
    assert (sample["timestamp"], sample["patient_id"]) == (T0 + 4 * STEP_MS, "A")


def test_median_sample_follows_a_lasting_change():
    samples = [_vital("healthy" if i < 2 else "critical", at_ms=i * STEP_MS) for i in range(5)]
    assert _median(*samples)["hr"] == _SCENARIOS["critical"]["hr"]

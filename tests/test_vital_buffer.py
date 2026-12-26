"""Tests for vital history circular buffer."""

import numpy as np

from src.inference.vital_buffer import FEATURE_NAMES, HISTORY_HOURS, HourlyHistory, VitalBuffer


def _make_vital(
    hr=80.0,
    bp_sys=120.0,
    bp_dia=80.0,
    o2_sat=97.0,
    temperature=37.0,
    respiratory_rate=16.0,
    wbc=7.5,
    lactate=0.9,
    sirs_score=0,
    qsofa_score=0,
    ts_offset=0,
):
    return {
        "version": "2.0",
        "patient_id": "patient-test-001",
        "scenario": "healthy",
        "scenario_stage": "healthy",
        "timestamp": 1712973600000 + ts_offset * 10000,
        "hr": hr,
        "bp_sys": bp_sys,
        "bp_dia": bp_dia,
        "o2_sat": o2_sat,
        "temperature": temperature,
        "respiratory_rate": respiratory_rate,
        "wbc": wbc,
        "lactate": lactate,
        "sirs_score": sirs_score,
        "qsofa_score": qsofa_score,
        "sepsis_stage": "none",
        "sepsis_onset_ts": None,
        "quality": "good",
        "source": "simulator",
    }


def _named(buf):
    return dict(zip(FEATURE_NAMES, buf.get_all_features()[0].tolist()))


class TestVitalBuffer:
    def test_add_vital_single(self):
        buf = VitalBuffer()
        buf.add_vital(_make_vital())
        assert len(buf.get_history()) == 1

    def test_add_vital_multiple(self):
        buf = VitalBuffer()
        for i in range(10):
            buf.add_vital(_make_vital(ts_offset=i))
        assert len(buf.get_history()) == 10

    def test_circular_wrap(self):
        buf = VitalBuffer(size=360)
        for i in range(361):
            buf.add_vital(_make_vital(hr=float(i), ts_offset=i))
        assert len(buf.get_history()) == 360
        hrs = [v["hr"] for v in buf.get_history()]
        assert 0.0 not in hrs
        assert 360.0 in hrs

    def test_is_full_false_when_partial(self):
        buf = VitalBuffer(size=360)
        for i in range(10):
            buf.add_vital(_make_vital(ts_offset=i))
        assert buf.is_full() is False

    def test_is_full_true_when_complete(self):
        buf = VitalBuffer(size=360)
        for i in range(360):
            buf.add_vital(_make_vital(ts_offset=i))
        assert buf.is_full() is True

    def test_get_stats_full(self):
        buf = VitalBuffer(size=360)
        for i in range(360):
            buf.add_vital(
                _make_vital(
                    hr=80.0,
                    bp_sys=120.0,
                    bp_dia=80.0,
                    o2_sat=97.0,
                    temperature=37.0,
                    respiratory_rate=16.0,
                    wbc=7.5,
                    lactate=0.9,
                    ts_offset=i,
                )
            )
        stats = buf.get_stats()
        assert abs(stats["hr_mean"] - 80.0) < 0.001
        assert "hr_std" in stats
        assert "hr_trend" in stats
        assert "rr_mean" in stats
        assert "lactate_mean" in stats
        assert "sirs_score_mean" in stats
        assert "qsofa_score_mean" in stats

    def test_get_stats_partial(self):
        buf = VitalBuffer(size=360)
        for i in range(30):
            buf.add_vital(_make_vital(hr=75.0, ts_offset=i))
        stats = buf.get_stats()
        assert abs(stats["hr_mean"] - 75.0) < 0.001
        assert "o2_mean" in stats

    def test_get_features_shape(self):
        buf = VitalBuffer(size=360)
        for i in range(10):
            buf.add_vital(_make_vital(ts_offset=i))
        features = buf.get_all_features()
        assert features.shape == (1, len(FEATURE_NAMES))
        assert features.dtype == np.float32

    def test_get_features_clinical_values(self):
        buf = VitalBuffer(size=360)
        vital = {"o2_sat": 96.0, "respiratory_rate": 20.0, "lactate": 2.0}
        for i in range(10):
            buf.add_vital(_make_vital(**vital, sirs_score=2, qsofa_score=1, ts_offset=i))
        features = _named(buf)
        for name, expected in {**vital, "sirs_qsofa": 3.0}.items():
            assert abs(features[name] - expected) < 0.01, name

    def test_missing_vital_field(self):
        buf = VitalBuffer()
        bad_vital = {"timestamp": 1000, "hr": 80.0}  # missing required fields
        buf.add_vital(bad_vital)
        assert len(buf.get_history()) == 0

    def test_get_features_empty_buffer(self):
        buf = VitalBuffer()
        features = buf.get_all_features()
        assert features.shape == (1, len(FEATURE_NAMES))
        assert np.all(features == 0.0)


HOUR = 360  # readings per hour, 10 seconds apart


class TestHourlyHistory:
    def test_windows_look_back_over_the_named_hours(self):
        buf = VitalBuffer()
        for hour in range(25):
            buf.add_vital(_make_vital(hr=60.0 + hour, ts_offset=hour * HOUR))
        features = _named(buf)
        for hours in HISTORY_HOURS:
            assert features[f"hr_change_{hours}h"] == hours
            assert features[f"hr_low_{hours}h"] == 84 - hours
            assert features[f"hr_high_{hours}h"] == 84
            assert features[f"hr_mean_{hours}h"] == 84 - hours / 2

    def test_newest_reading_of_an_hour_replaces_the_one_before(self):
        buf = VitalBuffer()
        for i, hr in enumerate((70.0, 90.0, 80.0)):
            buf.add_vital(_make_vital(hr=hr, ts_offset=i))
        features = _named(buf)
        assert features["hr_low_24h"] == features["hr_high_24h"] == 80

    def test_hours_without_readings_repeat_the_last_one(self):
        buf = VitalBuffer()
        buf.add_vital(_make_vital(hr=60.0))
        buf.add_vital(_make_vital(hr=100.0, ts_offset=3 * HOUR))
        features = _named(buf)
        assert len(buf.get_history()) == 1  # the 10-second window restarts after a gap
        assert features["hr_change_6h"] == 40
        assert features["hr_mean_6h"] == (3 * 60 + 100) / 4

    def test_history_restarts_after_a_day_without_readings(self):
        buf = VitalBuffer()
        buf.add_vital(_make_vital(hr=60.0))
        buf.add_vital(_make_vital(hr=100.0, ts_offset=30 * HOUR))
        assert _named(buf)["hr_low_24h"] == 100

    def test_new_patient_does_not_inherit_history(self):
        buf = VitalBuffer()
        buf.add_vital(_make_vital(hr=60.0))
        buf.add_vital({**_make_vital(hr=100.0, ts_offset=HOUR), "patient_id": "other"})
        assert _named(buf)["hr_low_24h"] == 100

    def test_readings_without_a_timestamp_stay_in_one_hour(self):
        history = HourlyHistory()
        for hr in (60.0, 90.0):
            history.add({**_make_vital(hr=hr), "timestamp": None})
        assert history.features()[:3] == [0.0, 90.0, 90.0]

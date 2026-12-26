"""Alarm rule engine: limits, states, acknowledgement and restart."""

import json

import pytest

from src.alarms.engine import MAX_SNAPSHOT_ALARMS, AlarmEngine
from src.alarms.rules import DEFAULT_RULES_PATH, load_rules

LIMITS, TECHNICAL = load_rules()
STEP = 10_000


class Bench:
    """Feeds an engine one sample every 10 s."""

    def __init__(self, engine=None):
        self.engine = engine or AlarmEngine(LIMITS, TECHNICAL, "3.1.0")
        self.now = 1_000_000

    def feed(self, *values, signal="hr", patient="p1"):
        names = []
        for value in values:
            self.now += STEP
            events = self.engine.observe({signal: value}, patient, self.now)
            names += [e["event"] for e in events]
        return names

    def alarms(self):
        return self.engine.snapshot(self.now)["alarms"]

    def ack(self, alarm=None, **changes):
        request = {
            "ack_id": "k1",
            "alarm_id": alarm["alarm_id"] if alarm else "missing",
            "patient_id": alarm["patient_id"] if alarm else "p1",
            "actor_id": "user-01",
            "timestamp_ms": self.now,
            **changes,
        }
        return self.engine.acknowledge(request, self.now)


@pytest.fixture
def bench():
    return Bench()


@pytest.mark.parametrize("rule", LIMITS, ids=lambda r: r.code)
def test_rule_raises_and_clears_exactly_at_its_limits(rule, bench):
    past = 0.1 if rule.above else -0.1
    assert bench.feed(*[rule.limit] * 5, signal=rule.signal) == []
    assert bench.feed(*[rule.limit + past] * (rule.raise_count - 1), signal=rule.signal) == []
    assert bench.feed(rule.limit + past, signal=rule.signal) == ["RAISED"]
    alarm = bench.alarms()[0]
    assert (alarm["condition"], alarm["priority"]) == (rule.code, rule.priority)

    assert bench.feed(*[rule.clear_at + past] * 5, signal=rule.signal) == []
    assert bench.feed(*[rule.clear_at] * (rule.clear_count - 1), signal=rule.signal) == []
    assert bench.feed(rule.clear_at, signal=rule.signal) == ["CLEARED"]


def test_single_spike_raises_nothing(bench):
    assert bench.feed(80, 200, 80, 200, 80) == []


def test_samples_across_a_gap_are_not_in_a_row(bench):
    bench.feed(130)
    bench.now += 61_000
    assert bench.feed(130) == []
    assert bench.feed(130) == ["RAISED"]


@pytest.mark.parametrize("value", [None, "130", float("nan"), float("inf"), True])
def test_unusable_value_neither_raises_nor_clears(value, bench):
    assert bench.feed(value, value, value) == []
    bench.feed(130, 130)
    assert bench.feed(value, value, value) == []
    assert bench.alarms()[0]["state"] == "ACTIVE_UNACKED"


def test_missing_signal_leaves_the_alarm_alone(bench):
    bench.feed(130, 130)
    assert bench.feed(10, 10, signal="risk_score") == []
    assert len(bench.alarms()) == 1


def test_unacknowledged_alarm_latches_until_acknowledged(bench):
    bench.feed(130, 130, 80, 80)
    alarm = bench.alarms()[0]
    assert alarm["state"] == "LATCHED_UNACKED"
    assert alarm["cleared_at_ms"] == bench.now
    assert [e["event"] for e in bench.ack(alarm)] == ["ACKNOWLEDGED", "ENDED"]
    assert bench.alarms() == []


def test_acknowledged_alarm_stays_until_the_condition_clears(bench):
    bench.feed(130, 130)
    assert [e["event"] for e in bench.ack(bench.alarms()[0])] == ["ACKNOWLEDGED"]
    alarm = bench.alarms()[0]
    assert alarm["state"] == "ACTIVE_ACKED"
    assert alarm["ack"] == {"ack_id": "k1", "actor_id": "user-01", "acked_at_ms": bench.now}
    assert bench.feed(80, 80) == ["CLEARED", "ENDED"]
    assert bench.alarms() == []


def test_condition_returning_reopens_a_latched_alarm_but_not_an_ended_one(bench):
    bench.feed(130, 130, 80, 80)
    first = bench.alarms()[0]
    assert bench.feed(130, 130) == ["RAISED"]
    reopened = bench.alarms()[0]
    assert reopened["alarm_id"] == first["alarm_id"]
    assert (reopened["state"], reopened["cleared_at_ms"]) == ("ACTIVE_UNACKED", None)

    bench.ack(reopened)
    bench.feed(80, 80, 130, 130)
    assert bench.alarms()[0]["alarm_id"] != first["alarm_id"]


WORSE = [
    # rule, acknowledged value, just not worse enough, clearly worse
    ("SPO2_LOW", 89, 84.1, 84),
    ("HR_LOW", 45, 35.1, 35),
    ("HR_HIGH", 130, 149.9, 150),
    ("RR_LOW", 1, 0.1, 0),  # less than worse_by, but the breathing stopped
]


@pytest.mark.parametrize("code,acked,same,worse", WORSE, ids=[w[0] for w in WORSE])
def test_acknowledged_alarm_alerts_again_when_clearly_worse(code, acked, same, worse, bench):
    signal = next(r.signal for r in LIMITS if r.code == code)
    bench.feed(acked, acked, signal=signal)
    first = bench.alarms()[0]
    bench.ack(first)
    assert bench.feed(same, same, same, signal=signal) == []
    assert bench.feed(worse, same, worse, signal=signal) == []  # one bad sample is not enough
    assert bench.feed(worse, signal=signal) == ["RAISED"]
    again = bench.alarms()[0]
    assert again["alarm_id"] == first["alarm_id"]
    assert (again["state"], again["ack"]) == ("ACTIVE_UNACKED", None)

    # The next acknowledgement holds from the new value on.
    bench.ack(again)
    assert bench.feed(worse, worse, worse, signal=signal) == []


def test_acknowledging_during_a_brief_recovery_starts_from_the_limit(bench):
    bench.feed(40, 40, 80)
    bench.ack(bench.alarms()[0])
    assert bench.feed(52, 52, 45, 45) == []
    assert bench.feed(40, 40) == ["RAISED"]


def test_restart_compares_an_acknowledged_alarm_with_its_limit(bench):
    bench.feed(86, 86, signal="o2_sat")
    bench.ack(bench.alarms()[0])
    after = Bench()
    after.engine.restore(bench.engine.snapshot(bench.now))
    assert after.feed(86, 86, signal="o2_sat") == []
    assert after.feed(85, 85, signal="o2_sat") == ["RAISED"]


def test_patient_change_never_moves_an_alarm(bench):
    bench.feed(130, 130)
    bench.ack(bench.alarms()[0])
    bench.feed(80, 80, signal="o2_sat")
    assert bench.feed(130, patient="p2") == ["CLEARED", "ENDED", "CLEARED"]
    (alarm,) = bench.alarms()
    assert (alarm["condition"], alarm["patient_id"]) == ("SPO2_LOW", "p1")
    assert alarm["state"] == "LATCHED_UNACKED"
    # The count restarts too: one more sample is the second for p2.
    assert bench.feed(130, patient="p2") == ["RAISED"]
    assert {a["patient_id"] for a in bench.alarms()} == {"p1", "p2"}


def test_technical_alarm_does_not_latch(bench):
    set_technical = bench.engine.set_technical
    assert [e["event"] for e in set_technical("VITALS_STALE", True, bench.now)] == ["RAISED"]
    assert set_technical("VITALS_STALE", True, bench.now) == []
    assert bench.alarms()[0]["patient_id"] is None
    events = set_technical("VITALS_STALE", False, bench.now)
    assert [e["event"] for e in events] == ["CLEARED", "ENDED"]
    assert set_technical("VITALS_STALE", False, bench.now) == []


def test_technical_alarm_survives_a_patient_change(bench):
    bench.feed(80)
    bench.engine.set_technical("ANALYTICS_DEGRADED", True, bench.now)
    assert bench.feed(80, patient="p2") == []
    assert len(bench.alarms()) == 1


def test_rejected_acknowledgements_change_nothing(bench):
    bench.feed(130, 130)
    alarm = bench.alarms()[0]
    cases = [
        (bench.ack(None), "UNKNOWN_ALARM"),
        (bench.ack(alarm, patient_id="p2"), "PATIENT_MISMATCH"),
        (bench.ack(alarm, timestamp_ms=bench.now - 30_001), "EXPIRED"),
        (bench.ack(alarm, timestamp_ms=bench.now + 30_001), "EXPIRED"),
    ]
    for (event,), reason in cases:
        assert (event["event"], event["reason"]) == ("ACK_REJECTED", reason)
        assert (event["ack_id"], event["actor_id"]) == ("k1", "user-01")
    assert bench.alarms()[0]["state"] == "ACTIVE_UNACKED"

    bench.ack(alarm, timestamp_ms=bench.now - 30_000)
    assert bench.ack(alarm)[0]["reason"] == "ALREADY_ACKED"
    assert bench.alarms()[0]["state"] == "ACTIVE_ACKED"


def test_snapshot_puts_the_most_urgent_first(bench):
    bench.engine.set_technical("VITALS_REJECTED", True, bench.now)
    bench.feed(130, 130)
    bench.feed(80, 80, signal="o2_sat")
    bench.feed(80, 80, signal="bp_sys")
    bench.ack(bench.alarms()[0])
    codes = [a["condition"] for a in bench.alarms()]
    assert codes == ["BP_SYS_LOW", "SPO2_LOW", "HR_HIGH", "VITALS_REJECTED"]


def test_snapshot_is_capped_but_no_alarm_is_forgotten(bench):
    for i in range(MAX_SNAPSHOT_ALARMS + 1):
        bench.feed(130, 130, patient=f"p{i}")
    shown = bench.alarms()
    assert len(shown) == MAX_SNAPSHOT_ALARMS
    bench.ack(shown[0])
    assert len(bench.alarms()) == MAX_SNAPSHOT_ALARMS


def test_snapshot_is_a_copy(bench):
    bench.feed(130, 130)
    bench.alarms()[0]["state"] = "tampered"
    assert bench.alarms()[0]["state"] == "ACTIVE_UNACKED"


def test_sequences_have_no_gaps(bench):
    seqs = [
        e["sequence"]
        for v in (130, 130, 80, 80)
        for e in bench.engine.observe({"hr": v, "o2_sat": 80}, "p1", bench.now)
    ]
    assert seqs == list(range(len(seqs))) and len(seqs) == 3
    first, second = bench.engine.snapshot(0), bench.engine.snapshot(0)
    assert (first["sequence"], second["sequence"]) == (0, 1)


def test_restart_keeps_alarms_and_checks_conditions_again(bench):
    bench.feed(130, 130)
    bench.feed(80, 80, 95, 95, signal="o2_sat")
    before = bench.engine.snapshot(bench.now)

    after = Bench()
    after.now = bench.now
    after.engine.restore(json.loads(json.dumps(before)))
    assert after.alarms() == before["alarms"]
    assert after.engine.snapshot(0)["writer_session_id"] != before["writer_session_id"]
    assert after.feed(80, 80) == ["CLEARED"]
    assert after.feed(80, patient="p2") == []


def test_restart_closes_alarms_of_a_patient_who_left(bench):
    bench.feed(130, 130)
    after = Bench()
    after.engine.restore(bench.engine.snapshot(bench.now))
    assert after.feed(80, patient="p2") == ["CLEARED"]
    assert after.alarms()[0]["patient_id"] == "p1"


def test_restore_drops_an_alarm_whose_rule_is_gone(bench):
    bench.feed(130, 130)
    after = AlarmEngine([r for r in LIMITS if r.code != "HR_HIGH"], TECHNICAL, "3.1.0")
    after.restore(bench.engine.snapshot(bench.now))
    assert after.snapshot(0)["alarms"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"clear_at": 121},
        {"raise": "over"},
        {"priority": "URGENT"},
        {"raise_count": 0},
        {"worse_by": 0},
        {"code": "HR_LOW"},
        {"limit": None},
    ],
    ids=["clear-past-limit", "direction", "priority", "count", "worse-by", "duplicate", "no-limit"],
)
def test_bad_rules_are_refused(change, tmp_path):
    raw = json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8"))
    next(r for r in raw["limits"] if r["code"] == "HR_HIGH").update(change)
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rules(path)

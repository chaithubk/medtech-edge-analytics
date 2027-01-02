# Alarm Rules

> **Status: implemented.** Rules and states are in `src/alarms/engine.py`, MQTT and timing in `src/alarms/service.py`.

Educational demo on synthetic data, not for clinical use. The limits are illustrative, the method is ordinary threshold checking, and no conformity with an alarm standard is claimed.

## How a rule works

Rules are data in `src/alarms/rules.json`. For example, `HR_HIGH` raises when `hr` is above 120 on 2 samples in a row, and clears when it is at or below 115 on 2 in a row.

- The gap between `limit` and `clear_at` stops an alarm from switching on and off near the limit.
- Counting samples in a row ignores a single spike. A time gap above `max_gap_s` restarts the count.
- A missing or non-numeric value neither raises nor clears an alarm.
- `worse_by` says how far a value must move past the acknowledged one before the alarm alerts again. For example, `SPO2_LOW` acknowledged at 89% alerts again at 84% or less, on 2 samples in a row. A fall to 0 always alerts again.
- Limits are fixed. Nothing adapts, learns or tunes itself.
- A rule file with an unknown priority, a duplicate code, a missing `worse_by` or a `clear_at` past its limit is refused at load.

## A stopped heart and a faulty sensor

From contract 3.2.0 a vital sign of 0 is a measurement: the sensor works and finds no heartbeat, breath or pulse. It raises the ordinary `HR_LOW`, `RR_LOW`, `SPO2_LOW` and `BP_SYS_LOW` alarms, all HIGH, on the second sample. An older contract refuses the message.

| What the publisher sends | What staff see |
|---|---|
| 0 | HIGH patient alarm |
| A value no patient can have, or a broken message | `VITALS_REJECTED` after 3 in a row |
| Nothing | `VITALS_STALE` |

The service cannot tell a loose sensor that wrongly sends 0 from an arrest. It alarms, because a false alarm is safer than a missed arrest. The `quality` field never suppresses an alarm.

The sepsis model never saw a patient without a heartbeat, so no risk score is published while the filtered sample is outside `MODEL_INPUT_RANGES`. The status is `degraded` until the values are back.

Technical alarms (`VITALS_STALE`, `VITALS_REJECTED`, `ANALYTICS_DEGRADED`) have no limit. The service reports whether the condition is present.

`ANALYTICS_DEGRADED` is present while the service publishes no risk: the prediction schemas are missing, numpy or LiteRT cannot be imported, the model does not load, scoring fails, or the sample is outside the model's range. Limit alarms keep running in all of these cases, and stop only if the vitals schema, the alarm schemas or the rules cannot be loaded ([ADR-004](adr/ADR-004-alarms-independent-of-risk-path.md)).

## States

| State | Meaning |
|---|---|
| `ACTIVE_UNACKED` | Condition present, not acknowledged |
| `ACTIVE_ACKED` | Condition present, acknowledged. Ends when the condition clears. Returns to `ACTIVE_UNACKED` when the value gets clearly worse |
| `LATCHED_UNACKED` | Patient condition gone, shown until acknowledged |

- Technical alarms do not latch.
- A condition that returns while latched reopens the same alarm.
- An alarm that alerts again keeps its `alarm_id`, loses its `ack` and sends a new `RAISED` event. The next acknowledgement starts from the new value.
- The snapshot does not hold the acknowledged value. After a restart the limit is used instead, so an acknowledged alarm may alert once more than needed.
- When the patient changes, active alarms close under the previous patient. They never move to the new one.

## Publishing

- `medtech/alarms/state` holds every current alarm. It is retained and sent on every change and every 5 s. A consumer that stops receiving it must show that alarms are unavailable, not that there are none.
- `medtech/alarms/events` carries one message per change. Events are not queued while the broker is away, so a gap in `sequence` means some were lost. The snapshot is the source of truth.
- `medtech/alarms/ack` carries requests. The alarm is acknowledged only when the snapshot shows it.
- After a restart the service reads its own retained snapshot before it evaluates anything. It waits 2 s, then starts empty.
- Vitals whose timestamp is more than `VITALS_STALE_AFTER_S` away from this device's clock are not checked, so the clocks must agree.

## Median filter before the model

The model reads its last 60 samples, so one bad sample would hold `risk_score` high for about 10 minutes. The service therefore scores the median of the last 5 samples of each vital, which ignores one or two bad samples.

The cost is no score for the first 4 samples of a new patient, or after a gap. Limit alarms use the unfiltered samples and do not wait.

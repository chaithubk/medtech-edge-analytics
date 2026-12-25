# Alarm Rules

> **Status: implemented.** Rules and states are in `src/alarms/engine.py`, MQTT and timing in `src/alarms/service.py`.

Educational demo on synthetic data, not for clinical use. The limits are illustrative, the method is ordinary threshold checking, and no conformity with an alarm standard is claimed.

## How a rule works

Rules are data in `src/alarms/rules.json`. For example, `HR_HIGH` raises when `hr` is above 120 on 2 samples in a row, and clears when it is at or below 115 on 2 in a row.

- The gap between `limit` and `clear_at` stops an alarm from switching on and off near the limit.
- Counting samples in a row ignores a single spike. A time gap above `max_gap_s` restarts the count.
- A missing or non-numeric value neither raises nor clears an alarm.
- Limits are fixed. Nothing adapts, learns or tunes itself.
- A rule file with an unknown priority, a duplicate code or a `clear_at` past its limit is refused at load.

Technical alarms (`VITALS_STALE`, `VITALS_REJECTED`, `ANALYTICS_DEGRADED`) have no limit. The service reports whether the condition is present.

## States

| State | Meaning |
|---|---|
| `ACTIVE_UNACKED` | Condition present, not acknowledged |
| `ACTIVE_ACKED` | Condition present, acknowledged. Ends when the condition clears |
| `LATCHED_UNACKED` | Patient condition gone, shown until acknowledged |

- Technical alarms do not latch.
- A condition that returns while latched reopens the same alarm.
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

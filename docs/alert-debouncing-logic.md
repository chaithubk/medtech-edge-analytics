# Alarm Rules

> **Status: rule engine implemented, not yet connected.** `src/alarms/` holds the engine and its tests. The service does not publish alarms until the alarm contract is released and pinned.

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
- `restore()` loads the last snapshot after a restart.

## Known limit

The model reads its last 60 samples, so one bad sample can hold `risk_score` high for about 10 minutes. Counting predictions in a row cannot reject that. The vitals need a median filter before scoring, which comes with the change that connects the engine.

# Feature engineering

Moved from the root README.

## Feature Engineering

The model input is a `(1, 20)` float32 vector:

- 0 to 4: heart rate mean/std/min/max/trend
- 5 to 9: systolic BP mean/std/min/max/trend
- 10 to 14: diastolic BP mean/std/min/max/trend
- 15: oxygen saturation mean
- 16: respiratory rate mean
- 17: respiratory rate trend
- 18: lactate mean
- 19: SIRS mean + qSOFA mean composite

Temperature and extended oxygen statistics are retained for monitoring statistics but excluded from the 20-feature model vector.


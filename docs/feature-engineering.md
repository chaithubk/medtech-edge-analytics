# Feature engineering

Moved from the root README.

## Feature Engineering

The model input is a `(1, 20)` float32 vector:

- 0 to 4: heart rate mean/std/min/max/trend
- 5 to 9: systolic BP mean/std/min/max/trend
- 10: diastolic BP mean
- 11 to 13: temperature mean/std/trend
- 14: white cell count mean
- 15: oxygen saturation mean
- 16: respiratory rate mean
- 17: respiratory rate trend
- 18: lactate mean
- 19: SIRS mean + qSOFA mean composite

Up to model v4, positions 11 to 14 held the other diastolic BP statistics. Fever and white cell count carry more information about early sepsis.

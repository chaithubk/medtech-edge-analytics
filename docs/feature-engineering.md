# Feature engineering

Moved from the root README.

## Feature Engineering

The model input is a `(1, 81)` float32 vector. `FEATURE_NAMES` in `src/inference/vital_buffer.py` lists it in order:

- 0 to 5: current heart rate, systolic and diastolic BP, oxygen saturation, temperature and respiratory rate
- 6 and 7: current white cell count and lactate
- 8: SIRS mean + qSOFA mean
- 9 to 80: for each of the six vital signs, the change, lowest, highest and mean over the last 6, 12 and 24 hours

The history uses the last reading of each hour. An hour without readings repeats the one before it, and the history restarts for a new patient. Just after a patient is connected, the windows hold only the hours seen so far.

The two blood tests have no history on purpose. How often a test is repeated tells what the staff suspect, not how the patient is, and a model trained on hospital records picks that up.

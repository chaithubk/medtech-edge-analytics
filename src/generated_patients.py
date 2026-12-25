#!/usr/bin/env python3
"""
Generated training patients. Every value is a random number; no patient data is used.

Each patient is one 10-minute window of samples 10 seconds apart, the same window
the service scores, so training sees what the device sees.

Real patients overlap: many septic patients look almost normal, and many patients
without sepsis are fast-breathing, hypotensive or feverish for other reasons. The
groups below model that overlap. Early sepsis mostly shows as a faster heart rate,
faster breathing and fever; pressure, oxygen and lactate shift clearly only in shock,
because intensive care treats them. All numbers are illustrative, not clinical reference
values.
"""

import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.inference.vital_buffer import VitalBuffer  # noqa: E402

WINDOW_SAMPLES = 60  # 10 minutes at one sample every 10 seconds
MIN_SAMPLES = 5  # the service also scores a window that is still filling

HEALTHY_SHARE = 0.3  # of patients without sepsis: well, not in intensive care
OTHER_ILLNESS_SHARE = 0.15  # of patients without sepsis: bleeding, heart or lung failure
SHOCK_SHARE = 0.12  # of patients with sepsis: advanced, clearly abnormal
COLD_SHARE = 0.1  # of all patients: temperature falls instead of rising

PRESSURE_CORRELATION = 0.6  # diastolic pressure follows systolic pressure


class Vital(NamedTuple):
    """How one vital sign or lab value is generated."""

    healthy: Tuple[float, float]  # mean, spread between patients
    intensive_care: Tuple[float, float]  # mean, spread between patients
    sepsis: float  # change per unit of sepsis severity
    shock: float  # further change in septic shock
    other_illness: float  # change per unit of illness that is not sepsis
    noise: float  # spread between samples of one patient
    limits: Tuple[float, float]


VITALS = {
    "hr": Vital((77, 10), (84, 15), 7, 10, 6, 1.5, (25, 220)),
    "bp_sys": Vital((118, 10), (121, 20), -1, -20, -8, 3.0, (40, 240)),
    "bp_dia": Vital((75, 7), (64, 11), -1, -8, -3, 2.0, (15, 150)),
    "o2_sat": Vital((98, 1), (97.3, 2.3), 0, -3, -1, 0.4, (50, 100)),
    "temperature": Vital((36.9, 0.3), (36.9, 0.6), 0.35, 0.5, 0, 0.05, (33, 42)),
    "respiratory_rate": Vital((15.5, 2), (18.5, 4.7), 2.2, 4, 2, 0.8, (4, 60)),
    "wbc": Vital((7, 1.5), (10.5, 4.5), 1.0, 2, 0, 0, (0.5, 80)),
    "lactate": Vital((1.2, 0.3), (1.6, 0.6), 0.05, 2.5, 0.4, 0, (0.3, 25)),
}


def sirs_score(vital: Dict[str, float]) -> int:
    """Return the SIRS score (0-4)."""
    return (
        int(not 36.0 <= vital["temperature"] <= 38.0)
        + int(vital["hr"] > 90)
        + int(vital["respiratory_rate"] > 20)
        + int(not 4.0 <= vital["wbc"] <= 12.0)
    )


def qsofa_score(vital: Dict[str, float]) -> int:
    """Return the qSOFA score without mental status (0-2)."""
    return int(vital["respiratory_rate"] >= 22) + int(vital["bp_sys"] <= 100)


def generate_windows(patients: int, seed: int) -> Tuple[List[VitalBuffer], np.ndarray]:
    """Return one filled ``VitalBuffer`` per patient and the labels (1 = sepsis)."""
    rng = np.random.default_rng(seed)
    labels = np.arange(patients) % 2
    septic = labels == 1
    group = rng.random(patients)
    healthy = ~septic & (group < HEALTHY_SHARE)
    other = ~septic & (group > 1 - OTHER_ILLNESS_SHARE)
    shock = septic & (group < SHOCK_SHARE)

    severity = np.where(septic, rng.gamma(1.5, 1 / 1.5, patients), 0.0)
    severity[shock] = rng.uniform(3, 6, shock.sum())
    illness = np.where(other, rng.gamma(1.5, 1 / 1.5, patients), 0.0)
    warms = np.where(rng.random(patients) < COLD_SHARE, -1, 1)
    # Monitors differ in noise, and patients in how fast they change.
    noisiness = rng.uniform(0, 3, patients)
    samples = rng.integers(MIN_SAMPLES, WINDOW_SAMPLES + 1, patients)

    spread = {field: rng.normal(size=patients) for field in VITALS}
    own = np.sqrt(1 - PRESSURE_CORRELATION**2)
    spread["bp_dia"] = PRESSURE_CORRELATION * spread["bp_sys"] + own * spread["bp_dia"]

    values = {}
    for field, v in VITALS.items():
        level = np.where(
            healthy,
            v.healthy[0] + v.healthy[1] * spread[field],
            v.intensive_care[0] + v.intensive_care[1] * spread[field],
        )
        rise = v.sepsis * severity + v.shock * shock
        if field == "temperature":
            rise = rise * warms
        level = level + rise + v.other_illness * illness
        drift = rng.normal(0, v.noise, patients)[:, None] * np.linspace(-1, 0, WINDOW_SAMPLES)
        jitter = rng.normal(0, v.noise, (patients, WINDOW_SAMPLES)) * noisiness[:, None]
        values[field] = np.clip(level[:, None] + drift + jitter, *v.limits)

    windows = []
    for i in range(patients):
        window = VitalBuffer(size=WINDOW_SAMPLES)
        for t in range(WINDOW_SAMPLES - samples[i], WINDOW_SAMPLES):
            vital = {field: float(series[i, t]) for field, series in values.items()}
            vital["sirs_score"] = sirs_score(vital)
            vital["qsofa_score"] = qsofa_score(vital)
            window.add_vital(vital)
        windows.append(window)
    return windows, labels


def training_set(patients: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return the model inputs and labels, computed by the service's own ``VitalBuffer``."""
    windows, labels = generate_windows(patients, seed)
    return np.concatenate([w.get_all_features() for w in windows]), labels

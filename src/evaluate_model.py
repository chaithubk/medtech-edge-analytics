#!/usr/bin/env python3
"""
Offline evaluation of a sepsis model on patient files it was not trained on.

Reads pipe-separated files in the PhysioNet/CinC Challenge 2019 layout (one file
per patient, one row per hour), scores every hour with the runtime ``VitalBuffer``
and ``SepsisScorer``, and reports aggregate metrics only.

Nothing here trains a model, publishes to MQTT or writes per-patient output. See
docs/real-patient-evaluation.md for the data terms, the method and the results.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

# Run as `python src/evaluate_model.py`: make the repo root importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.generated_patients import generate_windows, qsofa_score, sirs_score  # noqa: E402
from src.inference.sepsis_scorer import SepsisScorer  # noqa: E402
from src.inference.tflite_model import TFLiteModel  # noqa: E402
from src.inference.vital_buffer import VitalBuffer  # noqa: E402
from src.mqtt.mqtt_payload import _VITAL_RANGES  # noqa: E402

DEFAULT_MODEL_PATH = "models/sepsis_model.tflite"
RANDOM_SEED = 42
HOUR_MS = 3_600_000
WARNING_H = 12  # an alert counts as a warning this many hours before onset
RISK_THRESHOLDS = (30.0, 70.0)  # LOW/MODERATE and MODERATE/HIGH cut-offs of the runtime

# Challenge column -> runtime field, with the value used until the first measurement.
# The fallbacks are ordinary healthy values.
COLUMNS: Dict[str, Tuple[str, float]] = {
    "HR": ("hr", 72.0),
    "SBP": ("bp_sys", 118.0),
    "DBP": ("bp_dia", 76.0),
    "O2Sat": ("o2_sat", 98.0),
    "Temp": ("temperature", 37.0),
    "Resp": ("respiratory_rate", 16.0),
    "WBC": ("wbc", 7.0),
    "Lactate": ("lactate", 1.5),
}

# Utility function of the 2019 Challenge (Reyna et al. 2020), hours relative to onset.
LABEL_LEAD_H = 6  # SepsisLabel turns 1 this many hours before onset
_EARLY_H, _OPTIMAL_H, _LATE_H = -12, -6, 3
_MAX_TP, _MIN_FN, _FP = 1.0, -2.0, -0.05


class PatientResult(NamedTuple):
    """Hourly results of one patient."""

    site: str
    labels: np.ndarray
    scores: Dict[str, np.ndarray]
    lactate_known: np.ndarray
    rejected_values: int
    hours: np.ndarray  # hour of the stay, to compare patients at the same time


def load_patient(
    path: Path, unmeasured: Optional[Dict[str, float]] = None
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Return runtime vitals, labels, a lactate-measured mask and the count of rejected values.

    The vitals are indexed by the hour in intensive care. It is not the row number:
    a third of the records start later than hour 1.

    Gaps are filled with the last earlier value, never a later one, because the
    device could not have seen it. A value outside the contract range counts as
    not measured. ``unmeasured`` replaces the healthy values used until the first
    measurement.
    """
    raw = pd.read_csv(path, sep="|")
    vitals = pd.DataFrame(index=raw.index)
    rejected = 0
    lactate_known = np.zeros(len(raw), dtype=bool)
    for column, (field, fallback) in COLUMNS.items():
        values = pd.to_numeric(raw[column], errors="coerce")
        low, high = _VITAL_RANGES[field]
        outside = values.notna() & ~values.between(low, high)
        rejected += int(outside.sum())
        filled = values.mask(outside).ffill()
        if unmeasured is not None:
            fallback = unmeasured[field]
        if field == "lactate":
            lactate_known = filled.notna().to_numpy()
        vitals[field] = filled.fillna(fallback).astype(float)
    # The dataset has no mental status, so qSOFA here is 0-2, as in training.
    records = vitals.to_dict("records")
    vitals["sirs_score"] = [sirs_score(r) for r in records]
    vitals["qsofa_score"] = [qsofa_score(r) for r in records]
    vitals.index = pd.Index(raw["ICULOS"].astype(int))
    return vitals, raw["SepsisLabel"].to_numpy(dtype=int), lactate_known, rejected


def _score_window(scorer: SepsisScorer, buffer: VitalBuffer) -> float:
    result = scorer.score(buffer)
    if scorer.degraded:
        raise RuntimeError("Scorer is degraded; refusing to evaluate placeholder scores")
    return float(result["risk_score"])


def patient_buffers(vitals: pd.DataFrame) -> Iterator[VitalBuffer]:
    """Yield the service's buffer after each hour, holding that hour and the ones before it."""
    buffer = VitalBuffer(size=1)
    for hour, sample in enumerate(vitals.to_dict("records")):
        buffer.add_vital({**sample, "timestamp": hour * HOUR_MS})
        yield buffer


def score_patient(path: Path, scorer: SepsisScorer) -> PatientResult:
    """Score every hour of one patient.

    - ``model``: the service's score with one reading an hour.
    - ``sirs_qsofa``: baseline without a model.
    """
    vitals, labels, lactate_known, rejected = load_patient(path)
    model_scores = [_score_window(scorer, buffer) for buffer in patient_buffers(vitals)]
    scores = {
        "model": np.array(model_scores),
        "sirs_qsofa": (vitals["sirs_score"] + vitals["qsofa_score"]).to_numpy(dtype=float),
    }
    hours = vitals.index.to_numpy()
    return PatientResult(path.parent.name, labels, scores, lactate_known, rejected, hours)


def auroc_auprc(scores: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    """Return weighted AUROC (ties count half) and average precision."""
    _, group = np.unique(scores, return_inverse=True)
    size = int(group.max()) + 1
    pos = np.bincount(group, weights=weights * labels, minlength=size)[::-1]
    neg = np.bincount(group, weights=weights * (1 - labels), minlength=size)[::-1]
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan"), float("nan")
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    auroc = float(np.sum(neg * (tp - pos / 2)) / (tp[-1] * fp[-1]))
    alerts = tp + fp
    precision = np.divide(tp, alerts, out=np.zeros_like(tp), where=alerts > 0)
    return auroc, float(np.sum(pos * precision) / tp[-1])


class SameHourAuroc:
    """AUROC over pairs of patients at the same hour of their stay (ties count half).

    Time in intensive care alone predicts the label in the Challenge data. Comparing
    only equal hours removes that advantage: time alone scores 0.5. The sort is done
    once, so bootstrap weights are cheap.
    """

    def __init__(self, scores: np.ndarray, labels: np.ndarray, hours: np.ndarray) -> None:
        self._order = np.lexsort((scores, hours))
        s, h = scores[self._order], hours[self._order]
        self._labels = labels[self._order].astype(float)
        new = np.r_[True, (s[1:] != s[:-1]) | (h[1:] != h[:-1])]
        self._tie = np.cumsum(new) - 1
        tie_hour = h[new]
        new_hour = np.r_[True, tie_hour[1:] != tie_hour[:-1]]
        self._hour_start = np.flatnonzero(new_hour)
        self._hour = np.cumsum(new_hour) - 1

    def __call__(self, weights: np.ndarray) -> float:
        w = weights[self._order]
        pos = np.bincount(self._tie, w * self._labels)
        neg = np.bincount(self._tie, w * (1 - self._labels))
        before = np.cumsum(neg) - neg
        lower = before - before[self._hour_start][self._hour]
        pairs = np.add.reduceat(pos, self._hour_start) * np.add.reduceat(neg, self._hour_start)
        won = float((pos * (lower + neg / 2)).sum())
        return won / float(pairs.sum()) if pairs.sum() else float("nan")


def early_warning(results: List[PatientResult], name: str, threshold: float) -> Dict[str, float]:
    """Return false alarm hours and the share of patients warned before onset.

    A false alarm is an alerting hour of a patient who never has sepsis. A patient
    is warned by any alert in the ``WARNING_H`` hours before onset. Patients labelled
    from their first hour are left out, because their onset time is unknown.
    """
    quiet = [r.scores[name] >= threshold for r in results if not r.labels.any()]
    warned = []
    for r in results:
        if r.labels.any() and not r.labels[0]:
            onset = int(np.argmax(r.labels)) + LABEL_LEAD_H
            alerts = r.scores[name][max(0, onset - WARNING_H) : onset] >= threshold
            warned.append(bool(alerts.any()))
    return {
        "false_alarm_hours_per_day": float(np.concatenate(quiet).mean() * 24) if quiet else 0.0,
        "warned_before_onset": _ratio(sum(warned), len(warned)),
    }


def hourly_utility(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the Challenge utility of alerting and of staying silent, for each hour."""
    n = len(labels)
    if not labels.any():
        return np.full(n, _FP), np.zeros(n)
    t = np.arange(n) - (int(np.argmax(labels)) + LABEL_LEAD_H)
    rising = np.maximum(_MAX_TP * (t - _EARLY_H) / (_OPTIMAL_H - _EARLY_H), _FP)
    falling = _MAX_TP * (_LATE_H - t) / (_LATE_H - _OPTIMAL_H)
    missed = _MIN_FN * (t - _OPTIMAL_H) / (_LATE_H - _OPTIMAL_H)
    alert = np.where(t <= _OPTIMAL_H, rising, falling)
    silent = np.where(t <= _OPTIMAL_H, 0.0, missed)
    return np.where(t > _LATE_H, 0.0, alert), np.where(t > _LATE_H, 0.0, silent)


def normalized_utility(results: List[PatientResult], name: str, threshold: float) -> float:
    """Return the Challenge score: 1 for the best possible alerts, 0 for never alerting."""
    observed = best = silent_total = 0.0
    for r in results:
        alert, silent = hourly_utility(r.labels)
        observed += float(np.where(r.scores[name] >= threshold, alert, silent).sum())
        best += float(np.maximum(alert, silent).sum())
        silent_total += float(silent.sum())
    span = best - silent_total
    return (observed - silent_total) / span if span else float("nan")


def _ratio(part: float, whole: float) -> float:
    return float(part / whole) if whole else float("nan")


def threshold_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    """Return hour-level alert metrics for scores at or above ``threshold``."""
    alert = scores >= threshold
    septic = labels == 1
    return {
        "sensitivity": _ratio((alert & septic).sum(), septic.sum()),
        "specificity": _ratio((~alert & ~septic).sum(), (~septic).sum()),
        "ppv": _ratio((alert & septic).sum(), alert.sum()),
        "hours_alerting": _ratio(alert.sum(), len(alert)),
    }


def summarize(
    results: List[PatientResult], bootstrap: int = 0, mask_lactate: bool = False
) -> Dict[str, Any]:
    """Aggregate patient results. Confidence intervals resample whole patients."""
    keep = np.concatenate([r.lactate_known for r in results])
    if not mask_lactate:
        keep = np.ones_like(keep)
    labels = np.concatenate([r.labels for r in results])[keep]
    hours = np.concatenate([r.hours for r in results])[keep]
    patient = np.repeat(np.arange(len(results)), [len(r.labels) for r in results])[keep]
    draws = np.random.default_rng(RANDOM_SEED).multinomial(
        len(results), np.full(len(results), 1 / len(results)), size=bootstrap
    )
    summary: Dict[str, Any] = {
        "patients": int(len(np.unique(patient))),
        "patients_with_sepsis": int(len(np.unique(patient[labels == 1]))),
        "hours": int(len(labels)),
        "hours_labelled_sepsis": _ratio(labels.sum(), len(labels)),
        "scores": {},
    }
    for name in results[0].scores:
        scores = np.concatenate([r.scores[name] for r in results])[keep]
        auroc, auprc = auroc_auprc(scores, labels, np.ones(len(labels)))
        same_hour = SameHourAuroc(scores, labels, hours)
        entry: Dict[str, Any] = {
            "auroc": auroc,
            "auprc": auprc,
            "same_hour_auroc": same_hour(np.ones(len(labels))),
        }
        if bootstrap:
            samples = [auroc_auprc(scores, labels, d[patient].astype(float)) for d in draws]
            low, high = np.nanpercentile(np.array(samples), [2.5, 97.5], axis=0)
            entry["auroc_ci95"] = [float(low[0]), float(high[0])]
            entry["auprc_ci95"] = [float(low[1]), float(high[1])]
            repeats = [same_hour(d[patient].astype(float)) for d in draws]
            entry["same_hour_auroc_ci95"] = np.nanpercentile(repeats, [2.5, 97.5]).tolist()
        if name != "sirs_qsofa":
            entry["thresholds"] = {}
            for threshold in RISK_THRESHOLDS:
                metrics = threshold_metrics(scores, labels, threshold)
                if not mask_lactate:  # these need every hour of a stay
                    metrics["utility"] = normalized_utility(results, name, threshold)
                    metrics.update(early_warning(results, name, threshold))
                entry["thresholds"][f"{threshold:.0f}"] = metrics
        summary["scores"][name] = entry
    return summary


_worker_scorer: Optional[SepsisScorer] = None


def _init_worker(model_path: str) -> None:
    global _worker_scorer
    # The scorer warns on every partly filled window, which is every hour here.
    logging.getLogger("src.inference").setLevel(logging.ERROR)
    model = TFLiteModel(model_path)
    if not model.load():
        raise RuntimeError(f"Could not load model {model_path}")
    _worker_scorer = SepsisScorer(model)


def _score_file(path: Path) -> PatientResult:
    assert _worker_scorer is not None, "Worker is not initialized"
    return score_patient(path, _worker_scorer)


def evaluate(
    data_dir: Path, model_path: str, workers: int = 1, bootstrap: int = 0
) -> Dict[str, Any]:
    """Score every ``*.psv`` below ``data_dir`` and return aggregate metrics."""
    files = sorted(data_dir.rglob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files below {data_dir}")
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(model_path,)) as pool:
            results = list(pool.map(_score_file, files, chunksize=50))
    else:
        _init_worker(model_path)
        results = [_score_file(f) for f in files]

    groups = {"all": summarize(results, bootstrap)}
    for site in sorted({r.site for r in results}):
        groups[site] = summarize([r for r in results if r.site == site], bootstrap)
    if any(r.lactate_known.any() for r in results):
        groups["lactate_measured"] = summarize(results, bootstrap, mask_lactate=True)
    return {
        "model": Path(model_path).name,
        "model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        "values_outside_contract_range": sum(r.rejected_values for r in results),
        "groups": groups,
    }


def evaluate_generated(model_path: str, patients: int, seed: int) -> Dict[str, Any]:
    """Score generated patients; use a seed the model was not trained with."""
    _init_worker(model_path)
    assert _worker_scorer is not None
    results = []
    for window, label in zip(*generate_windows(patients, seed)):
        stats = window.get_stats()
        scores = {
            "model": np.array([_score_window(_worker_scorer, window)]),
            "sirs_qsofa": np.array([stats["sirs_score_mean"] + stats["qsofa_score_mean"]]),
        }
        one = np.array([True])
        results.append(PatientResult("generated", np.array([label]), scores, one, 0, np.zeros(1)))
    return {"groups": {"all": summarize(results)}}


def format_summary(report: Dict[str, Any]) -> str:
    """Return short plain-text tables of the ranking metrics and of the HIGH alarms."""
    lines = [f"{'group':<18}{'score':<12}{'AUROC':>7}{'same hour':>11}{'AUPRC':>8}"]
    for group, summary in report["groups"].items():
        for name, entry in summary["scores"].items():
            lines.append(
                f"{group:<18}{name:<12}{entry['auroc']:>7.3f}"
                f"{entry['same_hour_auroc']:>11.3f}{entry['auprc']:>8.3f}"
            )
    lines += ["", f"{'model at HIGH':<18}{'false alarm h/day':>18}{'warned':>8}{'PPV':>7}"]
    for group, summary in report["groups"].items():
        high = summary["scores"]["model"]["thresholds"]["70"]
        if "warned_before_onset" not in high:  # part of the hours only
            continue
        lines.append(
            f"{group:<18}{high['false_alarm_hours_per_day']:>18.2f}"
            f"{high['warned_before_onset']:>8.3f}{high['ppv']:>7.3f}"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Evaluate a sepsis model on patient files")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with .psv files")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, help="Write the aggregate metrics as JSON")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--bootstrap", type=int, default=500, help="Patient resamples for the CIs")
    args = parser.parse_args(argv)

    report = evaluate(args.data_dir, args.model_path, args.workers, args.bootstrap)
    print(format_summary(report))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

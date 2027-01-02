#!/usr/bin/env python3
"""Score the committed windows in tests/fixtures/score_windows.json with the committed model.

tests/test_score_parity.py compares these scores with tests/fixtures/score_expected.json on
every Python version in the CI matrix: 3.12 with numpy 1.26 as on the device, and 3.14 with
numpy 2 as in the container image (device-os #135).

    python scripts/score_windows.py           # print the scores
    python scripts/score_windows.py --write   # store them, after a model change
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.sepsis_scorer import SepsisScorer  # noqa: E402
from src.inference.tflite_model import TFLiteModel  # noqa: E402
from src.inference.vital_buffer import VitalBuffer  # noqa: E402

MODEL = ROOT / "models" / "sepsis_model.tflite"
WINDOWS = ROOT / "tests" / "fixtures" / "score_windows.json"
EXPECTED = ROOT / "tests" / "fixtures" / "score_expected.json"


def model_sha256() -> str:
    return hashlib.sha256(MODEL.read_bytes()).hexdigest()


def score_all() -> List[float]:
    """The service's confidence (model output, 4 decimals) for each committed window."""
    fixture = json.loads(WINDOWS.read_text(encoding="utf-8"))
    model = TFLiteModel(str(MODEL))
    if not model.load():
        raise RuntimeError(f"could not load {MODEL}")
    scorer = SepsisScorer(model)
    scores = []
    for samples in fixture["windows"]:
        window = VitalBuffer(size=len(samples))
        for values in samples:
            window.add_vital(dict(zip(fixture["fields"], values)))
        result = scorer.score(window)
        if scorer.degraded:
            raise RuntimeError("the scorer reported a degraded result")
        scores.append(result["confidence"])
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help=f"write {EXPECTED.relative_to(ROOT)}")
    args = parser.parse_args()
    result = {"model_sha256": model_sha256(), "scores": score_all()}
    text = json.dumps(result, indent=1) + "\n"
    if args.write:
        EXPECTED.write_text(text, encoding="utf-8")
        print(f"wrote {len(result['scores'])} scores to {EXPECTED.relative_to(ROOT)}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

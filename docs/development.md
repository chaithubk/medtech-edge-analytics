# Development guide

Moved from the root README. Repository layout, quality gates, tests, Docker and model documentation pointers.

## Repository Layout

- `src/inference/`: model wrapper, feature extraction, sepsis scoring
- `src/mqtt/`: payload validation/serialization and MQTT client
- `src/utils/`: configuration and logging helpers
- `tests/`: unit and integration tests
- `models/`: LiteRT (`.tflite`) artifacts and model documentation
- `tools/`: local developer and CI utility scripts


## Quality and CI Workflow

Run all quality gates locally:

```bash
tools/check_ci.sh
```

Behavior of `tools/check_ci.sh`:

- Default mode applies safe auto-fixes (Black + isort) before checks
- Runs Black, isort, Flake8, MyPy, and Pytest gates
- Returns non-zero exit code if any gate still fails

Optional modes:

```bash
tools/check_ci.sh --check-only
tools/check_ci.sh --fix
```

## Test Commands

```bash
pytest tests/ -v --cov=src
```

### Score parity between Python 3.12 and 3.14

`tests/test_score_parity.py` scores the 100 windows in `tests/fixtures/score_windows.json`
and compares them with `tests/fixtures/score_expected.json`. CI runs it on Python 3.12 with
numpy 1.26 (the device) and on 3.14 with numpy 2 (the container image), so the two runtimes
must give the same score for every window until device-os #135 moves the device to 3.14.
The stored scores belong to one model: `train-model.yml` rewrites them with every new model,
and after any other model change run `python scripts/score_windows.py --write`.

## Docker

```bash
docker build -t medtech-edge-analytics .
docker run --rm medtech-edge-analytics
```

## SBOM

Each GitHub release has `medtech-edge-analytics-<version>.spdx.json` attached: an SPDX 2.2 list of every package
in the image, with the image digest, for audit tools and scanners. `.packages.txt` is the same list
for people. `.github/actions/generate-sbom` writes it, and CI runs the same
action on every pull request (artifact `sbom`).

CI then checks the SBOM for known vulnerabilities with Grype (`.github/actions/scan-sbom`), including
the Debian packages that pip-audit does not see. A release does the same for the published image.
The fixes to make are listed on the **Summary** page of the run, and in the artifact `vulnerability-report`
of a release. It reports only and blocks nothing. To change that, see `vulnerability-report` in `release.yml`.

## Model Documentation

Detailed model-card and artifact guidance is available in `models/README.md`.

## Model Training and Yocto Integration

- CI training and artifact/version flow: `docs/pipeline-internals.md`
- Yocto consumption and recipe snippet: `docs/YOCTO_INTEGRATION.md`


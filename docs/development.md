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

## Model Documentation

Detailed model-card and artifact guidance is available in `models/README.md`.

## Model Training and Yocto Integration

- CI training and artifact/version flow: `docs/pipeline-internals.md`
- Yocto consumption and recipe snippet: `docs/YOCTO_INTEGRATION.md`


# Yocto Integration: Sepsis Model Delivery

This guide explains how Yocto consumes the model produced by CI and how to pin
model versions for deterministic releases.

## Delivery Contract

- Canonical model path in repository: `models/sepsis_model.tflite`
- Model updates are produced by CI after successful retraining.
- NOTE: For safety and branch protection compliance CI creates or updates a
	reviewable pull request (`chore/update-sepsis-model`) containing the updated
	model artifact; maintainers should review and merge the PR to incorporate
	the model into `main`.
- Each model has a version and checksum in `models/history.json`, shown in `docs/model-history.md`
- No runtime download is required on target devices

## Integration Pattern

Use this repository as a source in your Yocto recipe, install the model during
`do_install`, and pin `SRCREV` to a validated commit SHA.

### Example BitBake Snippet

```bitbake
SUMMARY = "MedTech sepsis model artifact"
LICENSE = "Apache-2.0"
LIC_FILES_CHKSUM = "file://${COMMON_LICENSE_DIR}/Apache-2.0;md5=89aea4e17d99a7cacdbeed46a0096b10"

SRC_URI = "git://github.com/chaithubk/medtech-edge-analytics.git;protocol=https;branch=main"

# Pin to a tested commit whose models/history.json ends with the desired version.
SRCREV = "<commit-sha>"

S = "${WORKDIR}/git"

do_install() {
	install -d ${D}${datadir}/medtech/models
	install -m 0644 ${S}/models/sepsis_model.tflite \
		${D}${datadir}/medtech/models/sepsis_model.tflite
}

FILES:${PN} += "${datadir}/medtech/models/sepsis_model.tflite"
```

## Update Procedure for New Model

1. Pick the version in `docs/model-history.md`.
2. Find the commit on `main` that added it.
3. Update `SRCREV` in the Yocto recipe.
4. Rebuild image and run smoke validation on target.

## Runtime Service Configuration

Point your inference service to the installed model path, for example:

- `MODEL_PATH=/usr/share/medtech/models/sepsis_model.tflite`

This keeps deployment deterministic and aligned with Yocto image contents.

## Local development parity

To make your development environment behave like the Yocto image, the
devcontainer downloads the schemas at the pinned contract commit and copies the
canonical model into the expected rootfs locations on container setup. This mirrors production
runtime paths and avoids needing to set environment variables in local runs.

If you prefer not to put files into `/usr/share/medtech/`, you can instead
set the environment variables locally:

```bash
export MEDTECH_CONTRACTS_DIR="$(python scripts/contract_schemas.py)"
export MEDTECH_VITALS_SCHEMA="$MEDTECH_CONTRACTS_DIR/vitals/vitals.schema.json"
export MODEL_PATH=models/sepsis_model.tflite
```

Both approaches are supported; the devcontainer copy provides the closest
parity with the Yocto image and is recommended for day-to-day development.

## Security and Credentials

- CI uses built-in `GITHUB_TOKEN` for the model pull request.
- No personal access token is required for normal model delivery flow.

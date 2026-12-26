"""Runtime contract schema path resolution for vitals telemetry.

At runtime the vitals JSON schema is loaded from the canonical on-device
path so that the Yocto image is the single source of truth for the contract.

The canonical schema file is ``vitals.schema.json`` (not a version-named file).
Its content is pinned by the tag and commit in ``contracts/vitals/contract-pin.json``.

Resolution order:
1. ``MEDTECH_VITALS_SCHEMA`` environment variable (if set and non-empty).
2. Default Yocto rootfs path: ``/usr/share/medtech/contracts/vitals/vitals.schema.json``.

If the resolved file is missing or unreadable the service must **hard-fail**
(raise ``FileNotFoundError``) so that systemd / the process supervisor can
report the failure and stop the unit — a system running without a contract
file is not in a defined state.

This repo keeps no copy. For local runs ``scripts/contract_schemas.py`` downloads the
schema at the pinned commit; the tests do this themselves.
"""

import os
import pathlib

# Default canonical location on the Yocto rootfs.
# The Yocto medtech-system recipe installs the schema to this path.
_DEFAULT_SCHEMA_PATH = "/usr/share/medtech/contracts/vitals/vitals.schema.json"

# Environment variable that overrides the default path.
_ENV_VAR = "MEDTECH_VITALS_SCHEMA"


def resolve_schema_path() -> pathlib.Path:
    """Return the resolved, validated path to the vitals JSON schema file.

    Checks the ``MEDTECH_VITALS_SCHEMA`` environment variable first; falls
    back to the default Yocto rootfs location.

    Returns:
        A :class:`pathlib.Path` object pointing to the schema file.

    Raises:
        FileNotFoundError: If the resolved path does not exist or is not
            readable.  The caller must treat this as a fatal startup error.
    """
    raw = os.environ.get(_ENV_VAR, "").strip()
    schema_path = pathlib.Path(raw) if raw else pathlib.Path(_DEFAULT_SCHEMA_PATH)

    if not schema_path.exists():
        raise FileNotFoundError(
            f"Vitals contract schema not found at '{schema_path}'. "
            f"Install the medtech-telemetry-contract package or set the "
            f"{_ENV_VAR} environment variable to the schema file path."
        )

    if not os.access(schema_path, os.R_OK):
        raise PermissionError(
            f"Vitals contract schema at '{schema_path}' is not readable. "
            f"Check file permissions or set {_ENV_VAR} to an accessible path."
        )

    return schema_path

"""Payload version check for telemetry consumers (ADR 0003).

Canonical copy. Consumers vendor this file byte-for-byte; do not edit the copies.
Stdlib only, no package-relative imports, so it can live at any path.
"""

import re
from typing import Any, Dict, List, Tuple

REJECT = "reject"
ACCEPT = "accept"
ACCEPT_NEWER_MINOR = "accept_newer_minor"

Payload = Dict[str, Any]
Stripped = Tuple[Payload, List[str]]

_SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


def parse_version(version: object) -> Tuple[int, int, int]:
    """Parse strict ``MAJOR.MINOR.PATCH``. Raises ValueError otherwise."""
    if not isinstance(version, str):
        raise ValueError(f"version must be a string, got {type(version).__name__}")
    m = _SEMVER.match(version)
    if not m:
        raise ValueError(f"version must be MAJOR.MINOR.PATCH, got {version!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def pin_version_from_tag(tag: str) -> str:
    """Return ``3.0.0`` for a pin tag ``v3.0.0``; validate the result."""
    version = tag[1:] if tag.startswith("v") else tag
    parse_version(version)
    return version


def check_version(payload_version: object, pin_version: str) -> str:
    """Return REJECT, ACCEPT or ACCEPT_NEWER_MINOR (see ADR 0003)."""
    pin_major, pin_minor, _ = parse_version(pin_version)
    try:
        major, minor, _ = parse_version(payload_version)
    except ValueError:
        return REJECT
    if major != pin_major:
        return REJECT
    return ACCEPT_NEWER_MINOR if minor > pin_minor else ACCEPT


def strip_unknown_fields(payload: Payload, schema: Payload) -> Stripped:
    """Drop top-level keys absent from ``schema['properties']``.

    Use only for ACCEPT_NEWER_MINOR payloads. Returns the cleaned copy and the
    removed names (sorted) for the warning log.
    """
    known = schema.get("properties", {})
    removed = sorted(k for k in payload if k not in known)
    return {k: v for k, v in payload.items() if k in known}, removed

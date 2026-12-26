"""The version rule (ADR 0003) and the strict version in the pin."""

import json
import pathlib

import pytest

from src.utils.contract_compat import check_version, pin_version_from_tag

# ---------------------------------------------------------------------------
# Version rule (ADR 0003): shared vectors from medtech-telemetry-contract
# ---------------------------------------------------------------------------

VECTORS = json.loads(
    (pathlib.Path(__file__).parent / "vectors" / "version-compat.json").read_text()
)


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: repr(c["payload"]))
def test_version_vectors(case):
    assert check_version(case["payload"], VECTORS["pin"]) == case["outcome"]


def test_pin_must_be_strict_semver():
    with pytest.raises(ValueError):
        pin_version_from_tag("main")

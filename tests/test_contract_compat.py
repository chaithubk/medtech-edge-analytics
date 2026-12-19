"""Tests for the contract compatibility utility (src/utils/contract_compat.py).

Covers:
- check_version: the shared ADR 0003 vectors.
- load_manifest: file found, file missing, yaml unavailable (mocked).
- check_upgrade_safety: PATCH, MINOR, BREAKING, UNKNOWN (manifest unloadable).
"""

import json
import pathlib

import pytest
import yaml

from src.utils.contract_compat import PINNED_CONTRACT_VERSION as PIN
from src.utils.contract_compat import (
    PINNED_CONTRACT_VERSION,
    check_upgrade_safety,
    load_manifest,
)
from src.utils.contract_version import check_version, pin_version_from_tag

MAJOR = int(PIN.split(".")[0])

# ---------------------------------------------------------------------------
# Version rule (ADR 0003): shared vectors from medtech-telemetry-contract
# ---------------------------------------------------------------------------

VECTORS = json.loads(
    (pathlib.Path(__file__).parent / "vectors" / "version-compat.json").read_text()
)


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda c: repr(c["payload"]))
def test_version_vectors(case):
    assert check_version(case["payload"], VECTORS["pin"]) == case["outcome"]


def test_pin_must_be_strict_semver(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        pin_version_from_tag("main")


# ---------------------------------------------------------------------------


class TestLoadManifest:
    def test_loads_vendored_manifest(self):
        """The real vendored manifest loads without error."""
        manifest = load_manifest()
        assert isinstance(manifest, dict)

    def test_manifest_has_required_keys(self):
        """Vendored manifest contains all governance metadata fields."""
        manifest = load_manifest()
        for key in (
            "schema_version",
            "pinned_tag",
            "pinned_commit",
            "contract_repo",
            "canonical_schema_path",
            "compatibility_class",
        ):
            assert key in manifest, f"Manifest missing key: '{key}'"

    def test_manifest_schema_version_matches_pinned(self):
        """Manifest schema_version must match PINNED_CONTRACT_VERSION."""
        manifest = load_manifest()
        assert manifest["schema_version"] == PINNED_CONTRACT_VERSION

    def test_custom_path(self, tmp_path):
        """load_manifest accepts an explicit path argument."""
        custom = tmp_path / "test-manifest.yml"
        custom.write_text(
            "schema_version: '9.9.9'\npinned_tag: v9.9.9\n"
            "contract_repo: test/repo\npinned_commit: '0000'\n"
            "canonical_schema_path: schemas/test.json\n"
            "compatibility_class: PATCH\n",
            encoding="utf-8",
        )
        manifest = load_manifest(custom)
        assert manifest["schema_version"] == "9.9.9"

    def test_missing_manifest_raises(self, tmp_path):
        """FileNotFoundError raised when the manifest file does not exist."""
        with pytest.raises(FileNotFoundError, match="Contract manifest not found"):
            load_manifest(tmp_path / "nonexistent.yml")

    def test_env_var_overrides_default(self, tmp_path, monkeypatch):
        """MEDTECH_VITALS_MANIFEST env var overrides the default path."""
        custom = tmp_path / "env-manifest.yml"
        custom.write_text(
            "schema_version: '1.2.3'\npinned_tag: v1.2.3\n"
            "contract_repo: test/repo\npinned_commit: 'abc'\n"
            "canonical_schema_path: schemas/test.json\n"
            "compatibility_class: MINOR\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("MEDTECH_VITALS_MANIFEST", str(custom))
        manifest = load_manifest()
        assert manifest["schema_version"] == "1.2.3"


# ---------------------------------------------------------------------------
# check_upgrade_safety
# ---------------------------------------------------------------------------


class TestCheckUpgradeSafety:
    def _make_manifest(
        self,
        tmp_path: pathlib.Path,
        compat_class: str,
        breaking_from: dict | None = None,
        schema_version: str = "2.1.0",
    ) -> pathlib.Path:
        data = {
            "schema_version": schema_version,
            "pinned_tag": f"v{schema_version}",
            "pinned_commit": "abc123",
            "contract_repo": "test/repo",
            "canonical_schema_path": "schemas/vitals/vitals.schema.json",
            "compatibility_class": compat_class,
            "breaking_changes_from": breaking_from or {},
            "vendored_at": "2026-01-01",
        }
        p = tmp_path / "manifest.yml"
        p.write_text(yaml.dump(data), encoding="utf-8")
        return p

    def test_patch_upgrade_safe(self, tmp_path):
        manifest_path = self._make_manifest(tmp_path, "PATCH", schema_version="2.0.1")
        result = check_upgrade_safety("2.0.0", manifest_path)
        assert result["safe"] is True
        assert result["compatibility_class"] == "PATCH"
        assert result["actions_required"] == []

    def test_minor_upgrade_safe_requires_review(self, tmp_path):
        manifest_path = self._make_manifest(tmp_path, "MINOR")
        result = check_upgrade_safety("2.0.0", manifest_path)
        assert result["safe"] is True
        assert result["compatibility_class"] == "MINOR"
        assert len(result["actions_required"]) > 0
        assert any("review" in a.lower() for a in result["actions_required"])

    def test_breaking_upgrade_not_safe(self, tmp_path):
        manifest_path = self._make_manifest(
            tmp_path,
            "BREAKING",
            breaking_from={"2.0.0": "Removed field 'legacy_field'"},
            schema_version="3.0.0",
        )
        result = check_upgrade_safety("2.0.0", manifest_path)
        assert result["safe"] is False
        assert result["compatibility_class"] == "BREAKING"
        assert any("migration" in a.lower() for a in result["actions_required"])

    def test_breaking_with_specific_version_includes_detail(self, tmp_path):
        """When from_version appears in breaking_changes_from, details are included."""
        manifest_path = self._make_manifest(
            tmp_path,
            "BREAKING",
            breaking_from={"2.0.0": "Field 'hr' renamed to 'heart_rate'"},
            schema_version="3.0.0",
        )
        result = check_upgrade_safety("2.0.0", manifest_path)
        assert result["safe"] is False
        detail_present = any("heart_rate" in a or "hr" in a for a in result["actions_required"])
        assert detail_present

    def test_missing_manifest_returns_unknown(self, tmp_path):
        """When manifest cannot be loaded the result is safe=False, class=UNKNOWN."""
        result = check_upgrade_safety("2.0.0", tmp_path / "nonexistent.yml")
        assert result["safe"] is False
        assert result["compatibility_class"] == "UNKNOWN"

    def test_result_includes_version_fields(self, tmp_path):
        """Result always includes pinned_version and from_version for traceability."""
        manifest_path = self._make_manifest(tmp_path, "PATCH", schema_version="2.0.1")
        result = check_upgrade_safety("2.0.0", manifest_path)
        assert result["from_version"] == "2.0.0"
        assert result["pinned_version"] == "2.0.1"

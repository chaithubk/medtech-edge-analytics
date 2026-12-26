"""Pinned contract version and the location of the contract files.

The payload version rule itself is in ``src/utils/contract_compat.py`` (shared helper,
ADR 0003).
"""

import json
import os
import pathlib
from typing import List

from src.utils.contract_compat import pin_version_from_tag
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

_CONTRACTS_DIR_ENV_VAR = "MEDTECH_CONTRACTS_DIR"
_DEFAULT_CONTRACTS_DIR = pathlib.Path("/usr/share/medtech/contracts")
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def _iter_contracts_dirs() -> List[pathlib.Path]:
    """Return candidate contract directories ordered by runtime preference."""
    candidates: List[pathlib.Path] = []

    env_contracts_dir = os.environ.get(_CONTRACTS_DIR_ENV_VAR, "").strip()
    if env_contracts_dir:
        candidates.append(pathlib.Path(env_contracts_dir))

    # Canonical Yocto/rootfs location used by containers and edge devices.
    candidates.append(_DEFAULT_CONTRACTS_DIR)

    # Local dev and test layouts (walk parent dirs of this module).
    module_path = pathlib.Path(__file__).resolve()
    for parent in module_path.parents:
        candidates.append(parent / "contracts")

    # Last resort: current working directory.
    candidates.append(pathlib.Path.cwd() / "contracts")

    unique: List[pathlib.Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _resolve_contract_file(relative_path: pathlib.Path) -> pathlib.Path:
    """Resolve a contract file path from known runtime/development locations."""
    dirs = _iter_contracts_dirs()
    for contracts_dir in dirs:
        candidate = contracts_dir / relative_path
        if candidate.exists():
            return candidate
    return dirs[0] / relative_path


# The pin this service was built with. On the device the contracts directory also holds a pin,
# for the image, so the one next to the code comes first. The container has only one.
_CONTRACT_PIN_PATH = _REPO_ROOT / "contracts" / "contract-pin.json"
if not _CONTRACT_PIN_PATH.exists():
    _CONTRACT_PIN_PATH = _DEFAULT_CONTRACTS_DIR / "contract-pin.json"


def _load_pinned_contract_version() -> str:
    """Resolve pinned contract version from contract-pin.json."""
    if _CONTRACT_PIN_PATH.exists():
        try:
            data = json.loads(_CONTRACT_PIN_PATH.read_text(encoding="utf-8"))
            tag = str(data.get("tag", "")).strip()
            if tag:
                return pin_version_from_tag(tag)
        except (json.JSONDecodeError, OSError):
            logger.warning("Failed to parse %s.", _CONTRACT_PIN_PATH)

    # Safe fallback keeps service behavior deterministic if metadata is missing.
    return "0.0.0"


# Pinned contract version for this consumer revision.
PINNED_CONTRACT_VERSION = _load_pinned_contract_version()

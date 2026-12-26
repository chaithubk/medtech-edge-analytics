"""The contract pin names the release, its commit and every schema this service uses."""

import json
import re
from pathlib import Path

CONTRACTS_DIR = Path(__file__).parent.parent / "contracts"
PIN = json.loads((CONTRACTS_DIR / "contract-pin.json").read_text(encoding="utf-8"))


def test_pin_names_a_release_and_its_commit() -> None:
    assert PIN["contract_repo"] == "chaithubk/medtech-telemetry-contract"
    assert re.fullmatch(r"v\d+\.\d+\.\d+", PIN["tag"])
    assert re.fullmatch(r"[0-9a-f]{40}", PIN["commit_sha"])
    assert PIN["compatibility"]["classification"]


def test_pin_names_every_schema_the_service_uses() -> None:
    assert set(PIN["schemas"]) == {
        "medtech/vitals/latest",
        "medtech/predictions/sepsis",
        "medtech/predictions/status",
        "medtech/alarms/state",
        "medtech/alarms/events",
        "medtech/alarms/ack",
    }
    assert set(PIN["sha256"]) == set(PIN["schemas"].values())


def test_repo_keeps_no_schema_copy() -> None:
    assert [p.name for p in CONTRACTS_DIR.rglob("*.json")] == ["contract-pin.json"]

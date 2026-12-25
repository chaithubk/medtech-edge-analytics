"""Validate alarm payloads against the vendored contract schemas."""

import json
import pathlib
from typing import Any, Callable, Dict, Mapping

import fastjsonschema

from src.utils.contract_compat import REJECT, check_version
from src.utils.contract_pin import PINNED_CONTRACT_VERSION, _resolve_contract_file

_validators: Dict[str, Callable[[Any], Any]] = {}


def load() -> None:
    """Compile the alarm schemas; call once at startup.

    Raises:
        OSError: A schema is missing or unreadable.
        ValueError: A schema is not usable.
    """
    for name in ("state", "event", "ack"):
        path = _resolve_contract_file(pathlib.Path("alarms") / f"alarm-{name}.schema.json")
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
            _validators[name] = fastjsonschema.compile(schema)
        except (json.JSONDecodeError, fastjsonschema.JsonSchemaDefinitionException) as exc:
            raise ValueError(f"Alarm contract schema at '{path}' is not usable: {exc}") from exc


def dump(name: str, payload: Mapping[str, Any]) -> str:
    """Return ``payload`` as JSON. Raises ValueError if it violates the contract."""
    _validate(name, payload)
    return json.dumps(payload)


def parse(name: str, payload_str: str) -> Dict[str, Any]:
    """Return a received payload. Raises ValueError if it violates the contract."""
    payload: Dict[str, Any] = json.loads(payload_str)
    _validate(name, payload)
    if check_version(payload["version"], PINNED_CONTRACT_VERSION) == REJECT:
        raise ValueError(f"incompatible contract version {payload['version']}")
    return payload


def _validate(name: str, payload: Any) -> None:
    try:
        _validators[name](payload)
    except fastjsonschema.JsonSchemaException as exc:
        raise ValueError(f"alarm {name} payload violates contract: {exc}") from exc

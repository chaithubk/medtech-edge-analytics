#!/usr/bin/env python3
"""Download the message schemas from medtech-telemetry-contract at the pinned commit.

This repo keeps no copy. contract-pin.json names the commit, the schema files and their SHA-256.

    python scripts/contract_schemas.py                  download once into .contract-schemas/<commit>/
    python scripts/contract_schemas.py DIR              write into DIR, e.g. while building an image
    python scripts/contract_schemas.py --update-hashes  write the hashes after the pin has moved

The first two print the directory. Its layout is the one on the device: vitals/vitals.schema.json.
A file already there is used only if its hash matches the pin. Never call this at runtime.
"""

import hashlib
import http.client
import io
import json
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIN_FILE = REPO / "contracts" / "contract-pin.json"
CACHE = REPO / ".contract-schemas"
RETRY_DELAYS_S = (2, 5, 10, 20, 40)
PIN_HINT = "check commit_sha and schemas in contract-pin.json"


def _download(url: str) -> bytes:
    """Try again for about 80 seconds when GitHub is busy."""
    for delay in (*RETRY_DELAYS_S, None):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:  # nosec B310 - fixed https host
                return resp.read()
        except (OSError, http.client.HTTPException) as exc:
            missing = isinstance(exc, urllib.error.HTTPError) and exc.code == 404
            if missing or delay is None:
                hint = PIN_HINT if missing else "GitHub is not reachable"
                raise RuntimeError(f"cannot download {url}: {exc} ({hint})") from exc
            time.sleep(delay)
    raise AssertionError("unreachable")


def _read(pin: dict) -> dict[str, bytes]:
    """Every schema of *pin*, by its path in the contract repo."""
    repo, commit = pin["contract_repo"], pin["commit_sha"]
    archive = _download(f"https://codeload.github.com/{repo}/tar.gz/{commit}")
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        root = f"{repo.split('/')[1]}-{commit}"
        for name in pin["schemas"].values():
            try:
                contents[name] = tar.extractfile(f"{root}/{name}").read()
            except KeyError as exc:
                raise RuntimeError(f"{name} is not in {repo} at {commit} ({PIN_HINT})") from exc
            json.loads(contents[name])
    return contents


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def hashes(pin: dict) -> dict[str, str]:
    """The SHA-256 of every schema of *pin*, for the ``sha256`` entry of a new pin."""
    return {name: _sha256(content) for name, content in _read(pin).items()}


def fetch(pin: dict, dest: Path) -> Path:
    """Make sure *dest* holds every schema of *pin* with the pinned hash, then return it."""
    expected = pin.get("sha256", {})
    missing = set(pin["schemas"].values()) - set(expected)
    if missing:
        raise RuntimeError(f"no sha256 in contract-pin.json for {', '.join(sorted(missing))}")
    paths = {name: dest / name.removeprefix("schemas/") for name in pin["schemas"].values()}
    if all(p.is_file() and _sha256(p.read_bytes()) == expected[n] for n, p in paths.items()):
        return dest
    contents = _read(pin)
    for name, content in contents.items():
        actual = _sha256(content)
        if actual != expected[name]:
            raise RuntimeError(f"{name}: SHA-256 {actual} is not the pinned {expected[name]}")
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.partial")
        partial.write_bytes(contents[name])
        os.replace(partial, path)  # an interrupted download never looks complete
    return dest


def cached(pin: dict | None = None) -> Path:
    """The local directory with the schemas of *pin* (default: this repo's pin)."""
    pin = pin or json.loads(PIN_FILE.read_text(encoding="utf-8"))
    return fetch(pin, CACHE / pin["commit_sha"])


def update_hashes() -> None:
    """Write the hashes of the pinned commit into contract-pin.json."""
    pin = json.loads(PIN_FILE.read_text(encoding="utf-8"))
    pin["sha256"] = hashes(pin)
    PIN_FILE.write_text(json.dumps(pin, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--update-hashes"]:
        update_hashes()
    elif len(sys.argv) > 1:
        print(fetch(json.loads(PIN_FILE.read_text(encoding="utf-8")), Path(sys.argv[1])))
    else:
        print(cached())

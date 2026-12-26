#!/usr/bin/env python3
"""Download the message schemas from medtech-telemetry-contract at the pinned commit.

This repo keeps no copy. contract-pin.json names the commit and the schema files.

    python scripts/contract_schemas.py          download once into .contract-schemas/<commit>/
    python scripts/contract_schemas.py DIR      write into DIR, e.g. while building an image

Both print the directory. Its layout is the one on the device: vitals/vitals.schema.json.
A commit never changes, so a downloaded file stays valid. Never call this at runtime.
"""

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


def fetch(pin: dict, dest: Path) -> Path:
    """Make sure *dest* holds every schema of *pin*, then return it."""
    paths = {name: dest / name.removeprefix("schemas/") for name in pin["schemas"].values()}
    if all(path.is_file() for path in paths.values()):
        return dest
    repo, commit = pin["contract_repo"], pin["commit_sha"]
    archive = _download(f"https://codeload.github.com/{repo}/tar.gz/{commit}")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        root = f"{repo.split('/')[1]}-{commit}"
        for name, path in paths.items():
            try:
                content = tar.extractfile(f"{root}/{name}").read()
            except KeyError as exc:
                raise RuntimeError(f"{name} is not in {repo} at {commit} ({PIN_HINT})") from exc
            json.loads(content)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.partial")
            partial.write_bytes(content)
            os.replace(partial, path)  # an interrupted download never looks complete
    return dest


def cached(pin: dict | None = None) -> Path:
    """The local directory with the schemas of *pin* (default: this repo's pin)."""
    pin = pin or json.loads(PIN_FILE.read_text(encoding="utf-8"))
    return fetch(pin, CACHE / pin["commit_sha"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(fetch(json.loads(PIN_FILE.read_text(encoding="utf-8")), Path(sys.argv[1])))
    else:
        print(cached())

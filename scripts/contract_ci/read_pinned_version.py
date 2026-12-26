#!/usr/bin/env python3
"""Read the pinned contract tag from contract-pin.json."""

import json
from pathlib import Path

print(json.loads(Path("contracts/vitals/contract-pin.json").read_text(encoding="utf-8"))["tag"])

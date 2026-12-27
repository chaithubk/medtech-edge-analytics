"""Alarm rules: fixed limits read from a JSON file."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

DEFAULT_RULES_PATH = Path(__file__).with_name("rules.json")
PRIORITIES = ("HIGH", "MEDIUM", "LOW")


@dataclass(frozen=True)
class LimitRule:
    """Raise when a signal is past ``limit``; clear when it is back at ``clear_at``."""

    code: str
    signal: str
    priority: str
    above: bool
    limit: float
    clear_at: float
    worse_by: float
    raise_count: int
    clear_count: int

    def breached(self, value: float) -> bool:
        """Return True if ``value`` is past the limit. The limit itself is not a breach."""
        return value > self.limit if self.above else value < self.limit

    def recovered(self, value: float) -> bool:
        """Return True if ``value`` is at or inside the clear level."""
        return value <= self.clear_at if self.above else value >= self.clear_at

    def worsened(self, value: float, acked_value: float) -> bool:
        """Return True if ``value`` is ``worse_by`` past the value that was acknowledged.

        An acknowledged value inside the limit counts as the limit itself. A fall to 0
        always counts, however small: the heart or the breathing stopped.
        """
        if self.above:
            return value >= max(acked_value, self.limit) + self.worse_by
        start = min(acked_value, self.limit)
        return value <= start - self.worse_by or value <= 0 < start


def _limit_rule(raw: dict) -> LimitRule:
    if raw["raise"] not in ("above", "below"):
        raise ValueError(f"{raw['code']}: raise must be 'above' or 'below'")
    rule = LimitRule(
        code=raw["code"],
        signal=raw["signal"],
        priority=raw["priority"],
        above=raw["raise"] == "above",
        limit=float(raw["limit"]),
        clear_at=float(raw["clear_at"]),
        worse_by=float(raw["worse_by"]),
        raise_count=int(raw["raise_count"]),
        clear_count=int(raw["clear_count"]),
    )
    if rule.breached(rule.clear_at):
        raise ValueError(f"{rule.code}: clear_at {rule.clear_at} is past the limit {rule.limit}")
    if not rule.worse_by > 0:
        raise ValueError(f"{rule.code}: worse_by must be above 0")
    if rule.raise_count < 1 or rule.clear_count < 1:
        raise ValueError(f"{rule.code}: raise_count and clear_count must be at least 1")
    return rule


def load_rules(
    path: Union[str, Path] = DEFAULT_RULES_PATH,
) -> Tuple[List[LimitRule], Dict[str, str]]:
    """Load limit rules and technical alarm priorities.

    Raises:
        ValueError: The file is not a usable rule set. Callers must not start
            with a partial one.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        limits = [_limit_rule(item) for item in raw["limits"]]
        technical = dict(raw["technical"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid alarm rules in {path}: {exc!r}") from exc
    codes = [rule.code for rule in limits] + list(technical)
    if len(codes) != len(set(codes)):
        raise ValueError(f"Duplicate alarm code in {path}")
    for priority in [rule.priority for rule in limits] + list(technical.values()):
        if priority not in PRIORITIES:
            raise ValueError(f"Unknown alarm priority {priority!r} in {path}")
    return limits, technical

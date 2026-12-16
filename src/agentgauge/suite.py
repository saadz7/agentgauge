"""Suites are JSON files, so cases can be reviewed and diffed like code."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .graders import GRADERS


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    graders: list[dict[str, Any]]
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Suite:
    name: str
    cases: list[Case]


class SuiteError(ValueError):
    pass


def parse_suite(data: dict[str, Any]) -> Suite:
    cases, seen = [], set()
    for number, raw in enumerate(data.get("cases", []), 1):
        label = raw.get("id", f"case {number}")
        missing = {"id", "prompt", "graders"} - raw.keys()
        if missing:
            raise SuiteError(f"{label}: missing {', '.join(sorted(missing))}")
        if not raw["graders"]:
            raise SuiteError(f"{label}: needs at least one grader, or it can never fail")
        if raw["id"] in seen:
            raise SuiteError(f"{label}: duplicate id")
        for grader in raw["graders"]:
            if grader.get("type") not in GRADERS:
                raise SuiteError(f"{label}: unknown grader {grader.get('type')!r}")
        seen.add(raw["id"])
        cases.append(Case(raw["id"], raw["prompt"], raw["graders"], raw.get("tags", [])))
    if not cases:
        raise SuiteError("suite has no cases")
    return Suite(data.get("name", "unnamed"), cases)


def load_suite(path: str | Path) -> Suite:
    return parse_suite(json.loads(Path(path).read_text(encoding="utf-8")))

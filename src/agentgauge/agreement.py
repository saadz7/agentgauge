"""Check a judge against human labels before trusting it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .graders import judge
from .stats import cohens_kappa
from .trajectory import Trajectory


@dataclass(frozen=True)
class Labelled:
    prompt: str
    answer: str
    human_pass: bool


@dataclass(frozen=True)
class Agreement:
    kappa: float
    too_lenient: list[Labelled]
    """The judge passed what a person failed. Usually the costly direction."""
    too_strict: list[Labelled]


def measure_judge(items: Sequence[Labelled], criterion: str, ask: Callable[[str], str]) -> Agreement:
    verdicts = [judge(Trajectory(i.answer), criterion, ask, i.prompt).passed for i in items]
    pairs = list(zip(items, verdicts, strict=True))
    return Agreement(
        kappa=cohens_kappa([i.human_pass for i in items], verdicts),
        too_lenient=[i for i, v in pairs if v and not i.human_pass],
        too_strict=[i for i, v in pairs if not v and i.human_pass],
    )

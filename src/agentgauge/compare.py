"""Compare two runs of the same suite and decide whether the difference is real."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

from .runner import RunResult
from .stats import paired_bootstrap, sign_flip_p


@dataclass(frozen=True)
class Comparison:
    baseline: str
    candidate: str
    difference: float
    interval: tuple[float, float]
    p_value: float
    regressed: list[str]
    improved: list[str]
    verdict: str
    """``better``, ``worse``, ``inconclusive``, or ``blocked`` when a critical case regressed."""
    blocked_by: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        low, high = self.interval
        lines = [
            f"{self.baseline} -> {self.candidate}: {self.difference:+.1%} "
            f"(95% interval {low:+.1%} to {high:+.1%}, p = {self.p_value:.3f})",
            f"verdict: {self.verdict}",
        ]
        if self.regressed:
            lines.append(f"  regressed: {', '.join(self.regressed)}")
        if self.improved:
            lines.append(f"  improved:  {', '.join(self.improved)}")
        if self.blocked_by:
            lines.append(f"  critical:  {', '.join(self.blocked_by)}")
        if self.verdict == "inconclusive":
            lines.append("  Not enough evidence either way. Add cases before adding trials.")
        return "\n".join(lines)


def compare(
    baseline: RunResult,
    candidate: RunResult,
    alpha: float = 0.05,
    critical: Collection[str] = (),
) -> Comparison:
    """Cases tagged as ``critical`` may not get worse at all, whatever happens to the average."""
    old = {c.id: c.pass_rate for c in baseline.cases}
    new = {c.id: c.pass_rate for c in candidate.cases}
    if old.keys() != new.keys():
        raise ValueError(f"runs cover different cases: {sorted(old.keys() ^ new.keys())}")
    differences = [new[i] - old[i] for i in old]
    mean = sum(differences) / len(differences)
    p = sign_flip_p(differences)
    verdict = "inconclusive" if p >= alpha else ("better" if mean > 0 else "worse")
    regressed = [i for i in old if new[i] < old[i]]
    tags = {c.id: set(c.tags) for c in candidate.cases}
    blocked_by = [i for i in regressed if tags[i] & set(critical)]
    if blocked_by:
        verdict = "blocked"
    return Comparison(
        baseline=baseline.label,
        candidate=candidate.label,
        difference=mean,
        interval=paired_bootstrap(differences),
        p_value=p,
        regressed=regressed,
        improved=[i for i in old if new[i] > old[i]],
        verdict=verdict,
        blocked_by=blocked_by,
    )

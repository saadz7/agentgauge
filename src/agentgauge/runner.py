from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .graders import Grade, grade
from .stats import wilson
from .suite import Case, Suite
from .trajectory import Trajectory

Agent = Callable[[str], Trajectory]


@dataclass(frozen=True)
class Trial:
    passed: bool
    grades: list[Grade]
    trajectory: Trajectory


@dataclass(frozen=True)
class CaseResult:
    id: str
    tags: list[str]
    trials: list[Trial]

    @property
    def pass_rate(self) -> float:
        return sum(t.passed for t in self.trials) / len(self.trials)

    @property
    def flaky(self) -> bool:
        return 0 < self.pass_rate < 1


@dataclass(frozen=True)
class RunResult:
    suite: str
    label: str
    cases: list[CaseResult]

    @property
    def pass_rate(self) -> float:
        return sum(c.pass_rate for c in self.cases) / len(self.cases)

    def by_tag(self) -> dict[str, float]:
        tags = sorted({t for c in self.cases for t in c.tags})
        groups = {t: [c.pass_rate for c in self.cases if t in c.tags] for t in tags}
        return {t: sum(v) / len(v) for t, v in groups.items()}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RunResult:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cases = [
            CaseResult(
                c["id"],
                c["tags"],
                [
                    Trial(
                        t["passed"],
                        [Grade(**g) for g in t["grades"]],
                        Trajectory.from_dict(t["trajectory"]),
                    )
                    for t in c["trials"]
                ],
            )
            for c in data["cases"]
        ]
        return cls(data["suite"], data["label"], cases)

    def to_text(self) -> str:
        solid = sum(c.pass_rate == 1 for c in self.cases)
        low, high = wilson(solid, len(self.cases))
        lines = [
            f"{self.label}: {self.pass_rate:.0%} mean pass rate over {len(self.cases)} cases",
            f"  {solid} passed every trial (95% interval {low:.0%} to {high:.0%})",
        ]
        lines += [f"  {tag:<16} {rate:.0%}" for tag, rate in self.by_tag().items()]
        for c in self.cases:
            if c.pass_rate < 1:
                bad = next(t for t in c.trials if not t.passed)
                why = next(g.reason for g in bad.grades if not g.passed)
                mark = "flaky" if c.flaky else "FAIL"
                lines.append(f"  {mark:<5} {c.id} ({c.pass_rate:.0%}): {why}")
        return "\n".join(lines)


def _trial(agent: Agent, case: Case, ask: Callable[[str], str] | None) -> Trial:
    try:
        trajectory = agent(case.prompt)
    except Exception as exc:  # an agent crash is a failed trial, not a failed run
        crash = Trajectory(output="", stop_reason="error")
        return Trial(False, [Grade(False, f"{type(exc).__name__}: {exc}")], crash)
    grades = [grade(trajectory, spec, {"ask": ask, "prompt": case.prompt}) for spec in case.graders]
    return Trial(all(g.passed for g in grades), grades, trajectory)


def run_suite(
    suite: Suite,
    agent: Agent,
    *,
    label: str = "run",
    trials: int = 3,
    workers: int = 4,
    ask: Callable[[str], str] | None = None,
) -> RunResult:
    """Run every case ``trials`` times. Agents are not deterministic, so once is not enough."""
    jobs = [(case, n) for case in suite.cases for n in range(trials)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = list(pool.map(lambda job: _trial(agent, job[0], ask), jobs))
    cases = [
        CaseResult(case.id, case.tags, done[i * trials : (i + 1) * trials])
        for i, case in enumerate(suite.cases)
    ]
    return RunResult(suite.name, label, cases)

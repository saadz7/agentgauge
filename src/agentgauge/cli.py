from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable, Sequence
from typing import Any

from .compare import compare
from .runner import RunResult, run_suite
from .suite import load_suite


def _load(target: str) -> Callable[..., Any]:
    """Resolve ``package.module:name``. The current directory is importable, as with pytest."""
    module, _, name = target.partition(":")
    if not name:
        raise ValueError(f"expected module:name, got {target!r}")
    sys.path.insert(0, "")
    return getattr(importlib.import_module(module), name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentgauge", description="Test agents and compare versions.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run a suite against an agent")
    run.add_argument("suite")
    run.add_argument("--agent", required=True, metavar="module:name")
    run.add_argument("--judge", metavar="module:name", help="function used by judge graders")
    run.add_argument("--trials", type=int, default=3)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--label", default="run")
    run.add_argument("--out", help="save the full result as JSON")

    diff = commands.add_parser("compare", help="compare two saved runs; exit 1 if worse or blocked")
    diff.add_argument("baseline")
    diff.add_argument("candidate")
    diff.add_argument("--alpha", type=float, default=0.05)

    diff.add_argument(
        "--critical", action="append", default=[], metavar="TAG", help="cases with this tag may not regress"
    )

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            result = run_suite(
                load_suite(args.suite),
                _load(args.agent),
                label=args.label,
                trials=args.trials,
                workers=args.workers,
                ask=_load(args.judge) if args.judge else None,
            )
            if args.out:
                result.save(args.out)
            print(result.to_text())
            return 0
        outcome = compare(
            RunResult.load(args.baseline), RunResult.load(args.candidate), args.alpha, args.critical
        )
        print(outcome.to_text())
        return 1 if outcome.verdict in {"worse", "blocked"} else 0
    except (OSError, ValueError, ImportError, AttributeError) as exc:
        print(f"agentgauge: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

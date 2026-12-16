"""agentgauge: test Claude agents, and tell a real improvement from noise."""

from .agent import ClaudeAgent, Tool
from .compare import Comparison, compare
from .graders import Grade, register
from .runner import CaseResult, RunResult, run_suite
from .suite import Case, Suite, load_suite
from .trajectory import ToolCall, Trajectory

__version__ = "0.1.0"
__all__ = [
    "Case",
    "CaseResult",
    "ClaudeAgent",
    "Comparison",
    "Grade",
    "RunResult",
    "Suite",
    "Tool",
    "ToolCall",
    "Trajectory",
    "compare",
    "load_suite",
    "register",
    "run_suite",
]

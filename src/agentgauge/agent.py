"""A minimal Claude tool-use loop that records a trajectory."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .trajectory import ToolCall, Trajectory


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    run: Callable[..., Any]

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


class ClaudeAgent:
    """Call it with a prompt, get a :class:`Trajectory` back."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        system: str = "",
        tools: Sequence[Tool] = (),
        max_tokens: int = 2048,
        max_turns: int = 10,
    ) -> None:
        self.client = client
        self.model = model
        self.system = system
        self.tools = {t.name: t for t in tools}
        self.max_tokens = max_tokens
        self.max_turns = max_turns

    def __call__(self, prompt: str) -> Trajectory:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        calls: list[ToolCall] = []
        tokens_in = tokens_out = 0
        options: dict[str, Any] = {"cache_control": {"type": "ephemeral"}}
        if self.system:
            options["system"] = self.system
        if self.tools:
            options["tools"] = [t.definition() for t in self.tools.values()]

        for turn in range(1, self.max_turns + 1):
            response = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, messages=messages, **options
            )
            usage = response.usage
            tokens_in += (
                usage.input_tokens
                + (getattr(usage, "cache_read_input_tokens", 0) or 0)
                + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
            )
            tokens_out += usage.output_tokens
            text = "".join(b.text for b in response.content if b.type == "text")
            if response.stop_reason != "tool_use":
                return Trajectory(text, calls, tokens_in, tokens_out, turn, response.stop_reason)

            results = []
            for block in response.content:
                if block.type == "tool_use":
                    result, failed = self._run(block.name, block.input)
                    calls.append(ToolCall(block.name, dict(block.input), failed))
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                            "is_error": failed,
                        }
                    )
            # All results go back in one user message, as parallel tool use requires.
            messages += [
                {"role": "assistant", "content": response.content},
                {"role": "user", "content": results},
            ]
        return Trajectory(text, calls, tokens_in, tokens_out, self.max_turns, "max_turns")

    def _run(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return f"unknown tool {name}", True
        try:
            result = tool.run(**arguments)
        except Exception as exc:  # the model should see the error and recover
            return f"{type(exc).__name__}: {exc}", True
        return (result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)), False


def judge_with(client: Any, model: str) -> Callable[[str], str]:
    """Build the ``ask`` function that ``judge`` graders need."""

    def ask(prompt: str) -> str:
        response = client.messages.create(
            model=model, max_tokens=1024, messages=[{"role": "user", "content": prompt}]
        )
        return "".join(b.text for b in response.content if b.type == "text")

    return ask

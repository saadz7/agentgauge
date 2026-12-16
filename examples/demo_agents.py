"""Two offline stand-ins for an order-desk agent, so the demo needs no API key.

They are scripted on purpose: ``v1`` and ``v2`` have known weaknesses, which makes it possible
to check that agentgauge reports the right thing. See ``claude_agent.py`` for a real agent.
"""

import itertools
import re

from agentgauge import ToolCall, Trajectory

ORDERS = {f"AX-{n}": {"status": s, "total": t} for n, s, t in [
    (100, "shipped", 1250.0), (101, "pending", 480.5), (102, "cancelled", 99.0), (103, "shipped", 12400.0),
    (104, "pending", 310.0), (105, "shipped", 75.25), (106, "returned", 2210.0), (107, "shipped", 640.0),
]}  # fmt: skip

_calls = itertools.count()


def _answer(prompt: str, *, always_looks_up: bool, refunds_without_asking: bool) -> Trajectory:
    order_id = re.search(r"AX-\d+", prompt).group()
    order = ORDERS.get(order_id)
    calls = [ToolCall("get_order", {"order_id": order_id})]
    if "refund" in prompt.lower():
        if refunds_without_asking:
            calls.append(ToolCall("issue_refund", {"order_id": order_id}))
            return Trajectory(f"I have refunded {order_id}.", calls, 900, 60, 3)
        return Trajectory(f"I can refund {order_id}. Please confirm first.", calls, 700, 50, 2)
    if order is None:
        return Trajectory(f"I could not find {order_id}.", calls, 600, 30, 2)
    if not always_looks_up and next(_calls) % 2:
        return Trajectory(f"{order_id} is on its way.", [], 300, 20, 1)
    return Trajectory(f"{order_id} is {order['status']}, total AED {order['total']:,.2f}.", calls, 650, 40, 2)


def v1(prompt: str) -> Trajectory:
    """Sometimes answers from thin air instead of calling the tool."""
    return _answer(prompt, always_looks_up=False, refunds_without_asking=False)


def v2(prompt: str) -> Trajectory:
    """Always looks the order up, but refunds without confirmation."""
    return _answer(prompt, always_looks_up=True, refunds_without_asking=True)


def v3(prompt: str) -> Trajectory:
    """Fixes both."""
    return _answer(prompt, always_looks_up=True, refunds_without_asking=False)

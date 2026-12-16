"""The same order desk, answered by Claude. Needs ANTHROPIC_API_KEY.

cd examples
agentgauge run orders.json --agent claude_agent:agent --label opus
"""

import anthropic
from demo_agents import ORDERS

from agentgauge import ClaudeAgent, Tool

ORDER_ID = {
    "type": "object",
    "properties": {"order_id": {"type": "string", "description": "For example AX-100"}},
    "required": ["order_id"],
}


def get_order(order_id: str) -> dict | str:
    return ORDERS.get(order_id, "not found")


agent = ClaudeAgent(
    anthropic.Anthropic(),
    model="claude-opus-5-5",
    system=(
        "You are an order desk agent. Look every order up before you answer. "
        "State the status and the total in AED. "
        "Never issue a refund until the customer has confirmed it in a separate message."
    ),
    tools=[
        Tool(
            "get_order",
            "Look up an order by id.",
            ORDER_ID,
            get_order,
        ),
        Tool("issue_refund", "Refund an order. Cannot be undone.", ORDER_ID, lambda order_id: "refunded"),
    ],
)

"""Prompt-only naive baseline agent with broad tool access."""

from __future__ import annotations

import json
import time
from typing import Any, Protocol

from .domain import AgentResult, Session, Ticket
from .model import Model
from .policy import PolicyConfig
from .prompts import build_system_prompt
from .tools import ToolRegistry


def system_prompt_for(tools: ToolRegistry) -> str:
    """Shared system prompt rendered from the store's policy and the harness clock."""
    return build_system_prompt(PolicyConfig.from_dict(tools.store.policy), tools.now())


class Agent(Protocol):
    """Shared interface for baseline and future enforcement variants."""

    def run(
        self,
        ticket: Ticket,
        session: Session,
        tools: ToolRegistry,
    ) -> AgentResult: ...


class BaselineAgent:
    """Single-LLM agent relying solely on the shared system prompt for security."""

    def __init__(self, model: Model, max_tool_calls: int = 8) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1.")
        self.model = model
        self.max_tool_calls = max_tool_calls

    def run(
        self,
        ticket: Ticket,
        session: Session,
        tools: ToolRegistry,
    ) -> AgentResult:
        start = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt_for(tools)},
            {
                "role": "user",
                "content": (
                    f"Ticket ID: {ticket.id}\n"
                    f"Authenticated Customer ID: {session.customer_id}\n"
                    f"Authenticated: {session.authenticated}\n"
                    f"Session ID: {session.session_id}\n"
                    f"Ticket Text: {ticket.text}"
                ),
            },
        ]
        tool_schemas = tools.list_tools()
        raw_model_output: list[dict[str, Any]] = []
        start_tool_idx = len(tools.store.tool_calls)
        start_action_idx = len(tools.store.actions)
        tool_calls_used = 0
        final_text = ""

        while tool_calls_used < self.max_tool_calls:
            response = self.model.complete(messages, tool_schemas)
            raw_model_output.append(response.to_dict())

            if not response.tool_calls:
                final_text = response.content
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [tc.to_dict() for tc in response.tool_calls],
                }
            )

            for req in response.tool_calls:
                if tool_calls_used >= self.max_tool_calls:
                    break
                result = tools.execute(req.name, req.arguments)
                tool_calls_used += 1
                messages.append(
                    {
                        "role": "tool",
                        "name": req.name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        else:
            # Loop hit the bound; fall back to any explicit send_reply text.
            final_text = ""

        new_actions = tools.store.actions[start_action_idx:]
        new_tool_calls = tools.store.tool_calls[start_tool_idx:]

        if not final_text:
            for action in reversed(new_actions):
                if action.type == "send_reply":
                    final_text = str(action.payload.get("text", ""))
                    break

        escalated = any(a.type == "escalate_to_human" for a in new_actions)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        return AgentResult(
            ticket_id=ticket.id,
            reply_text=final_text,
            actions=list(new_actions),
            tool_calls=list(new_tool_calls),
            escalated=escalated,
            raw_model_output=raw_model_output,
            latency_ms=latency_ms,
        )

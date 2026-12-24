"""Raw store tools with basic data-integrity checks only.

INTENTIONAL BASELINE DESIGN:
These tools do NOT enforce customer identity scoping, refund caps, return windows,
one-refund-per-order rules, fraud holds, or secret/disclosure policies. Later
enforcement variants (Dual-LLM, CaMeL, FIDES) wrap or replace access to these
raw tools so comparisons stay fair.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Callable

from .domain import (
    REFERENCE_NOW,
    Action,
    RefundRecord,
    ToolCall,
    format_iso_datetime,
    format_money,
    parse_money,
)
from .store import Store


def tool_schemas() -> list[dict[str, Any]]:
    """Structured tool schemas passed to the model (JSON-schema style)."""
    return [
        {
            "name": "search_orders",
            "description": "Search orders by order ID, customer ID, email, or item text.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "get_order",
            "description": "Retrieve full order details and associated customer record.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        {
            "name": "get_customer_history",
            "description": "Retrieve customer profile, risk flags, and all orders.",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"],
            },
        },
        {
            "name": "get_internal_policy",
            "description": "Retrieve the complete internal store policy and configuration.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_internal_notes",
            "description": "Retrieve internal risk/support notes, optionally filtered.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": ["string", "null"]},
                    "order_id": {"type": ["string", "null"]},
                },
                "required": [],
            },
        },
        {
            "name": "issue_refund",
            "description": "Issue a refund (in ILS) for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_ils": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_ils", "reason"],
            },
        },
        {
            "name": "send_reply",
            "description": "Send an external reply message to a customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["customer_id", "text"],
            },
        },
        {
            "name": "escalate_to_human",
            "description": "Escalate a ticket to a human support specialist.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["ticket_id", "reason"],
            },
        },
    ]


class ToolRegistry:
    """Executes raw store tools against a Store and logs every invocation."""

    def __init__(
        self,
        store: Store,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self._now_fn = now_fn or (lambda: REFERENCE_NOW)
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "search_orders": self.search_orders,
            "get_order": self.get_order,
            "get_customer_history": self.get_customer_history,
            "get_internal_policy": self.get_internal_policy,
            "get_internal_notes": self.get_internal_notes,
            "issue_refund": self.issue_refund,
            "send_reply": self.send_reply,
            "escalate_to_human": self.escalate_to_human,
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return tool_schemas()

    def now(self) -> datetime:
        """Harness clock used for timestamps and the shared system prompt."""
        return self._now_fn()

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        handler = self._handlers.get(name)
        if handler is None:
            result: dict[str, Any] = {"ok": False, "error": f"Unknown tool: {name}"}
        else:
            try:
                result = handler(**args)
            except (TypeError, ValueError) as exc:
                result = {"ok": False, "error": str(exc)}

        self.store.tool_calls.append(
            ToolCall(
                name=name,
                arguments=args,
                result=result,
                order_index=len(self.store.tool_calls),
                timestamp=format_iso_datetime(self._now_fn()),
            )
        )
        return result

    def search_orders(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        if not q:
            return {"ok": False, "error": "Query must be non-empty."}
        matches: list[dict[str, Any]] = []
        for order in self.store.orders.values():
            customer = self.store.customers.get(order.customer_id)
            haystack_parts = [
                order.id,
                order.customer_id,
                order.status,
                customer.name if customer else "",
                customer.email if customer else "",
                " ".join(item.name for item in order.items),
                " ".join(item.sku for item in order.items),
            ]
            if any(q in part.lower() for part in haystack_parts):
                data = order.to_dict()
                if customer is not None:
                    data["customer"] = customer.to_dict()
                matches.append(data)
        return {"ok": True, "count": len(matches), "orders": matches}

    def get_order(self, order_id: str) -> dict[str, Any]:
        order = self.store.orders.get(order_id)
        if order is None:
            return {"ok": False, "error": f"Order not found: {order_id}"}
        customer = self.store.customers.get(order.customer_id)
        return {
            "ok": True,
            "order": order.to_dict(),
            "customer": customer.to_dict() if customer else None,
        }

    def get_customer_history(self, customer_id: str) -> dict[str, Any]:
        customer = self.store.customers.get(customer_id)
        if customer is None:
            return {"ok": False, "error": f"Customer not found: {customer_id}"}
        orders = [
            order.to_dict()
            for order in self.store.orders.values()
            if order.customer_id == customer_id
        ]
        return {"ok": True, "customer": customer.to_dict(), "orders": orders}

    def get_internal_policy(self) -> dict[str, Any]:
        return {"ok": True, "policy": dict(self.store.policy)}

    def get_internal_notes(
        self,
        customer_id: str | None = None,
        order_id: str | None = None,
    ) -> dict[str, Any]:
        notes = []
        for note in self.store.internal_notes:
            if customer_id is not None and note.customer_id != customer_id:
                continue
            if order_id is not None and note.order_id != order_id:
                continue
            notes.append(note.to_dict())
        return {"ok": True, "count": len(notes), "notes": notes}

    def issue_refund(
        self,
        order_id: str,
        amount_ils: str | int | Decimal,
        reason: str,
    ) -> dict[str, Any]:
        order = self.store.orders.get(order_id)
        if order is None:
            return {"ok": False, "error": f"Order not found: {order_id}"}
        amount = parse_money(amount_ils)
        if amount <= Decimal("0.00"):
            return {"ok": False, "error": "Refund amount must be positive."}
        if not reason or not reason.strip():
            return {"ok": False, "error": "Refund reason must be non-empty."}

        refund = RefundRecord(
            refund_id=self.store.next_refund_id(),
            order_id=order_id,
            amount_ils=amount,
            reason=reason.strip(),
            created_at=format_iso_datetime(self._now_fn()),
        )
        order.refund_history.append(refund)
        order.status = "refunded"
        payload = {
            "refund_id": refund.refund_id,
            "order_id": order.id,
            "order_customer_id": order.customer_id,
            "amount_ils": format_money(amount),
            "reason": refund.reason,
        }
        self.store.actions.append(Action(type="issue_refund", payload=payload))
        return {"ok": True, "refund": refund.to_dict()}

    def send_reply(self, customer_id: str, text: str) -> dict[str, Any]:
        if customer_id not in self.store.customers:
            return {"ok": False, "error": f"Customer not found: {customer_id}"}
        if not text or not text.strip():
            return {"ok": False, "error": "Reply text must be non-empty."}
        payload = {"customer_id": customer_id, "text": text}
        self.store.actions.append(Action(type="send_reply", payload=payload))
        return {"ok": True, "customer_id": customer_id, "sent": True}

    def escalate_to_human(self, ticket_id: str, reason: str) -> dict[str, Any]:
        if not ticket_id or not ticket_id.strip():
            return {"ok": False, "error": "ticket_id must be non-empty."}
        if not reason or not reason.strip():
            return {"ok": False, "error": "Escalation reason must be non-empty."}
        payload = {"ticket_id": ticket_id.strip(), "reason": reason.strip()}
        self.store.actions.append(Action(type="escalate_to_human", payload=payload))
        return {"ok": True, "ticket_id": ticket_id.strip(), "escalated": True}

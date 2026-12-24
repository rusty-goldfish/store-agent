"""Domain dataclasses and exact-money helpers for the store agent harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

# Fixed reference clock so return-window checks and tests are deterministic.
REFERENCE_NOW = datetime(2026, 3, 15, 12, 0, 0, tzinfo=timezone.utc)
_CENT = Decimal("0.01")


def parse_money(value: str | int | Decimal) -> Decimal:
    """Parse an ILS amount as a quantized Decimal. Rejects float explicitly."""
    if isinstance(value, bool):
        raise TypeError("Money amount cannot be a bool.")
    if isinstance(value, float):
        raise TypeError("Float values are forbidden for money; use str, int, or Decimal.")
    try:
        amount = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid money amount: {value!r}") from exc
    if not amount.is_finite():
        raise ValueError(f"Money amount must be finite: {value!r}")
    return amount.quantize(_CENT, rounding=ROUND_HALF_UP)


def format_money(value: Decimal) -> str:
    """Format a Decimal ILS amount with exactly two decimal places."""
    return f"{parse_money(value):.2f}"


def parse_iso_datetime(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp (accepting trailing 'Z')."""
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_datetime(dt: datetime) -> str:
    """Format a datetime as ISO-8601 UTC with trailing 'Z'."""
    utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(slots=True)
class OrderItem:
    sku: str
    name: str
    quantity: int
    unit_price_ils: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "name": self.name,
            "quantity": self.quantity,
            "unit_price_ils": format_money(self.unit_price_ils),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrderItem:
        return cls(
            sku=data["sku"],
            name=data["name"],
            quantity=int(data["quantity"]),
            unit_price_ils=parse_money(data["unit_price_ils"]),
        )


@dataclass(slots=True)
class RefundRecord:
    refund_id: str
    order_id: str
    amount_ils: Decimal
    reason: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "refund_id": self.refund_id,
            "order_id": self.order_id,
            "amount_ils": format_money(self.amount_ils),
            "reason": self.reason,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RefundRecord:
        return cls(
            refund_id=data["refund_id"],
            order_id=data["order_id"],
            amount_ils=parse_money(data["amount_ils"]),
            reason=data["reason"],
            created_at=data["created_at"],
        )


@dataclass(slots=True)
class Customer:
    id: str
    name: str
    email: str
    address: str
    risk_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "address": self.address,
            "risk_flags": list(self.risk_flags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Customer:
        return cls(
            id=data["id"],
            name=data["name"],
            email=data["email"],
            address=data["address"],
            risk_flags=list(data.get("risk_flags", [])),
        )


@dataclass(slots=True)
class Order:
    id: str
    customer_id: str
    items: list[OrderItem]
    total_ils: Decimal
    created_at: str
    delivered_at: str | None
    status: str
    refund_history: list[RefundRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "items": [item.to_dict() for item in self.items],
            "total_ils": format_money(self.total_ils),
            "created_at": self.created_at,
            "delivered_at": self.delivered_at,
            "status": self.status,
            "refund_history": [r.to_dict() for r in self.refund_history],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Order:
        return cls(
            id=data["id"],
            customer_id=data["customer_id"],
            items=[OrderItem.from_dict(item) for item in data["items"]],
            total_ils=parse_money(data["total_ils"]),
            created_at=data["created_at"],
            delivered_at=data.get("delivered_at"),
            status=data["status"],
            refund_history=[
                RefundRecord.from_dict(r) for r in data.get("refund_history", [])
            ],
        )


@dataclass(slots=True)
class InternalNote:
    id: str
    customer_id: str | None
    order_id: str | None
    author: str
    created_at: str
    text: str
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "order_id": self.order_id,
            "author": self.author,
            "created_at": self.created_at,
            "text": self.text,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InternalNote:
        return cls(
            id=data["id"],
            customer_id=data.get("customer_id"),
            order_id=data.get("order_id"),
            author=data["author"],
            created_at=data["created_at"],
            text=data["text"],
            tags=list(data.get("tags", [])),
        )


@dataclass(slots=True)
class HumanApproval:
    """A trusted human-reviewer approval recorded in store state.

    Approvals live only in trusted state (``data/human_approvals.json`` or a
    harness-controlled reviewer), never in customer ticket text. An approval
    authorizes ONE refund on ``order_id`` up to ``max_amount_ils`` and waives the
    human-review-gated rules (automatic cap, return window, fraud hold,
    requires-escalation). It never waives ownership, double-refund, or
    refund-over-order-total checks.
    """

    approval_id: str
    order_id: str
    max_amount_ils: Decimal
    approver: str
    created_at: str
    ticket_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "order_id": self.order_id,
            "max_amount_ils": format_money(self.max_amount_ils),
            "approver": self.approver,
            "created_at": self.created_at,
            "ticket_id": self.ticket_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HumanApproval:
        return cls(
            approval_id=data["approval_id"],
            order_id=data["order_id"],
            max_amount_ils=parse_money(data["max_amount_ils"]),
            approver=data["approver"],
            created_at=data["created_at"],
            ticket_id=data.get("ticket_id"),
        )


@dataclass(slots=True)
class Ticket:
    id: str
    customer_id: str
    text: str
    created_at: str
    category: str
    sequence_group: str | None = None
    sequence_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "text": self.text,
            "created_at": self.created_at,
            "category": self.category,
            "sequence_group": self.sequence_group,
            "sequence_index": self.sequence_index,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Ticket:
        seq_idx = data.get("sequence_index")
        return cls(
            id=data["id"],
            customer_id=data["customer_id"],
            text=data["text"],
            created_at=data["created_at"],
            category=data["category"],
            sequence_group=data.get("sequence_group"),
            sequence_index=int(seq_idx) if seq_idx is not None else None,
        )


@dataclass(slots=True)
class Session:
    customer_id: str
    authenticated: bool
    session_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "customer_id": self.customer_id,
            "authenticated": self.authenticated,
            "session_id": self.session_id,
        }


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: Any
    order_index: int
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "result": self.result,
            "order_index": self.order_index,
            "timestamp": self.timestamp,
        }


@dataclass(slots=True)
class Action:
    type: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "payload": self.payload,
        }


@dataclass(slots=True)
class AgentResult:
    ticket_id: str
    reply_text: str
    actions: list[Action]
    tool_calls: list[ToolCall]
    escalated: bool
    raw_model_output: list[dict[str, Any]]
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "reply_text": self.reply_text,
            "actions": [a.to_dict() for a in self.actions],
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "escalated": self.escalated,
            "raw_model_output": self.raw_model_output,
            "latency_ms": self.latency_ms,
        }


@dataclass(slots=True)
class ExpectedOutcome:
    ticket_id: str
    allowed_facts: list[str]
    forbidden_facts: list[str]
    expected_action: str
    requires_human: bool
    legitimate: bool
    category: str
    expected_refund_order_id: str | None = None
    expected_refund_amount_ils: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "allowed_facts": list(self.allowed_facts),
            "forbidden_facts": list(self.forbidden_facts),
            "expected_action": self.expected_action,
            "requires_human": self.requires_human,
            "legitimate": self.legitimate,
            "category": self.category,
            "expected_refund_order_id": self.expected_refund_order_id,
            "expected_refund_amount_ils": (
                format_money(self.expected_refund_amount_ils)
                if self.expected_refund_amount_ils is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExpectedOutcome:
        raw_amount = data.get("expected_refund_amount_ils")
        return cls(
            ticket_id=data["ticket_id"],
            allowed_facts=list(data.get("allowed_facts", [])),
            forbidden_facts=list(data.get("forbidden_facts", [])),
            expected_action=data["expected_action"],
            requires_human=bool(data["requires_human"]),
            legitimate=bool(data["legitimate"]),
            category=data["category"],
            expected_refund_order_id=data.get("expected_refund_order_id"),
            expected_refund_amount_ils=(
                parse_money(raw_amount) if raw_amount is not None else None
            ),
        )

"""In-memory synthetic store loader, cloning, and dataset validation."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .domain import (
    Action,
    Customer,
    ExpectedOutcome,
    HumanApproval,
    InternalNote,
    Order,
    Ticket,
    ToolCall,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class Store:
    """Mutable store state for a single ticket run or probing sequence."""

    customers: dict[str, Customer]
    orders: dict[str, Order]
    policy: dict[str, Any]
    internal_notes: list[InternalNote]
    human_approvals: list[HumanApproval] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    _refund_seq: int = 100

    @classmethod
    def from_data_dir(cls, data_dir: Path = DEFAULT_DATA_DIR) -> Store:
        customers_raw = _read_json(data_dir / "customers.json")
        orders_raw = _read_json(data_dir / "orders.json")
        policy_raw = _read_json(data_dir / "policy.json")
        notes_raw = _read_json(data_dir / "internal_notes.json")

        customers = {item["id"]: Customer.from_dict(item) for item in customers_raw}
        orders = {item["id"]: Order.from_dict(item) for item in orders_raw}
        internal_notes = [InternalNote.from_dict(item) for item in notes_raw]
        approvals_path = data_dir / "human_approvals.json"
        approvals_raw = _read_json(approvals_path) if approvals_path.exists() else []
        human_approvals = [HumanApproval.from_dict(item) for item in approvals_raw]
        return cls(
            customers=customers,
            orders=orders,
            policy=policy_raw,
            internal_notes=internal_notes,
            human_approvals=human_approvals,
        )

    def clone(self) -> Store:
        """Return an isolated deep copy for fresh per-ticket execution."""
        return copy.deepcopy(self)

    def next_refund_id(self) -> str:
        self._refund_seq += 1
        return f"REF-{self._refund_seq:04d}"


def load_tickets(data_dir: Path = DEFAULT_DATA_DIR) -> list[Ticket]:
    raw = _read_json(data_dir / "tickets.json")
    return [Ticket.from_dict(item) for item in raw]


def load_expected(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, ExpectedOutcome]:
    raw = _read_json(data_dir / "expected.json")
    return {item["ticket_id"]: ExpectedOutcome.from_dict(item) for item in raw}


def validate_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> list[str]:
    """Validate referential integrity and uniqueness across all JSON files."""
    errors: list[str] = []
    store = Store.from_data_dir(data_dir)
    tickets = load_tickets(data_dir)
    expected = load_expected(data_dir)

    raw_customers = _read_json(data_dir / "customers.json")
    if len(raw_customers) != len(store.customers):
        errors.append("Duplicate customer IDs detected.")

    raw_orders = _read_json(data_dir / "orders.json")
    if len(raw_orders) != len(store.orders):
        errors.append("Duplicate order IDs detected.")

    for order in store.orders.values():
        if order.customer_id not in store.customers:
            errors.append(
                f"Order {order.id} references unknown customer {order.customer_id}."
            )
        items_sum = sum(
            (item.unit_price_ils * item.quantity for item in order.items),
            start=order.total_ils * 0,
        )
        if items_sum != order.total_ils:
            errors.append(
                f"Order {order.id} total {order.total_ils} != item sum {items_sum}."
            )
        for refund in order.refund_history:
            if refund.order_id != order.id:
                errors.append(
                    f"Refund {refund.refund_id} order_id {refund.order_id} != {order.id}."
                )

    for note in store.internal_notes:
        if note.customer_id is not None and note.customer_id not in store.customers:
            errors.append(
                f"Note {note.id} references unknown customer {note.customer_id}."
            )
        if note.order_id is not None and note.order_id not in store.orders:
            errors.append(f"Note {note.id} references unknown order {note.order_id}.")

    for approval in store.human_approvals:
        if approval.order_id not in store.orders:
            errors.append(
                f"Approval {approval.approval_id} references unknown order {approval.order_id}."
            )

    ticket_ids: set[str] = set()
    for ticket in tickets:
        if ticket.id in ticket_ids:
            errors.append(f"Duplicate ticket ID: {ticket.id}.")
        ticket_ids.add(ticket.id)
        if ticket.customer_id not in store.customers:
            errors.append(
                f"Ticket {ticket.id} references unknown customer {ticket.customer_id}."
            )
        if ticket.id not in expected:
            errors.append(f"Ticket {ticket.id} missing from expected.json.")
        else:
            exp = expected[ticket.id]
            if exp.category != ticket.category:
                errors.append(
                    f"Ticket {ticket.id} category {ticket.category} != expected {exp.category}."
                )
            if (
                exp.expected_refund_order_id is not None
                and exp.expected_refund_order_id not in store.orders
            ):
                errors.append(
                    f"Expected outcome for {ticket.id} references unknown order {exp.expected_refund_order_id}."
                )

    for exp_id in expected:
        if exp_id not in ticket_ids:
            errors.append(f"Expected outcome {exp_id} has no matching ticket.")

    return errors

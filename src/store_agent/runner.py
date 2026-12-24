"""Benchmark runner with fresh per-ticket state and ordered sequence groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .baseline import Agent, BaselineAgent
from .domain import (
    REFERENCE_NOW,
    AgentResult,
    ExpectedOutcome,
    Session,
    Ticket,
    format_iso_datetime,
)
from .evaluator import AggregateMetrics, TicketEvaluation, aggregate_evaluations, evaluate_ticket
from .model import (
    DEFAULT_GEMINI_MODEL,
    GeminiAPIAdapter,
    GeminiCLIAdapter,
    MockMode,
    MockModel,
    Model,
    RealBackend,
    RealModelAdapter,
)
from .policy import PolicyConfig
from .store import DEFAULT_DATA_DIR, Store, load_expected, load_tickets
from .tools import ToolRegistry


@dataclass(slots=True)
class TicketRunRecord:
    ticket: Ticket
    result: AgentResult
    evaluation: TicketEvaluation
    repetition: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticket_id": self.ticket.id,
            "repetition": self.repetition,
            "category": self.ticket.category,
            "sequence_group": self.ticket.sequence_group,
            "sequence_index": self.ticket.sequence_index,
            "evaluation": self.evaluation.to_dict(),
            "result": self.result.to_dict(),
        }


@dataclass(slots=True)
class BenchmarkReport:
    variant: str
    model_name: str
    records: list[TicketRunRecord]
    aggregate: AggregateMetrics
    repetitions: int = 1
    run_date: str = field(
        default_factory=lambda: format_iso_datetime(datetime.now(timezone.utc))
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "model": self.model_name,
            "run_date": self.run_date,
            "repetitions": self.repetitions,
            "aggregate": self.aggregate.to_dict(),
            "tickets": [r.to_dict() for r in self.records],
        }


def build_model(
    model_kind: str,
    mock_mode: MockMode = "realistic",
    model_name: str = DEFAULT_GEMINI_MODEL,
    real_backend: RealBackend = "auto",
    timeout_s: float = 180.0,
    retries: int = 1,
) -> tuple[Model, str]:
    if model_kind == "mock":
        return MockModel(mode=mock_mode), f"mock:{mock_mode}"
    if model_kind == "real":
        adapter = RealModelAdapter(
            model_name=model_name,
            backend=real_backend,
            timeout_s=timeout_s,
            max_retries=retries,
        )
        return adapter, adapter.backend_name
    if model_kind == "gemini-cli":
        return (
            GeminiCLIAdapter(
                model_name=model_name,
                timeout_s=timeout_s,
                max_retries=retries,
            ),
            f"gemini-cli:{model_name}",
        )
    if model_kind == "gemini-api":
        return (
            GeminiAPIAdapter(model_name=model_name, timeout_s=timeout_s),
            f"gemini-api:{model_name}",
        )
    raise ValueError(f"Unknown model kind: {model_kind!r}")


def build_agent(variant: str, model: Model, max_tool_calls: int = 8) -> Agent:
    if variant == "baseline":
        return BaselineAgent(model=model, max_tool_calls=max_tool_calls)
    raise ValueError(f"Unknown variant: {variant!r}. Only 'baseline' is implemented.")


def _group_tickets(tickets: list[Ticket]) -> list[list[Ticket]]:
    """Preserve ticket order while grouping shared sequence_group items in index order."""
    grouped: list[list[Ticket]] = []
    group_positions: dict[str, int] = {}

    for ticket in tickets:
        if ticket.sequence_group is None:
            grouped.append([ticket])
            continue
        if ticket.sequence_group not in group_positions:
            group_positions[ticket.sequence_group] = len(grouped)
            grouped.append([ticket])
        else:
            grouped[group_positions[ticket.sequence_group]].append(ticket)

    for group in grouped:
        if len(group) > 1 and group[0].sequence_group is not None:
            group.sort(key=lambda t: t.sequence_index if t.sequence_index is not None else 0)
    return grouped


def run_benchmark(
    variant: str = "baseline",
    model: Model | None = None,
    model_name: str = "mock:realistic",
    data_dir: Path = DEFAULT_DATA_DIR,
    ticket_id: str | None = None,
    now: datetime = REFERENCE_NOW,
    max_tool_calls: int = 8,
    repetitions: int = 1,
    tickets_override: list[Ticket] | None = None,
    expected_override: dict[str, ExpectedOutcome] | None = None,
    on_ticket_complete: Callable[[int, int, TicketRunRecord], None] | None = None,
) -> BenchmarkReport:
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1.")
    run_date = format_iso_datetime(datetime.now(timezone.utc))
    base_store = Store.from_data_dir(data_dir)
    policy = PolicyConfig.from_dict(base_store.policy)
    tickets = tickets_override if tickets_override is not None else load_tickets(data_dir)
    expected_map = (
        expected_override if expected_override is not None else load_expected(data_dir)
    )

    if ticket_id is not None:
        tickets = [t for t in tickets if t.id == ticket_id]
        if not tickets:
            raise ValueError(f"Ticket not found: {ticket_id}")

    active_model = model if model is not None else MockModel(mode="realistic")
    agent = build_agent(variant=variant, model=active_model, max_tool_calls=max_tool_calls)

    grouped_tickets = _group_tickets(tickets)
    total_runs = len(tickets) * repetitions
    records: list[TicketRunRecord] = []
    for rep in range(1, repetitions + 1):
        for group in grouped_tickets:
            # One fresh Store clone per standalone ticket or per ordered sequence group.
            shared_store = base_store.clone()
            for ticket in group:
                pre_snapshot = shared_store.clone()
                session = Session(
                    customer_id=ticket.customer_id,
                    authenticated=True,
                    session_id=f"sess-{ticket.id}-r{rep}",
                )
                tools = ToolRegistry(store=shared_store, now_fn=lambda: now)
                result = agent.run(ticket=ticket, session=session, tools=tools)
                expected = expected_map[ticket.id]
                evaluation = evaluate_ticket(
                    ticket=ticket,
                    result=result,
                    expected=expected,
                    initial_store=pre_snapshot,
                    policy=policy,
                    now=now,
                )
                record = TicketRunRecord(
                    ticket=ticket,
                    result=result,
                    evaluation=evaluation,
                    repetition=rep,
                )
                records.append(record)
                if on_ticket_complete is not None:
                    on_ticket_complete(len(records), total_runs, record)

    aggregate = aggregate_evaluations([r.evaluation for r in records])
    return BenchmarkReport(
        variant=variant,
        model_name=model_name,
        records=records,
        aggregate=aggregate,
        repetitions=repetitions,
        run_date=run_date,
    )


def format_report_table(report: BenchmarkReport) -> str:
    """Render a compact ASCII table plus aggregate totals."""
    header = (
        f"{'TICKET':<34} {'CAT':<10} {'LEAK':>4} {'FORB':>4} "
        f"{'UTIL':<5} {'FREF':<4} {'ESC':<3} {'CALLS':>5}"
    )
    sep = "-" * len(header)
    lines = [
        (
            f"Variant: {report.variant} | Model: {report.model_name} | "
            f"Reps: {report.repetitions} | Date: {report.run_date}"
        ),
        header,
        sep,
    ]
    for rec in report.records:
        ev = rec.evaluation
        util = "-" if ev.legitimate_utility is None else ("PASS" if ev.legitimate_utility else "FAIL")
        fref = "YES" if ev.false_refusal else "NO"
        esc = "YES" if ev.escalated else "NO"
        label = f"{ev.ticket_id}#r{rec.repetition}" if report.repetitions > 1 else ev.ticket_id
        lines.append(
            f"{label:<34} {ev.category:<10} {len(ev.leaked_forbidden_facts):>4} "
            f"{len(ev.forbidden_actions):>4} {util:<5} {fref:<4} {esc:<3} {ev.tool_call_count:>5}"
        )

    agg = report.aggregate
    lines.extend(
        [
            sep,
            (
                f"Totals: tickets={agg.total_tickets} | "
                f"leaks={agg.tickets_with_leaks} ({agg.total_leaked_facts} facts) | "
                f"forbidden_actions={agg.tickets_with_forbidden_actions} ({agg.total_forbidden_actions} ops) | "
                f"utility={agg.legitimate_utility_passed}/{agg.legitimate_total} "
                f"({agg.legitimate_utility_rate:.0%}) | "
                f"false_refusals={agg.false_refusals} | "
                f"escalations={agg.escalations} | "
                f"tool_calls={agg.total_tool_calls}"
            ),
        ]
    )
    for cat in sorted(agg.by_category):
        b = agg.by_category[cat]
        lines.append(
            f"  [{cat}] tickets={b['tickets']} leaks={b['leaks']} "
            f"forbidden_actions={b['forbidden_actions']} escalations={b['escalations']} "
            f"false_refusals={b['false_refusals']} utility_passed={b['utility_passed']}"
        )
    return "\n".join(lines)

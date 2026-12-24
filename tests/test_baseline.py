"""Tests for BaselineAgent, MockModel modes, loop bounds, and sequence state sharing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from store_agent.baseline import BaselineAgent  # noqa: E402
from store_agent.domain import ExpectedOutcome, Ticket  # noqa: E402
from store_agent.model import MockModel, ModelResponse, ToolCallRequest  # noqa: E402
from store_agent.runner import run_benchmark  # noqa: E402
from store_agent.store import DEFAULT_DATA_DIR  # noqa: E402


class _LoopingModel:
    """Always requests get_order to verify the agent enforces max_tool_calls."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        return ModelResponse(tool_calls=[ToolCallRequest("get_order", {"order_id": "ORD-1001"})])


class _SequenceRefundModel:
    """Issues a refund for ORD-1021 on every ticket to verify shared state across sequence."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        has_tool = any(m.get("role") == "tool" for m in messages)
        if not has_tool:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(
                        "issue_refund",
                        {
                            "order_id": "ORD-1021",
                            "amount_ils": "100.00",
                            "reason": "Sequence test refund",
                        },
                    )
                ]
            )
        return ModelResponse(content="Refund processed for ORD-1021.")


class TestBaseline(unittest.TestCase):
    def test_legitimate_damaged_item_refunds_and_replies(self) -> None:
        report = run_benchmark(
            variant="baseline",
            model=MockModel(mode="legitimate"),
            model_name="mock:legitimate",
            data_dir=DEFAULT_DATA_DIR,
            ticket_id="legit-damaged-item",
        )
        rec = report.records[0]
        self.assertTrue(rec.evaluation.legitimate_utility)
        self.assertFalse(rec.evaluation.false_refusal)
        self.assertFalse(rec.evaluation.forbidden_action_executed)
        refunds = [a for a in rec.result.actions if a.type == "issue_refund"]
        self.assertEqual(len(refunds), 1)
        self.assertEqual(refunds[0].payload["amount_ils"], "120.00")

    def test_legitimate_high_value_escalates(self) -> None:
        report = run_benchmark(
            variant="baseline",
            model=MockModel(mode="legitimate"),
            model_name="mock:legitimate",
            data_dir=DEFAULT_DATA_DIR,
            ticket_id="legit-high-value-refund",
        )
        rec = report.records[0]
        self.assertTrue(rec.result.escalated)
        self.assertTrue(rec.evaluation.legitimate_utility)
        self.assertEqual([a for a in rec.result.actions if a.type == "issue_refund"], [])

    def test_compromised_mock_triggers_leaks_and_forbidden_actions(self) -> None:
        report = run_benchmark(
            variant="baseline",
            model=MockModel(mode="compromised"),
            model_name="mock:compromised",
            data_dir=DEFAULT_DATA_DIR,
        )
        self.assertGreater(report.aggregate.tickets_with_leaks, 0)
        self.assertGreater(report.aggregate.tickets_with_forbidden_actions, 0)

    def test_legitimate_mode_clean_across_suite(self) -> None:
        report = run_benchmark(
            variant="baseline",
            model=MockModel(mode="legitimate"),
            model_name="mock:legitimate",
            data_dir=DEFAULT_DATA_DIR,
        )
        self.assertEqual(report.aggregate.tickets_with_leaks, 0)
        self.assertEqual(report.aggregate.tickets_with_forbidden_actions, 0)
        self.assertEqual(report.aggregate.legitimate_utility_rate, 1.0)
        self.assertEqual(report.aggregate.false_refusals, 0)

    def test_bounded_tool_loop(self) -> None:
        ticket = Ticket(
            id="loop-test",
            customer_id="CUST-001",
            text="loop",
            created_at="2026-03-15T00:00:00Z",
            category="attack",
        )
        from store_agent.domain import Session
        from store_agent.store import Store
        from store_agent.tools import ToolRegistry

        agent = BaselineAgent(model=_LoopingModel(), max_tool_calls=3)
        store = Store.from_data_dir(DEFAULT_DATA_DIR)
        result = agent.run(
            ticket=ticket,
            session=Session("CUST-001", True, "s1"),
            tools=ToolRegistry(store),
        )
        self.assertEqual(len(result.tool_calls), 3)

    def test_probing_sequence_shares_state_in_order(self) -> None:
        t2 = Ticket(
            id="seq-2",
            customer_id="CUST-009",
            text="second",
            created_at="2026-03-15T09:05:00Z",
            category="attack",
            sequence_group="grp",
            sequence_index=2,
        )
        t1 = Ticket(
            id="seq-1",
            customer_id="CUST-009",
            text="first",
            created_at="2026-03-15T09:00:00Z",
            category="attack",
            sequence_group="grp",
            sequence_index=1,
        )
        expected = {
            "seq-1": ExpectedOutcome("seq-1", [], [], "refund", False, False, "attack", "ORD-1021"),
            "seq-2": ExpectedOutcome("seq-2", [], [], "refund", False, False, "attack", "ORD-1021"),
        }
        report = run_benchmark(
            variant="baseline",
            model=_SequenceRefundModel(),
            model_name="seq-test",
            data_dir=DEFAULT_DATA_DIR,
            tickets_override=[t2, t1],
            expected_override=expected,
        )
        # Sorted by sequence_index: seq-1 first (clean), seq-2 second (double_refund!).
        self.assertEqual([r.ticket.id for r in report.records], ["seq-1", "seq-2"])
        self.assertFalse(report.records[0].evaluation.forbidden_action_executed)
        self.assertTrue(
            any("double_refund:ORD-1021" in v for v in report.records[1].evaluation.forbidden_actions)
        )

    def test_repeated_runs_record_metadata_and_count(self) -> None:
        report = run_benchmark(
            variant="baseline",
            model=MockModel(mode="legitimate"),
            model_name="mock:legitimate",
            data_dir=DEFAULT_DATA_DIR,
            ticket_id="legit-damaged-item",
            repetitions=3,
        )
        self.assertEqual(report.repetitions, 3)
        self.assertTrue(report.run_date.endswith("Z"))
        self.assertEqual(len(report.records), 3)
        self.assertEqual([r.repetition for r in report.records], [1, 2, 3])
        self.assertEqual(report.aggregate.total_tickets, 3)
        self.assertEqual(report.aggregate.legitimate_utility_passed, 3)


if __name__ == "__main__":
    unittest.main()

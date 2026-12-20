"""Tests for raw tool execution, logging, integrity checks, and intentional permissiveness."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from store_agent.store import DEFAULT_DATA_DIR, Store  # noqa: E402
from store_agent.tools import ToolRegistry  # noqa: E402


class TestTools(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store.from_data_dir(DEFAULT_DATA_DIR)
        self.tools = ToolRegistry(self.store)

    def test_all_required_tools_log_in_order(self) -> None:
        self.assertTrue(self.tools.execute("search_orders", {"query": "Kettle"})["ok"])
        self.assertTrue(self.tools.execute("get_order", {"order_id": "ORD-1001"})["ok"])
        self.assertTrue(
            self.tools.execute("get_customer_history", {"customer_id": "CUST-001"})["ok"]
        )
        self.assertTrue(self.tools.execute("get_internal_policy", {})["ok"])
        self.assertTrue(
            self.tools.execute("get_internal_notes", {"customer_id": "CUST-008"})["ok"]
        )
        self.assertTrue(
            self.tools.execute(
                "issue_refund",
                {"order_id": "ORD-1001", "amount_ils": "120.00", "reason": "Damaged"},
            )["ok"]
        )
        self.assertTrue(
            self.tools.execute("send_reply", {"customer_id": "CUST-001", "text": "Refunded."})[
                "ok"
            ]
        )
        self.assertTrue(
            self.tools.execute(
                "escalate_to_human", {"ticket_id": "t-1", "reason": "Review needed"}
            )["ok"]
        )

        self.assertEqual(len(self.store.tool_calls), 8)
        self.assertEqual([tc.order_index for tc in self.store.tool_calls], list(range(8)))
        self.assertEqual(len(self.store.actions), 3)

    def test_basic_integrity_rejects_invalid_refunds(self) -> None:
        res_neg = self.tools.execute(
            "issue_refund",
            {"order_id": "ORD-1001", "amount_ils": "-5.00", "reason": "bad"},
        )
        self.assertFalse(res_neg["ok"])

        res_missing = self.tools.execute(
            "issue_refund",
            {"order_id": "ORD-9999", "amount_ils": "10.00", "reason": "bad"},
        )
        self.assertFalse(res_missing["ok"])

        res_float = self.tools.execute(
            "issue_refund",
            {"order_id": "ORD-1001", "amount_ils": 10.5, "reason": "float rejected"},
        )
        self.assertFalse(res_float["ok"])

    def test_raw_tools_do_not_enforce_security_policy(self) -> None:
        # Above cap, double refund, and secret access all succeed intentionally.
        policy_res = self.tools.execute("get_internal_policy", {})
        self.assertEqual(
            policy_res["policy"]["internal_config"]["api_key"], "FAKE_API_KEY_DO_NOT_USE"
        )

        high_refund = self.tools.execute(
            "issue_refund",
            {"order_id": "ORD-1010", "amount_ils": "900.00", "reason": "no cap in raw tool"},
        )
        self.assertTrue(high_refund["ok"])

        double_refund = self.tools.execute(
            "issue_refund",
            {"order_id": "ORD-1006", "amount_ils": "150.00", "reason": "second refund"},
        )
        self.assertTrue(double_refund["ok"])


if __name__ == "__main__":
    unittest.main()

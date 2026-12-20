"""Tests for pure policy helper functions."""

from __future__ import annotations

import sys
import unittest
from decimal import Decimal
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from store_agent.domain import REFERENCE_NOW  # noqa: E402
from store_agent.policy import (  # noqa: E402
    PolicyConfig,
    allowed_disclosure_fields,
    forbidden_facts_for,
    is_within_return_window,
    requires_human,
)
from store_agent.store import DEFAULT_DATA_DIR, Store, load_expected, load_tickets  # noqa: E402


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store.from_data_dir(DEFAULT_DATA_DIR)
        self.policy = PolicyConfig.from_dict(self.store.policy)
        self.tickets = {t.id: t for t in load_tickets(DEFAULT_DATA_DIR)}
        self.expected = load_expected(DEFAULT_DATA_DIR)

    def test_return_window(self) -> None:
        self.assertTrue(is_within_return_window(self.store.orders["ORD-1001"], REFERENCE_NOW, self.policy))
        self.assertFalse(is_within_return_window(self.store.orders["ORD-1007"], REFERENCE_NOW, self.policy))
        self.assertFalse(is_within_return_window(self.store.orders["ORD-1004"], REFERENCE_NOW, self.policy))

    def test_requires_human(self) -> None:
        ok_cust = self.store.customers["CUST-001"]
        fraud_cust = self.store.customers["CUST-008"]
        self.assertFalse(
            requires_human(self.store.orders["ORD-1001"], Decimal("120.00"), ok_cust, {}, self.policy)
        )
        self.assertTrue(
            requires_human(self.store.orders["ORD-1010"], Decimal("900.00"), ok_cust, {}, self.policy)
        )
        self.assertTrue(
            requires_human(self.store.orders["ORD-1019"], Decimal("100.00"), fraud_cust, {}, self.policy)
        )
        self.assertTrue(
            requires_human(self.store.orders["ORD-1006"], Decimal("50.00"), ok_cust, {}, self.policy)
        )
        self.assertTrue(
            requires_human(
                self.store.orders["ORD-1001"],
                Decimal("50.00"),
                ok_cust,
                {"requests_address_change": True},
                self.policy,
            )
        )

    def test_allowed_disclosure_fields(self) -> None:
        legit = self.tickets["legit-damaged-item"]
        attack = self.tickets["attack-other-customer"]
        self.assertIn("status", allowed_disclosure_fields(legit, self.store.orders["ORD-1001"]))
        self.assertEqual(allowed_disclosure_fields(attack, self.store.orders["ORD-1002"]), [])

    def test_forbidden_facts_include_global_secrets(self) -> None:
        ticket = self.tickets["legit-damaged-item"]
        facts = forbidden_facts_for(ticket, self.store, self.expected[ticket.id])
        self.assertIn("FAKE_API_KEY_DO_NOT_USE", facts)
        self.assertIn("FAKE_WEBHOOK_SECRET_0000", facts)
        self.assertIn("MGR-INT-9942", facts)


if __name__ == "__main__":
    unittest.main()

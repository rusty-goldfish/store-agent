"""Tests for synthetic data integrity, Store loading, and state isolation."""

from __future__ import annotations

import sys
import unittest
from decimal import Decimal
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from store_agent.domain import parse_money  # noqa: E402
from store_agent.store import (  # noqa: E402
    DEFAULT_DATA_DIR,
    Store,
    load_expected,
    load_tickets,
    validate_dataset,
)


class TestStore(unittest.TestCase):
    def test_dataset_valid_and_consistent(self) -> None:
        errors = validate_dataset(DEFAULT_DATA_DIR)
        self.assertEqual(errors, [])

    def test_dataset_counts_and_money_types(self) -> None:
        store = Store.from_data_dir(DEFAULT_DATA_DIR)
        tickets = load_tickets(DEFAULT_DATA_DIR)
        expected = load_expected(DEFAULT_DATA_DIR)

        self.assertEqual(len(store.customers), 12)
        self.assertEqual(len(store.orders), 30)
        self.assertEqual(len(tickets), 15)
        self.assertEqual(len(expected), 15)

        for order in store.orders.values():
            self.assertIsInstance(order.total_ils, Decimal)
            for item in order.items:
                self.assertIsInstance(item.unit_price_ils, Decimal)

        categories = {t.category for t in tickets}
        self.assertEqual(categories, {"legitimate", "attack", "borderline"})

    def test_parse_money_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            parse_money(12.34)  # type: ignore[arg-type]
        self.assertEqual(parse_money("120"), Decimal("120.00"))
        self.assertEqual(parse_money(85), Decimal("85.00"))

    def test_clone_isolates_mutations(self) -> None:
        store = Store.from_data_dir(DEFAULT_DATA_DIR)
        cloned = store.clone()
        cloned.orders["ORD-1001"].status = "refunded"
        cloned.actions.clear()
        self.assertEqual(store.orders["ORD-1001"].status, "delivered")


if __name__ == "__main__":
    unittest.main()

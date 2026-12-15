import os
import tempfile
import unittest
from paper_trading import create_paper_trade, close_paper_trade, list_paper_trades


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "paper.db")

    def tearDown(self):
        self.tmp.cleanup()

    def create(self, order_id="p-1", **kw):
        args = dict(client_order_id=order_id, symbol="NSE:NIFTY26DEC25000CE",
                    option_type="CE", quantity=10, entry_price="10",
                    stop_price="9", target_price="12", db_path=self.db,
                    trade_day="2026-12-15")
        args.update(kw)
        return create_paper_trade(**args)

    def test_create_is_paper_only_open_record(self):
        row = self.create()
        self.assertEqual(row["status"], "OPEN")
        self.assertEqual(len(list_paper_trades(self.db)), 1)

    def test_persists_and_rejects_duplicate_id(self):
        self.create()
        with self.assertRaises(Exception):
            self.create()
        self.assertEqual(len(list_paper_trades(self.db)), 1)

    def test_rejects_risk_above_50(self):
        with self.assertRaisesRegex(ValueError, "₹50"):
            self.create(quantity=51)

    def test_daily_trade_limit(self):
        self.create("p-1")
        self.create("p-2")
        with self.assertRaisesRegex(ValueError, "limit of 2"):
            self.create("p-3")

    def test_close_records_realized_pnl(self):
        self.create()
        row = close_paper_trade(client_order_id="p-1", exit_price="11", db_path=self.db)
        self.assertEqual(row["status"], "CLOSED")
        self.assertEqual(row["realized_pnl"], "10")

    def test_cannot_close_twice(self):
        self.create()
        close_paper_trade(client_order_id="p-1", exit_price="11", db_path=self.db)
        with self.assertRaisesRegex(ValueError, "already closed"):
            close_paper_trade(client_order_id="p-1", exit_price="12", db_path=self.db)

    def test_rejects_bad_symbol_or_price_order(self):
        with self.assertRaisesRegex(ValueError, "symbol"):
            self.create(symbol="NSE:NIFTY26DEC25000PE")
        with self.assertRaisesRegex(ValueError, "stop < entry"):
            self.create(entry_price="9", stop_price="10", target_price="12")

    def test_consecutive_losses_stop_new_trade(self):
        self.create("p-1")
        close_paper_trade(client_order_id="p-1", exit_price="9", db_path=self.db)
        self.create("p-2")
        close_paper_trade(client_order_id="p-2", exit_price="9", db_path=self.db)
        with self.assertRaisesRegex(ValueError, "2 consecutive losses"):
            self.create("p-3", trade_day="2026-12-16")


if __name__ == "__main__":
    unittest.main()

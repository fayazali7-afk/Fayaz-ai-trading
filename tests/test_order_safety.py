import unittest
from order_safety import validate_option_buy


class OrderSafetyTests(unittest.TestCase):
    def base(self, **overrides):
        args = dict(
            symbol="NSE:NIFTY26DEC25000CE", option_type="CE",
            quantity=65, lot_size=65, limit_price="10.00", stop_price="9.25",
            estimated_max_loss="49", daily_realized_pnl="0",
            trades_today=0, consecutive_losses=0, market_open=True,
            fyers_authenticated=True, live_feed_fresh=True,
            user_confirmed=True, client_order_id="fayaz-unique-001",
            recent_client_order_ids=(),
        )
        args.update(overrides)
        return validate_option_buy(**args)

    def test_valid_order_passes_gate_only(self):
        result = self.base()
        self.assertTrue(result.allowed)
        self.assertIn("separate execution layer", result.reason)

    def test_requires_confirmation(self):
        self.assertFalse(self.base(user_confirmed=False).allowed)

    def test_rejects_risk_over_50(self):
        self.assertFalse(self.base(estimated_max_loss="50.01").allowed)

    def test_rejects_daily_loss_limit(self):
        self.assertFalse(self.base(daily_realized_pnl="-150").allowed)

    def test_rejects_daily_risk_breach(self):
        self.assertFalse(self.base(daily_realized_pnl="-110", estimated_max_loss="49").allowed)

    def test_rejects_non_lot_quantity(self):
        self.assertFalse(self.base(quantity=66).allowed)

    def test_rejects_duplicate_order_id(self):
        self.assertFalse(self.base(recent_client_order_ids=("fayaz-unique-001",)).allowed)

    def test_rejects_stale_feed(self):
        self.assertFalse(self.base(live_feed_fresh=False).allowed)

    def test_rejects_two_trades(self):
        self.assertFalse(self.base(trades_today=2).allowed)

    def test_rejects_two_consecutive_losses(self):
        self.assertFalse(self.base(consecutive_losses=2).allowed)

    def test_rejects_mismatched_option_symbol(self):
        self.assertFalse(self.base(symbol="NSE:NIFTY26DEC25000PE").allowed)

    def test_rejects_stop_at_or_above_limit(self):
        self.assertFalse(self.base(stop_price="10").allowed)

    def test_rejects_understated_risk(self):
        self.assertFalse(self.base(estimated_max_loss="48").allowed)


if __name__ == "__main__":
    unittest.main()

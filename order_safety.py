"""Fail-closed pre-trade gate. This module never submits broker orders."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Iterable

MAX_RISK_PER_TRADE = Decimal("50")
MAX_DAILY_LOSS = Decimal("150")
MAX_TRADES_PER_DAY = 2
MAX_CONSECUTIVE_LOSSES = 2


@dataclass(frozen=True)
class OrderDecision:
    allowed: bool
    reason: str


def _money(value, field, allow_negative=False):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"{field} must be a valid number")
    if not result.is_finite() or (result < 0 and not allow_negative):
        raise ValueError(f"{field} must be finite and non-negative")
    return result


def validate_option_buy(*, symbol: str, option_type: str, quantity: int,
                         lot_size: int, limit_price, stop_price,
                         estimated_max_loss, daily_realized_pnl,
                         trades_today: int, consecutive_losses: int,
                         market_open: bool, fyers_authenticated: bool,
                         live_feed_fresh: bool, user_confirmed: bool,
                         client_order_id: str,
                         recent_client_order_ids: Iterable[str] = ()) -> OrderDecision:
    """Validate a proposed NSE option BUY; never calls a broker."""
    if not fyers_authenticated:
        return OrderDecision(False, "FYERS authentication is required")
    if not live_feed_fresh:
        return OrderDecision(False, "Fresh live market data is required")
    if not market_open:
        return OrderDecision(False, "NSE market is not open")
    if not user_confirmed:
        return OrderDecision(False, "Explicit user confirmation is required")
    if option_type not in {"CE", "PE"}:
        return OrderDecision(False, "Only CE or PE option contracts are supported")
    if not isinstance(symbol, str) or not symbol.startswith("NSE:") or not symbol.endswith(option_type):
        return OrderDecision(False, "NSE symbol must match the selected CE/PE contract type")
    if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
        return OrderDecision(False, "Quantity must be a positive integer")
    if not isinstance(lot_size, int) or isinstance(lot_size, bool) or lot_size <= 0:
        return OrderDecision(False, "Valid exchange lot size is required")
    if quantity % lot_size:
        return OrderDecision(False, "Quantity must be an exact multiple of the current lot size")
    if not isinstance(trades_today, int) or isinstance(trades_today, bool) or not 0 <= trades_today < MAX_TRADES_PER_DAY:
        return OrderDecision(False, "Daily trade limit reached or invalid trade count")
    if not isinstance(consecutive_losses, int) or isinstance(consecutive_losses, bool) or not 0 <= consecutive_losses < MAX_CONSECUTIVE_LOSSES:
        return OrderDecision(False, "Trading stopped after two consecutive losses or invalid loss count")
    if not isinstance(client_order_id, str) or not client_order_id.strip() or client_order_id in set(recent_client_order_ids):
        return OrderDecision(False, "Missing or duplicate client order ID")
    try:
        limit = _money(limit_price, "limit_price")
        stop = _money(stop_price, "stop_price")
        risk = _money(estimated_max_loss, "estimated_max_loss")
        pnl = _money(daily_realized_pnl, "daily_realized_pnl", allow_negative=True)
    except (ValueError, InvalidOperation):
        return OrderDecision(False, "Invalid price or risk input")
    if limit <= 0 or stop <= 0:
        return OrderDecision(False, "Limit price and stop price must be positive")
    if stop >= limit:
        return OrderDecision(False, "For an option BUY, stop price must be below limit price")
    # Require the caller's risk estimate to cover at least the premium-to-stop exposure.
    minimum_exposure = (limit - stop) * quantity
    if risk < minimum_exposure:
        return OrderDecision(False, "Estimated maximum loss understates quantity × (limit − stop)")
    daily_loss = max(Decimal("0"), -pnl)
    if risk <= 0 or risk > MAX_RISK_PER_TRADE:
        return OrderDecision(False, "Estimated maximum loss exceeds ₹50 per trade")
    if daily_loss >= MAX_DAILY_LOSS:
        return OrderDecision(False, "Daily loss limit of ₹150 reached")
    if daily_loss + risk > MAX_DAILY_LOSS:
        return OrderDecision(False, "This order could breach the ₹150 daily loss limit")
    return OrderDecision(True, "Pre-trade checks passed; broker submission still requires a separate execution layer")

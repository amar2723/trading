from __future__ import annotations

"""
Alerts-Only Stub for MetaTrader 5 Execution Bridge.

Per the XAUUSD Live Signal Engine Blueprint (§14):
Live order transmission (`mt5.order_send`) is permanently disabled in this
alerts-only build. Signals are delivered via Telegram and logged to the
shadow ledger only.
"""

import logging
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

ALERTS_ONLY_ERROR = (
    "ALERTS_ONLY_MODE: mt5.order_send is permanently disabled in this build. "
    "Signals are alerts-only (Telegram + shadow ledger)."
)


@dataclass
class OrderResult:
    success: bool
    ticket: int | None
    symbol: str
    action: str
    volume: float
    price: float
    sl: float | None
    tp: float | None
    comment: str
    retcode: int | None


class MT5Executor:
    """Read-only / disabled execution bridge for alerts-only builds."""

    def __init__(self, magic_number: int = 202611, max_slippage_points: int = 30):
        self.magic_number = magic_number
        self.max_slippage = max_slippage_points
        self.alerts_only = True

    def execute_market_order(
        self,
        symbol: str,
        action: Literal["BUY", "SELL"],
        lot_size: float,
        sl: float | None = None,
        tp: float | None = None,
        comment: str = "TradingAI_ALERTS_ONLY",
    ) -> OrderResult:
        raise RuntimeError(ALERTS_ONLY_ERROR)

    def modify_sl_to_breakeven(self, ticket: int, symbol: str, entry_price: float) -> bool:
        raise RuntimeError(ALERTS_ONLY_ERROR)

    def close_partial_position(self, ticket: int, symbol: str, close_fraction: float = 0.5) -> bool:
        raise RuntimeError(ALERTS_ONLY_ERROR)

    def emergency_close_all(self, symbol: str = "XAUUSD") -> int:
        raise RuntimeError(ALERTS_ONLY_ERROR)

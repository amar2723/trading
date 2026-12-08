from __future__ import annotations

"""
Octa MetaTrader 5 Read-Only Broker Gateway.

Provides symbol auto-discovery (`symbols_get`), symbol specification
inspection (`symbol_info`), account currency/equity verification
(`account_info`), server UTC offset calculation (`symbol_info_tick`), and
broker-exact profit/loss sizing (`order_calc_profit`).

Strictly read-only: never imports or invokes `order_send`.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MT5SymbolSpec:
    symbol: str
    digits: int
    point: float
    trade_tick_size: float
    trade_tick_value: float
    trade_contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    spread_points: int
    account_currency: str
    account_equity: float
    account_balance: float
    leverage: int


def discover_xauusd_symbol(mt5_mod: Any, preferred_symbol: str = "XAUUSD") -> str:
    """
    Auto-discover the active XAUUSD symbol on Octa MT5 Market Watch.

    Checks `OCTA_SYMBOL` env var and `preferred_symbol` first, then scans
    `mt5.symbols_get()` for XAUUSD / GOLD variants and selects the match.
    """
    if mt5_mod is None:
        return preferred_symbol

    env_sym = os.environ.get("OCTA_SYMBOL", "").strip()
    candidates = [s for s in (env_sym, preferred_symbol) if s]
    for cand in candidates:
        try:
            info = mt5_mod.symbol_info(cand)
            if info is not None:
                mt5_mod.symbol_select(cand, True)
                return cand
        except Exception:
            continue

    try:
        all_syms = mt5_mod.symbols_get() or []
    except Exception as exc:
        logger.debug("mt5.symbols_get() failed: %s", exc)
        return preferred_symbol

    names = [str(getattr(s, "name", "") or "") for s in all_syms if getattr(s, "name", None)]
    exact = [n for n in names if n.upper() == "XAUUSD"]
    prefix = [n for n in names if n.upper().startswith("XAUUSD")]
    contains = [n for n in names if "XAUUSD" in n.upper() or n.upper().startswith("XAU/USD")]
    gold = [n for n in names if n.upper().startswith("GOLD")]

    for bucket in (exact, prefix, contains, gold):
        if bucket:
            chosen = sorted(bucket, key=len)[0]
            try:
                mt5_mod.symbol_select(chosen, True)
            except Exception:
                pass
            logger.info("Auto-discovered Octa MT5 Gold symbol: %s", chosen)
            return chosen

    return preferred_symbol


def get_mt5_account_and_symbol_spec(
    mt5_mod: Any,
    symbol: str = "XAUUSD",
    expected_currency: str | None = None,
) -> MT5SymbolSpec | None:
    """Fetch verified Octa MT5 symbol specifications and account metadata."""
    if mt5_mod is None:
        return None

    resolved = discover_xauusd_symbol(mt5_mod, symbol)
    try:
        s_info = mt5_mod.symbol_info(resolved)
        a_info = mt5_mod.account_info()
    except Exception as exc:
        logger.warning("MT5 spec lookup error for %s: %s", resolved, exc)
        return None

    if s_info is None:
        return None

    acct_ccy = str(getattr(a_info, "currency", "") or "USD").upper() if a_info is not None else "USD"
    exp_ccy = (expected_currency or os.environ.get("OCTA_ACCOUNT_CURRENCY", "USD")).strip().upper()
    if exp_ccy and acct_ccy != exp_ccy:
        logger.warning(
            "MT5 account currency mismatch: expected %s, got %s", exp_ccy, acct_ccy
        )

    return MT5SymbolSpec(
        symbol=resolved,
        digits=int(getattr(s_info, "digits", 2) or 2),
        point=float(getattr(s_info, "point", 0.01) or 0.01),
        trade_tick_size=float(getattr(s_info, "trade_tick_size", 0.01) or 0.01),
        trade_tick_value=float(getattr(s_info, "trade_tick_value", 1.0) or 1.0),
        trade_contract_size=float(getattr(s_info, "trade_contract_size", 100.0) or 100.0),
        volume_min=float(getattr(s_info, "volume_min", 0.01) or 0.01),
        volume_max=float(getattr(s_info, "volume_max", 100.0) or 100.0),
        volume_step=float(getattr(s_info, "volume_step", 0.01) or 0.01),
        spread_points=int(getattr(s_info, "spread", 0) or 0),
        account_currency=acct_ccy,
        account_equity=float(getattr(a_info, "equity", 0.0) or 0.0) if a_info is not None else 0.0,
        account_balance=float(getattr(a_info, "balance", 0.0) or 0.0) if a_info is not None else 0.0,
        leverage=int(getattr(a_info, "leverage", 500) or 500) if a_info is not None else 500,
    )


def calc_mt5_loss_per_lot_usd(
    mt5_mod: Any,
    symbol: str,
    action: str,
    entry_price: float,
    sl_price: float,
) -> float | None:
    """
    Use `mt5.order_calc_profit` to compute exact 1.0-lot stop-loss risk in account currency.
    Returns positive loss magnitude in account currency, or None if unavailable.
    """
    if mt5_mod is None or entry_price <= 0 or sl_price <= 0 or entry_price == sl_price:
        return None
    order_type = 0 if str(action).upper() == "BUY" else 1
    try:
        pnl = mt5_mod.order_calc_profit(order_type, symbol, 1.0, float(entry_price), float(sl_price))
        if pnl is not None and pnl < 0:
            return abs(float(pnl))
    except Exception as exc:
        logger.debug("mt5.order_calc_profit failed for %s: %s", symbol, exc)
    return None


def compute_server_utc_offset(mt5_mod: Any, symbol: str, now_utc_ts: float) -> int:
    """Estimate MT5 broker server timezone offset in whole seconds relative to UTC."""
    if mt5_mod is None:
        return 0
    try:
        tick = mt5_mod.symbol_info_tick(symbol)
        if tick is not None and getattr(tick, "time", 0) > 0:
            return int(round((float(tick.time) - float(now_utc_ts)) / 3600.0) * 3600)
    except Exception:
        pass
    return 0

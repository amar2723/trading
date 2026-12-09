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
    strict_currency: bool = True,
) -> MT5SymbolSpec | None:
    """Fetch verified Octa MT5 symbol specifications and account metadata. Fails closed on invalid specs."""
    if mt5_mod is None:
        return None

    resolved = discover_xauusd_symbol(mt5_mod, symbol)
    try:
        s_info = mt5_mod.symbol_info(resolved)
        a_info = mt5_mod.account_info()
    except Exception as exc:
        logger.warning("MT5 spec lookup error for %s: %s", resolved, exc)
        return None

    if s_info is None or a_info is None:
        return None

    acct_ccy = str(getattr(a_info, "currency", "") or "").strip().upper()
    exp_ccy = (expected_currency or os.environ.get("OCTA_ACCOUNT_CURRENCY", "USD")).strip().upper()
    if not acct_ccy or (strict_currency and exp_ccy and acct_ccy != exp_ccy):
        logger.warning(
            "MT5 account currency mismatch/invalid: expected %s, got %s", exp_ccy, acct_ccy
        )
        return None

    equity = float(getattr(a_info, "equity", 0.0) or 0.0)
    balance = float(getattr(a_info, "balance", 0.0) or 0.0)
    vol_min = float(getattr(s_info, "volume_min", 0.0) or 0.0)
    vol_max = float(getattr(s_info, "volume_max", 0.0) or 0.0)
    vol_step = float(getattr(s_info, "volume_step", 0.0) or 0.0)
    contract_size = float(getattr(s_info, "trade_contract_size", 0.0) or 0.0)

    if equity <= 0.0 or vol_min <= 0.0 or vol_step <= 0.0 or vol_max < vol_min or contract_size <= 0.0:
        logger.warning(
            "Invalid MT5 account/symbol spec for %s (equity=%.2f, vol_min=%.4f, vol_max=%.4f, vol_step=%.4f, contract=%.2f)",
            resolved, equity, vol_min, vol_max, vol_step, contract_size,
        )
        return None

    return MT5SymbolSpec(
        symbol=resolved,
        digits=int(getattr(s_info, "digits", 2) or 2),
        point=float(getattr(s_info, "point", 0.01) or 0.01),
        trade_tick_size=float(getattr(s_info, "trade_tick_size", 0.01) or 0.01),
        trade_tick_value=float(getattr(s_info, "trade_tick_value", 1.0) or 1.0),
        trade_contract_size=contract_size,
        volume_min=vol_min,
        volume_max=vol_max,
        volume_step=vol_step,
        spread_points=int(getattr(s_info, "spread", 0) or 0),
        account_currency=acct_ccy,
        account_equity=equity,
        account_balance=balance,
        leverage=int(getattr(a_info, "leverage", 500) or 500),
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


def calc_mt5_volume_for_risk(
    mt5_mod: Any,
    symbol: str,
    action: str,
    entry_price: float,
    sl_price: float,
    risk_budget_usd: float,
    *,
    volume_min: float = 0.01,
    volume_max: float = 100.0,
    volume_step: float = 0.01,
    estimated_cost_per_lot_usd: float = 0.0,
    commission_per_lot_usd: float = 0.0,
) -> tuple[float, float | None]:
    """
    Verify and select the largest valid broker volume step whose stop-loss risk
    (via `mt5.order_calc_profit` + estimated spread/slippage/commission) does not
    exceed `risk_budget_usd`.

    Returns `(volume, total_loss_usd)`. Returns `(0.0, None)` if MT5 cannot compute profit.
    """
    loss_1lot = calc_mt5_loss_per_lot_usd(mt5_mod, symbol, action, entry_price, sl_price)
    if loss_1lot is None or risk_budget_usd <= 0 or volume_step <= 0 or volume_min <= 0 or volume_max < volume_min:
        return 0.0, None

    extra_cost_per_lot = max(0.0, float(estimated_cost_per_lot_usd)) + max(0.0, float(commission_per_lot_usd))
    total_per_lot = loss_1lot + extra_cost_per_lot
    if total_per_lot <= 0:
        return 0.0, None

    order_type = 0 if str(action).upper() == "BUY" else 1
    est_steps = max(1, int(risk_budget_usd // (total_per_lot * volume_step)))
    cand_vol = min(volume_max, round(est_steps * volume_step, 4))

    while cand_vol >= volume_min - 1e-9:
        vol_r = round(cand_vol, 2)
        try:
            pnl = mt5_mod.order_calc_profit(order_type, symbol, vol_r, float(entry_price), float(sl_price))
        except Exception:
            return 0.0, None
        if pnl is None:
            return 0.0, None
        total_loss = abs(min(float(pnl), 0.0)) + (vol_r * extra_cost_per_lot)
        if total_loss <= risk_budget_usd + 1e-9:
            return vol_r, round(total_loss, 4)
        cand_vol = round(cand_vol - volume_step, 4)

    return 0.0, round(volume_min * total_per_lot, 4)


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


DEFAULT_OCTA_SERVERS = {
    "OCTAFX-REAL",
    "OCTAFX-REAL2",
    "OCTAFX-REAL3",
    "OCTAFX-DEMO",
    "OCTAFX-DEMO2",
    "OCTAMARKETS-REAL",
    "OCTAMARKETS-DEMO",
    "OCTA-REAL",
    "OCTA-DEMO",
}
DEFAULT_OCTA_COMPANIES = {
    "OCTA MARKETS INCORPORATED",
    "OCTAFX",
    "OCTA MARKETS CYPRUS LTD",
    "OCTA",
}


def is_approved_octa_server(
    server: str,
    company: str,
    *,
    approved_servers: set[str] | None = None,
    approved_companies: set[str] | None = None,
) -> bool:
    """
    Strictly verify broker identity against an explicitly configured Octa server
    and company allowlist. Rejects `MetaQuotes-Demo` and unverified brokers.
    """
    srv = (server or "").strip()
    comp = (company or "").strip()
    if not srv or "metaquotes" in srv.lower() or "metaquotes" in comp.lower():
        return False

    env_srvs = {s.strip().upper() for s in os.environ.get("OCTA_APPROVED_SERVERS", "").split(",") if s.strip()}
    env_comps = {c.strip().upper() for c in os.environ.get("OCTA_APPROVED_COMPANIES", "").split(",") if c.strip()}
    allowed_srvs = approved_servers if approved_servers is not None else (env_srvs or DEFAULT_OCTA_SERVERS)
    allowed_comps = approved_companies if approved_companies is not None else (env_comps or DEFAULT_OCTA_COMPANIES)

    return srv.upper() in {s.upper() for s in allowed_srvs} and comp.upper() in {c.upper() for c in allowed_comps}


def verify_octa_broker_identity(
    mt5_mod: Any,
    *,
    strict: bool = True,
    approved_servers: set[str] | None = None,
    approved_companies: set[str] | None = None,
) -> dict[str, Any]:
    """
    Verify that the connected MT5 terminal is logged into an approved Octa account.
    Raises `RuntimeError` when `strict=True` and broker identity is invalid.
    """
    if mt5_mod is None:
        if strict:
            raise RuntimeError("MT5 package unavailable")
        return {"verified": False, "reason": "MT5 package unavailable"}

    account = mt5_mod.account_info()
    if account is None:
        if strict:
            raise RuntimeError("MT5 account unavailable")
        return {"verified": False, "reason": "MT5 account unavailable"}

    server = str(getattr(account, "server", "") or "")
    company = str(getattr(account, "company", "") or "")
    currency = str(getattr(account, "currency", "") or "").upper()
    equity = float(getattr(account, "equity", 0.0) or 0.0)
    login_masked = f"***{str(getattr(account, 'login', ''))[-4:]}"

    if "MetaQuotes-Demo" in server or "metaquotes" in server.lower():
        msg = f"Wrong broker: MetaQuotes demo detected ({server})"
        if strict:
            raise RuntimeError(msg)
        return {
            "verified": False,
            "reason": msg,
            "server": server,
            "company": company,
            "account_login_masked": login_masked,
            "currency": currency,
            "equity": equity,
        }

    if not is_approved_octa_server(
        server,
        company,
        approved_servers=approved_servers,
        approved_companies=approved_companies,
    ):
        msg = f"Broker identity not verified (server={server!r}, company={company!r})"
        if strict:
            raise RuntimeError(msg)
        return {
            "verified": False,
            "reason": msg,
            "server": server,
            "company": company,
            "account_login_masked": login_masked,
            "currency": currency,
            "equity": equity,
        }

    return {
        "verified": True,
        "reason": "Approved Octa broker identity verified",
        "server": server,
        "company": company,
        "account_login_masked": login_masked,
        "currency": currency,
        "equity": equity,
    }

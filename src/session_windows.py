"""
DST-Aware Unified UTC Session & Window Classifier for XAUUSD.

Uses IANA timezones (America/New_York, Europe/London, Asia/Kolkata) via Python
stdlib ``zoneinfo`` to resolve all 4 annual DST regimes without hardcoded GMT offsets.
"""

from __future__ import annotations

import os
from datetime import datetime, time, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

TZ_NY = ZoneInfo("America/New_York")
TZ_LON = ZoneInfo("Europe/London")
TZ_IST = ZoneInfo("Asia/Kolkata")

BASE_EMPIRICAL_TRAP_HOURS = frozenset({2, 5, 10, 16, 20, 23})
EXT_TRAP_HOURS = frozenset({3, 4, 8})
RAW_BREAKOUT_STRATEGIES = frozenset({
    "DONCHIAN_BREAKOUT",
    "VOLATILITY_SQUEEZE",
    "SESSION_BREAKOUT_CONTINUATION",
})
RESTRICTED_PERMITTED_STRATEGIES = frozenset({
    "BOS_RETEST_CONFIRMATION",
    "LIQUIDITY_SWEEP_REVERSAL",
    "TREND_FOLLOWING_CTA",
    "H1_TREND_M5_PULLBACK",
    "VWAP_EMA_PULLBACK",
})


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def nymo_utc_for_date(utc_dt: datetime) -> datetime:
    """Return the UTC timestamp for 00:00:00 America/New_York on the NY date of utc_dt."""
    ny_dt = _ensure_utc(utc_dt).astimezone(TZ_NY)
    ny_midnight = datetime(ny_dt.year, ny_dt.month, ny_dt.day, 0, 0, 0, tzinfo=TZ_NY)
    return ny_midnight.astimezone(timezone.utc)


def resolve_session_windows(
    utc_dt: datetime,
    *,
    allow_sunday_open: Optional[bool] = None,
) -> dict[str, Any]:
    """
    Evaluate all half-open [start, end) session, maintenance, rollover, fix, and
    trap windows for an aware UTC timestamp.
    """
    u = _ensure_utc(utc_dt)
    lon = u.astimezone(TZ_LON)
    ny = u.astimezone(TZ_NY)
    ist = u.astimezone(TZ_IST)

    if allow_sunday_open is None:
        allow_sunday_open = os.environ.get("ALLOW_SUNDAY_OPEN", "0") == "1"

    u_t = u.time()
    lon_t = lon.time()
    ny_t = ny.time()

    w_wknd = (
        (u.weekday() == 4 and u_t >= time(20, 30))
        or u.weekday() == 5
        or (u.weekday() == 6 and (not allow_sunday_open or u_t < time(23, 0)))
    )
    w_roll_cme = (time(16, 55) <= ny_t < time(18, 0)) or (time(21, 55) <= u_t < time(22, 16))
    w_octa_maint = time(3, 30) <= u_t < time(4, 30)
    w_trap_base = u.hour in BASE_EMPIRICAL_TRAP_HOURS
    w_trap_ext = u.hour in EXT_TRAP_HOURS
    w_asia = time(0, 0) <= u_t < time(6, 0)
    w_judas = time(6, 0) <= lon_t < time(7, 30)
    w_ldn_kz = (time(7, 0) <= lon_t < time(10, 0)) or (time(2, 0) <= ny_t < time(5, 0))
    w_lbma_am = time(10, 25) <= lon_t < time(10, 40)
    w_ny_kz = time(7, 0) <= ny_t < time(10, 0)
    w_ovlp = (time(8, 0) <= lon_t < time(17, 0)) and (time(8, 0) <= ny_t < time(12, 0))
    w_lbma_pm = time(14, 55) <= lon_t < time(15, 10)
    w_ldn_cls = time(15, 0) <= lon_t < time(17, 0)
    w_ny_lull = (lon_t >= time(17, 0)) and (time(12, 0) <= ny_t < time(16, 55))
    w_post_roll = (time(22, 16) <= u_t < time(23, 0)) and not w_roll_cme
    w_comex_stl = time(13, 29) <= ny_t < time(13, 31)

    any_p1_7 = any([
        w_wknd, w_roll_cme, w_octa_maint, w_trap_base, w_asia, w_judas,
        w_ldn_kz, w_lbma_am, w_ny_kz, w_ovlp, w_lbma_pm, w_ldn_cls,
        w_ny_lull, w_post_roll, w_comex_stl,
    ])
    w_inter_session = not any_p1_7

    return {
        "utc_iso": u.isoformat(),
        "ist_iso": ist.isoformat(),
        "W_WKND": w_wknd,
        "W_ROLL_CME": w_roll_cme,
        "W_OCTA_MAINT": w_octa_maint,
        "W_TRAP_BASE": w_trap_base,
        "W_TRAP_EXT": w_trap_ext,
        "W_ASIA": w_asia,
        "W_JUDAS": w_judas,
        "W_LDN_KZ": w_ldn_kz,
        "W_LBMA_AM": w_lbma_am,
        "W_NY_KZ": w_ny_kz,
        "W_OVLP": w_ovlp,
        "W_LBMA_PM": w_lbma_pm,
        "W_LDN_CLS": w_ldn_cls,
        "W_NY_LULL": w_ny_lull,
        "W_POST_ROLL": w_post_roll,
        "W_COMEX_STL": w_comex_stl,
        "W_INTER_SESSION": w_inter_session,
    }


def classify_session_window(
    utc_dt: datetime,
    *,
    strategy_name: Optional[str] = None,
    is_broker_spot: bool = False,
    news_locked: bool = False,
    news_reason_code: Optional[str] = None,
    strict_trap_hours: Optional[bool] = None,
    block_lbma_fix: Optional[bool] = None,
    caution_hurdle_bump: Optional[float] = None,
    allow_sunday_open: Optional[bool] = None,
) -> dict[str, Any]:
    """
    8-level deterministic precedence classifier.
    Priorities 1-4 hard-block immediately; Priority 5 (RESTRICTED_STRATEGY) and
    Priority 6 (CAUTION_MODIFIER) compose without short-circuiting each other.
    """
    u = _ensure_utc(utc_dt)
    w = resolve_session_windows(u, allow_sunday_open=allow_sunday_open)

    if strict_trap_hours is None:
        strict_trap_hours = os.environ.get("STRICT_EMPIRICAL_TRAP_HOURS", "0") == "1"
    if block_lbma_fix is None:
        block_lbma_fix = os.environ.get("BLOCK_LBMA_FIX_WINDOWS", "0") == "1"
    if caution_hurdle_bump is None:
        try:
            caution_hurdle_bump = float(os.environ.get("CAUTION_WINDOW_HURDLE_BUMP", "0.10"))
        except ValueError:
            caution_hurdle_bump = 0.10

    # Priority 1: Weekend Gap Shield
    if w["W_WKND"]:
        return {
            "session_window": "W_WKND",
            "policy": "HARD_BLOCK",
            "allowed": False,
            "veto_reason_code": "WEEKEND_GAP_SHIELD",
            "spread_mult": 1.0,
            "tau_spike_cap": 2.50,
            "min_caution_floor_R": 0.15,
            "windows": w,
        }

    # Priority 2: CME Maintenance / Bank Rollover / Octa Maintenance (Live)
    if w["W_ROLL_CME"]:
        return {
            "session_window": "W_ROLL_CME",
            "policy": "HARD_BLOCK",
            "allowed": False,
            "veto_reason_code": "ROLLOVER_CME_BLACKOUT",
            "spread_mult": 1.0,
            "tau_spike_cap": 2.50,
            "min_caution_floor_R": 0.15,
            "windows": w,
        }
    if w["W_OCTA_MAINT"] and is_broker_spot:
        return {
            "session_window": "W_OCTA_MAINT",
            "policy": "HARD_BLOCK",
            "allowed": False,
            "veto_reason_code": "BROKER_MAINTENANCE_BREAK",
            "spread_mult": 1.0,
            "tau_spike_cap": 2.50,
            "min_caution_floor_R": 0.15,
            "windows": w,
        }

    # Priority 3: Macro News / Geopolitical Blackout
    if news_locked:
        return {
            "session_window": "W_NEWS_BLACKOUT",
            "policy": "HARD_BLOCK",
            "allowed": False,
            "veto_reason_code": news_reason_code or "NEWS_BLACKOUT_TIER2",
            "spread_mult": 1.0,
            "tau_spike_cap": 2.50,
            "min_caution_floor_R": 0.15,
            "windows": w,
        }

    # Priority 4: Empirical Trap Hours
    if w["W_TRAP_BASE"] or (strict_trap_hours and w["W_TRAP_EXT"]):
        return {
            "session_window": "W_TRAP_BASE" if w["W_TRAP_BASE"] else "W_TRAP_EXT",
            "policy": "HARD_BLOCK",
            "allowed": False,
            "veto_reason_code": "EMPIRICAL_TRAP_HOUR",
            "spread_mult": 1.0,
            "tau_spike_cap": 2.50,
            "min_caution_floor_R": 0.15,
            "windows": w,
        }

    # Priority 5 (Composable): Restricted Strategy Windows
    restricted_win: Optional[str] = None
    restricted_code: Optional[str] = None
    if w["W_JUDAS"]:
        restricted_win, restricted_code = "W_JUDAS", "JUDAS_GUARD_BLOCKED"
    elif w["W_ASIA"]:
        restricted_win, restricted_code = "W_ASIA", "ASIAN_ACCUMULATION_NO_BREAKOUT"
    elif w["W_NY_LULL"]:
        restricted_win, restricted_code = "W_NY_LULL", "NY_LULL_NO_BREAKOUT"
    elif w["W_POST_ROLL"]:
        restricted_win, restricted_code = "W_POST_ROLL", "POST_ROLLOVER_NO_BREAKOUT"

    # Priority 6 (Composable): Fix / Settlement / Caution Hurdle Floor
    spread_mult = 1.0
    tau_spike_cap = 2.50
    min_caution_floor_R = 0.15
    caution_win: Optional[str] = None

    if w["W_LBMA_AM"] or w["W_LBMA_PM"]:
        caution_win = "W_LBMA_AM" if w["W_LBMA_AM"] else "W_LBMA_PM"
        if block_lbma_fix:
            return {
                "session_window": caution_win,
                "policy": "HARD_BLOCK",
                "allowed": False,
                "veto_reason_code": "LBMA_FIX_BLACKOUT",
                "spread_mult": 0.80,
                "tau_spike_cap": 2.00,
                "min_caution_floor_R": min_caution_floor_R,
                "windows": w,
            }
        spread_mult = 0.80
        tau_spike_cap = 2.00

    if w["W_COMEX_STL"]:
        caution_win = caution_win or "W_COMEX_STL"
        spread_mult = min(spread_mult, 0.80)
        tau_spike_cap = min(tau_spike_cap, 2.00)

    if w["W_NY_LULL"] or u.hour == 8:
        min_caution_floor_R = max(min_caution_floor_R, 0.15 + caution_hurdle_bump)

    # Strategy check inside Priority 5 restricted windows
    if restricted_win is not None and strategy_name is not None:
        if strategy_name in RAW_BREAKOUT_STRATEGIES or strategy_name not in RESTRICTED_PERMITTED_STRATEGIES:
            return {
                "session_window": restricted_win,
                "policy": "RESTRICTED_STRATEGY",
                "allowed": False,
                "veto_reason_code": restricted_code,
                "spread_mult": spread_mult,
                "tau_spike_cap": tau_spike_cap,
                "min_caution_floor_R": min_caution_floor_R,
                "windows": w,
            }

    # Priority 7: Prime Active Killzones
    prime_win: Optional[str] = None
    for pid in ("W_OVLP", "W_LDN_KZ", "W_NY_KZ", "W_LDN_CLS"):
        if w[pid]:
            prime_win = pid
            break

    active_win = restricted_win or caution_win or prime_win or "W_INTER_SESSION"
    policy = (
        "RESTRICTED_STRATEGY"
        if restricted_win
        else ("CAUTION_MODIFIER" if caution_win else ("PRIME_ACTIVE" if prime_win else "INTER_SESSION_ACTIVE"))
    )

    return {
        "session_window": active_win,
        "policy": policy,
        "allowed": True,
        "veto_reason_code": None,
        "spread_mult": spread_mult,
        "tau_spike_cap": tau_spike_cap,
        "min_caution_floor_R": min_caution_floor_R,
        "windows": w,
    }

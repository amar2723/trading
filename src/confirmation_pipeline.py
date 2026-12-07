"""
Deterministic 8-Gate Trade Confirmation Pipeline (Gate 0 -> Gate 7).

Evaluates all 8 institutional confirmation gates sequentially and records a
complete non-short-circuiting ``gate_trace`` for auditability while enforcing
fail-closed ``confirmed == True`` gating for Telegram signal alerts and live entries.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.session_windows import classify_session_window


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def resolve_tau_spread(tf: str, spread_mult: float = 1.0) -> float:
    tf_u = (tf or "M5").upper()
    if tf_u == "H1":
        base = _env_float("MAX_SPREAD_TO_ATR5_H1", 0.12)
    elif tf_u == "M15":
        base = _env_float("MAX_SPREAD_TO_ATR5_M15", 0.15)
    else:
        base = _env_float("MAX_SPREAD_TO_ATR5_M5", 0.22)
    return base * max(0.1, float(spread_mult))


def compute_gate5_min_exp_R(
    action: str,
    macro_snap: Any,
    min_caution_floor_R: float = 0.15,
    live_news: Any = None,
) -> float:
    """Compute Gate 5 expected-R hurdle combining MacroCompass, caution floor, and breaking news bias."""
    min_exp_R = 0.15
    macro_score = float(getattr(macro_snap, "concordance_score", 0.0)) if macro_snap is not None else 0.0
    macro_live = bool(getattr(macro_snap, "is_live", False)) if macro_snap is not None else False

    if (action == "BUY" and macro_score <= -0.25) or (action == "SELL" and macro_score >= 0.25):
        min_exp_R = 0.40
    if not macro_live:
        min_exp_R = max(min_exp_R, 0.25)

    if os.environ.get("GATE5_NEWS_BIAS_HURDLE", "1") == "1" and live_news is not None:
        news_bias = str(getattr(live_news, "gold_bias", "NEUTRAL")).upper()
        if (action == "BUY" and news_bias == "BEARISH") or (action == "SELL" and news_bias == "BULLISH"):
            min_exp_R = max(min_exp_R, _env_float("NEWS_COUNTER_BIAS_MIN_EXP_R", 0.30))

    min_exp_R = max(min_exp_R, float(min_caution_floor_R))
    if (action == "BUY" and macro_score <= -0.25) or (action == "SELL" and macro_score >= 0.25):
        min_exp_R = max(min_exp_R, 0.40)
    return min_exp_R


def compute_atr5_and_atr50(df: Optional[pd.DataFrame], fallback_atr: float = 3.50) -> tuple[float, float]:
    """Compute fast ATR(5) and baseline ATR(50) from an OHLC DataFrame."""
    if df is None or df.empty or len(df) < 2 or not all(c in df.columns for c in ("high", "low", "close")):
        fb = max(float(fallback_atr or 3.50), 1e-6)
        return fb, fb
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr5_s = tr.rolling(5, min_periods=2).mean()
    atr50_s = tr.rolling(50, min_periods=14).mean()
    atr5 = float(atr5_s.iloc[-1]) if pd.notna(atr5_s.iloc[-1]) else float(fallback_atr or 3.50)
    atr50 = float(atr50_s.iloc[-1]) if pd.notna(atr50_s.iloc[-1]) else float(fallback_atr or atr5)
    return max(atr5, 1e-6), max(atr50, 1e-6)


def check_h1_cta_momentum(df_h1_proc: Optional[pd.DataFrame], min_mom_atr: Optional[float] = None) -> tuple[bool, str]:
    """Verify H1 structural momentum >= min_mom_atr or fresh EMA 50/200 crossover."""
    if min_mom_atr is None:
        min_mom_atr = _env_float("H1_CTA_MIN_MOM_ATR", 0.75)
    if df_h1_proc is None or df_h1_proc.empty or len(df_h1_proc) < 13:
        return False, "Insufficient H1 bars for CTA momentum check"
    closes = df_h1_proc["close"].astype(float)
    atr_h1 = float(df_h1_proc["atr"].iloc[-1]) if ("atr" in df_h1_proc.columns and pd.notna(df_h1_proc["atr"].iloc[-1])) else 5.0
    mom_12 = float(closes.iloc[-1] - closes.iloc[-13])
    mom_ratio = abs(mom_12) / max(atr_h1, 1e-6)
    cross_up = False
    cross_dn = False
    if "ema_50" in df_h1_proc.columns and "ema_200" in df_h1_proc.columns and len(df_h1_proc) >= 2:
        e50_c, e200_c = float(df_h1_proc["ema_50"].iloc[-1]), float(df_h1_proc["ema_200"].iloc[-1])
        e50_p, e200_p = float(df_h1_proc["ema_50"].iloc[-2]), float(df_h1_proc["ema_200"].iloc[-2])
        cross_up = e50_p <= e200_p and e50_c > e200_c
        cross_dn = e50_p >= e200_p and e50_c < e200_c
    if mom_ratio >= min_mom_atr or cross_up or cross_dn:
        return True, f"mom_ratio={mom_ratio:.2f} (min={min_mom_atr:.2f}), cross={cross_up or cross_dn}"
    return False, f"Weak H1 momentum ({mom_ratio:.2f} < {min_mom_atr:.2f}) and no EMA50/200 cross"


def evaluate_8_gates(
    *,
    is_live_mode: bool,
    feed_valid: bool,
    df_h1_available: bool,
    timeframe_mismatch: bool,
    timeframe_mismatch_reason: str,
    is_broker_spot: bool,
    is_futures_proxy: bool,
    data_source: str,
    spot_price: float,
    bar_close: float,
    atr_m5: float,
    bar_ts: datetime,
    utc_dt: Optional[datetime],
    strategy_name: str,
    action: str,
    sl: float,
    bar_time_str: str,
    last_h1_cta_bar_time: Optional[str],
    h1_trend_bias: int,
    eval_df: Optional[pd.DataFrame],
    eval_tf: str,
    df_m5_proc: Optional[pd.DataFrame],
    current_spread_usd: float,
    news_status: Any,
    live_news: Any,
    forced_liq_tripped: bool,
    macro_snap: Any,
    ml_verdict: Any,
    cta_momentum_ok: bool,
    risk_approval: Any,
    open_positions_count: int,
    within_capital: bool,
    capital_reason: str,
    is_quarantined: bool,
    kill_switch: bool = False,
) -> dict[str, Any]:
    """
    Evaluate Gates 0..7 deterministically without short-circuiting the trace.
    """
    gate_trace: list[dict[str, Any]] = []
    now_wall = utc_dt or bar_ts
    if now_wall.tzinfo is None:
        now_wall = now_wall.replace(tzinfo=timezone.utc)
    if bar_ts.tzinfo is None:
        bar_ts = bar_ts.replace(tzinfo=timezone.utc)

    # ---- GATE 0: Feed Integrity, Provenance & Candle Timing ----
    max_drift = max(0.50 * max(atr_m5, 0.0), _env_float("MAX_SPOT_BAR_DRIFT_USD", 2.50))
    drift_usd = abs(float(spot_price) - float(bar_close))
    block_fut_shadow = os.environ.get("BLOCK_FUTURES_PROXY_SHADOW", "1") == "1"

    g0_ok = True
    g0_code = None
    g0_detail = "Feed & provenance verified"
    if not feed_valid:
        g0_ok, g0_code, g0_detail = False, "INVALID_FEED", "M5 feed invalid or <30 bars"
    elif not df_h1_available:
        g0_ok, g0_code, g0_detail = False, "H1_FEED_UNAVAILABLE", "H1 feed unavailable"
    elif timeframe_mismatch:
        g0_code = "TIMEFRAME_PROVENANCE_MISMATCH" if "PROVENANCE" in (timeframe_mismatch_reason or "") else "TIMEFRAME_SOURCE_MISMATCH"
        g0_ok, g0_detail = False, timeframe_mismatch_reason or "Timeframe source mismatch"
    elif drift_usd > max_drift:
        g0_ok, g0_code, g0_detail = False, "PRICE_DRIFT_EXCEEDED", f"drift=${drift_usd:.2f} > max=${max_drift:.2f}"
    elif is_live_mode and not (is_broker_spot and data_source == "BROKER_MT5_SPOT"):
        g0_ok, g0_code, g0_detail = False, "NON_BROKER_DATA", f"Live requires BROKER_MT5_SPOT (got {data_source})"
    elif (not is_live_mode) and ((is_futures_proxy and block_fut_shadow) or data_source in ("", "UNKNOWN")):
        g0_ok, g0_code, g0_detail = False, "NON_BROKER_DATA", f"Shadow blocked untrusted/futures source {data_source}"
    gate_trace.append({"gate": "GATE_0_FEED", "passed": g0_ok, "veto_reason_code": g0_code, "detail": g0_detail})

    # ---- GATE 1: Session, DST Killzone, Rollover, Weekend & Trap Hours ----
    check_wall = os.environ.get("GATE1_CHECK_WALL_UTC", "1") == "1"
    strat_arg = strategy_name if action in ("BUY", "SELL") else None
    win_bar = classify_session_window(bar_ts, strategy_name=strat_arg, is_broker_spot=is_live_mode)
    win_wall = classify_session_window(now_wall, strategy_name=strat_arg, is_broker_spot=is_live_mode) if check_wall else win_bar

    g1_ok = bool(win_bar["allowed"] and win_wall["allowed"])
    g1_code = None if g1_ok else (win_wall["veto_reason_code"] if not win_wall["allowed"] else win_bar["veto_reason_code"])
    session_window = win_wall["session_window"] if not win_wall["allowed"] else win_bar["session_window"]
    spread_mult = min(win_bar["spread_mult"], win_wall["spread_mult"])
    tau_spike = min(win_bar["tau_spike_cap"], win_wall["tau_spike_cap"])
    min_caution_floor_R = max(win_bar["min_caution_floor_R"], win_wall["min_caution_floor_R"])
    gate_trace.append({
        "gate": "GATE_1_SESSION",
        "passed": g1_ok,
        "veto_reason_code": g1_code,
        "detail": f"window={session_window}, policy={win_bar['policy']}",
    })

    # ---- GATE 2: Macro News Blackout & Geopolitical Risk Gate ----
    atr_m5_5, atr_m5_50 = compute_atr5_and_atr50(df_m5_proc, fallback_atr=atr_m5)
    baseline_spread = _env_float("BASELINE_SPREAD_USD", 0.42)
    max_spike_cfg = _env_float("MAX_ATR5_TO_ATR50", 2.50)
    tau_spike = min(tau_spike, max_spike_cfg)

    news_locked = bool(getattr(news_status, "is_locked", False))
    calendar_stale = bool(getattr(news_status, "calendar_stale", False))
    geopol_veto = os.environ.get("GATE_GEOPOLITICAL_NEWS_VETO", "1") == "1"
    geo_alert = bool(live_news is not None and getattr(live_news, "risk_alert", False))
    spread_blown = current_spread_usd > (3.0 * baseline_spread)

    g2_ok = True
    g2_code = None
    g2_detail = "Clear of news & geopolitical risk"
    if news_locked:
        g2_ok = False
        g2_code = getattr(news_status, "veto_reason_code", None) or "NEWS_BLACKOUT_TIER2"
        g2_detail = str(getattr(news_status, "reason", "News blackout active"))
    elif calendar_stale:
        g2_ok, g2_code, g2_detail = False, "CALENDAR_SERVICE_OUTAGE", "Economic calendar stale > 1h"
    elif geopol_veto and geo_alert:
        g2_ok, g2_code, g2_detail = False, "GEOPOLITICAL_RISK_ALERT", "Live breaking news volatility alert (<=60m)"
    elif spread_blown and (atr_m5_5 / atr_m5_50) > tau_spike:
        g2_ok, g2_code, g2_detail = False, "NEWS_SPREAD_RECOVERY_HOLD", f"Spread=${current_spread_usd:.2f} > 3x baseline"
    gate_trace.append({"gate": "GATE_2_NEWS", "passed": g2_ok, "veto_reason_code": g2_code, "detail": g2_detail})

    # ---- GATE 3: Pre-Strategy Flash-Crash & M5 Volatility Shock ----
    m5_spike_ratio = atr_m5_5 / atr_m5_50
    g3_ok = (not forced_liq_tripped) and (m5_spike_ratio <= tau_spike)
    g3_code = (
        "FORCED_LIQUIDATION_COOLDOWN"
        if forced_liq_tripped
        else ("ATR_VOLATILITY_SPIKE" if m5_spike_ratio > tau_spike else None)
    )
    gate_trace.append({
        "gate": "GATE_3_VOLATILITY",
        "passed": g3_ok,
        "veto_reason_code": g3_code,
        "detail": f"ATR5/ATR50={m5_spike_ratio:.2f} (cap={tau_spike:.2f}), liq={forced_liq_tripped}",
    })

    # ---- GATE 4: Strategy Signal, MTF Confirmation & TF-Matched Friction ----
    sweep_only = os.environ.get("SWEEP_ONLY_MODE", "0") == "1"
    req_h1_vwap = os.environ.get("REQUIRE_H1_BIAS_FOR_VWAP", "0") == "1"
    atr_tf_5, atr_tf_50 = compute_atr5_and_atr50(eval_df, fallback_atr=atr_m5)
    tau_spread = resolve_tau_spread(eval_tf, spread_mult=spread_mult)
    spread_ratio = current_spread_usd / max(atr_tf_5, 1e-6)
    tf_spike_ratio = atr_tf_5 / max(atr_tf_50, 1e-6)

    g4_ok = True
    g4_code = None
    g4_detail = f"tf={eval_tf}, spread/ATR5={spread_ratio:.3f} (cap={tau_spread:.3f})"
    if action not in ("BUY", "SELL"):
        g4_ok, g4_code, g4_detail = False, "NO_STRATEGY_SIGNAL", "No actionable strategy signal"
    elif sl <= 0:
        g4_ok, g4_code, g4_detail = False, "INVALID_STOP_STRUCTURE", f"Invalid SL={sl}"
    elif strategy_name == "TREND_FOLLOWING_CTA" and bar_time_str and bar_time_str == (last_h1_cta_bar_time or ""):
        g4_ok, g4_code, g4_detail = False, "CTA_BAR_ALREADY_EVALUATED", f"CTA bar {bar_time_str} already evaluated"
    elif sweep_only and strategy_name != "LIQUIDITY_SWEEP_REVERSAL":
        g4_ok, g4_code, g4_detail = False, "NO_STRATEGY_SIGNAL", "SWEEP_ONLY_MODE active"
    elif strategy_name == "VWAP_EMA_PULLBACK" and req_h1_vwap and ((action == "BUY" and h1_trend_bias < 0) or (action == "SELL" and h1_trend_bias > 0)):
        g4_ok, g4_code, g4_detail = False, "H1_TREND_DISAGREEMENT", "VWAP pullback opposes H1 bias"
    elif spread_ratio > tau_spread:
        g4_ok, g4_code, g4_detail = False, "SPREAD_TO_ATR_EXCEEDED", f"spread/ATR5={spread_ratio:.3f} > {tau_spread:.3f}"
    elif tf_spike_ratio > tau_spike:
        g4_ok, g4_code, g4_detail = False, "ATR_VOLATILITY_SPIKE", f"TF ATR5/ATR50={tf_spike_ratio:.2f} > {tau_spike:.2f}"
    gate_trace.append({"gate": "GATE_4_STRATEGY", "passed": g4_ok, "veto_reason_code": g4_code, "detail": g4_detail})

    # ---- GATE 5: Macro Compass Concordance, Breaking News Bias & Unavailability Escalation ----
    macro_score = float(getattr(macro_snap, "concordance_score", 0.0)) if macro_snap is not None else 0.0
    macro_live = bool(getattr(macro_snap, "is_live", False)) if macro_snap is not None else False
    macro_fail_closed = os.environ.get("MACRO_FAIL_CLOSED_ON_OFFLINE", "0") == "1"
    min_exp_R = compute_gate5_min_exp_R(
        action=action,
        macro_snap=macro_snap,
        min_caution_floor_R=min_caution_floor_R,
        live_news=live_news,
    )
    news_bias_lbl = str(getattr(live_news, "gold_bias", "NEUTRAL")).upper() if live_news is not None else "NONE"

    g5_ok = not (macro_fail_closed and not macro_live)
    g5_code = "MACRO_FEED_OFFLINE_BLOCKED" if not g5_ok else None
    gate_trace.append({
        "gate": "GATE_5_MACRO",
        "passed": g5_ok,
        "veto_reason_code": g5_code,
        "detail": f"live={macro_live}, score={macro_score:+.2f}, news_bias={news_bias_lbl}, min_exp_R={min_exp_R:.2f}",
    })

    # ---- GATE 6: Calibrated ML Meta-Filter & $0.52 Cost Drag ----
    allow_cta_bypass = os.environ.get("ALLOW_CTA_ML_BYPASS", "0") == "1"
    ml_dec = str(getattr(ml_verdict, "decision", "ABSTAIN"))
    ml_exp_r = float(getattr(ml_verdict, "expected_R", -1.0))
    ml_prob = float(getattr(ml_verdict, "predicted_win_prob", 0.0))
    ml_reason = str(getattr(ml_verdict, "filter_reason", ""))

    g6_ok = True
    g6_code = None
    if strategy_name == "TREND_FOLLOWING_CTA" and not allow_cta_bypass and not cta_momentum_ok:
        g6_ok, g6_code = False, "CTA_WEAK_H1_MOMENTUM"
    elif "missing required calibrator" in ml_reason.lower() or "no calibrated ml" in ml_reason.lower():
        g6_ok, g6_code = False, "ML_MODEL_OR_CALIBRATOR_MISSING"
    elif not math.isfinite(ml_prob):
        g6_ok, g6_code = False, "ML_LOW_CALIBRATED_PROB"
    elif ml_dec != "TAKE" or ml_exp_r < min_exp_R:
        g6_ok, g6_code = False, "ML_EXPECTED_R_BELOW_HURDLE"
    gate_trace.append({
        "gate": "GATE_6_ML",
        "passed": g6_ok,
        "veto_reason_code": g6_code,
        "detail": f"decision={ml_dec}, E[R]={ml_exp_r:+.3f} vs {min_exp_R:.2f}, prob={ml_prob:.3f}",
    })

    # ---- GATE 7: Risk Governor, Capital Guard & Broker Quarantine ----
    risk_ok = bool(getattr(risk_approval, "approved", False))
    risk_veto = str(getattr(risk_approval, "veto_reason", "") or "")
    g7_ok = bool((not kill_switch) and risk_ok and open_positions_count == 0 and within_capital and not is_quarantined)
    g7_code = None
    if not g7_ok:
        if kill_switch:
            g7_code = "KILL_SWITCH_ACTIVE"
        elif is_quarantined:
            g7_code = "BROKER_QUARANTINED"
        elif open_positions_count > 0:
            g7_code = "OPEN_POSITION_EXISTS"
        elif not within_capital:
            g7_code = "CAPITAL_GUARD_EXCEEDED"
        elif "DAILY LOSS" in risk_veto.upper():
            g7_code = "DAILY_LOSS_LIMIT_2R"
        elif "COOLDOWN" in risk_veto.upper():
            g7_code = "CONSECUTIVE_LOSS_COOLDOWN"
        elif "SPREAD" in risk_veto.upper():
            g7_code = "SPREAD_LIMIT_35_PIPS"
        else:
            g7_code = "UNDERCAPITALIZED_NO_AUTOBUMP"
    gate_trace.append({
        "gate": "GATE_7_RISK",
        "passed": g7_ok,
        "veto_reason_code": g7_code,
        "detail": risk_veto if not risk_ok else (capital_reason if not within_capital else "Approved"),
    })

    first_fail = next((g for g in gate_trace if not g["passed"]), None)
    confirmed = first_fail is None
    return {
        "confirmed": confirmed,
        "failed_gate": first_fail["gate"] if first_fail else None,
        "veto_reason_code": first_fail["veto_reason_code"] if first_fail else None,
        "session_window": session_window,
        "min_exp_R": min_exp_R,
        "gate_trace": gate_trace,
    }

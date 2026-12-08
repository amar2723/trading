"""
3-Stage / 4-Layer D1 + H4 + H1 + M15 BOS -> Retest -> Confirmation Candle Engine.

Implements deterministic, closed-candle multi-timeframe confirmation:
  Layer 1: D1 + H4 + H1 directional alignment (HH+HL Bullish / LL+LH Bearish)
  Layer 2: M15 Break of Structure (Close beyond swing + 0.10*ATR, Body >= 0.50*ATR,
           close in upper/lower 25% of bar range) followed by Retest (1-4 M15 bars)
  Layer 3: M15 Confirmation Candle close beyond retest high/low + 0.05*ATR
  Layer 4: ATR-buffered SL (0.20*ATR beyond retest extreme), >= 2.0R target & clearance
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.benchmark_strategies import CandidateSignal


def _compute_atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev_close).abs(), (low - prev_close).abs()))
    return tr.rolling(period, min_periods=max(2, period // 2)).mean()


def compute_htf_swing_bias(df: Optional[pd.DataFrame], lookback: int = 3) -> str:
    """
    Determine directional structure bias ('BULLISH', 'BEARISH', or 'NEUTRAL')
    from closed higher-timeframe candles using swing highs/lows and EMA alignment.
    """
    if df is None or df.empty or len(df) < 10:
        return "NEUTRAL"
    highs = df["high"].astype(float).values
    lows = df["low"].astype(float).values
    closes = df["close"].astype(float).values

    swing_highs: list[float] = []
    swing_lows: list[float] = []
    n = len(df)
    w = max(1, lookback)
    for idx in range(w, n - w):
        if highs[idx] == np.max(highs[idx - w : idx + w + 1]):
            swing_highs.append(float(highs[idx]))
        if lows[idx] == np.min(lows[idx - w : idx + w + 1]):
            swing_lows.append(float(lows[idx]))

    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        hh = swing_highs[-1] > swing_highs[-2]
        hl = swing_lows[-1] > swing_lows[-2]
        lh = swing_highs[-1] < swing_highs[-2]
        ll = swing_lows[-1] < swing_lows[-2]
        if hh and hl and closes[-1] > swing_lows[-1]:
            return "BULLISH"
        if lh and ll and closes[-1] < swing_highs[-1]:
            return "BEARISH"

    # Fallback to EMA structure when swing count is sparse
    s_close = pd.Series(closes)
    ema20 = float(s_close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(s_close.ewm(span=50, adjust=False).mean().iloc[-1])
    if closes[-1] > ema20 > ema50:
        return "BULLISH"
    if closes[-1] < ema20 < ema50:
        return "BEARISH"
    return "NEUTRAL"


def resample_h1_to_h4(df_h1: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Resample closed H1 bars to complete 4-hour bars."""
    if df_h1 is None or df_h1.empty or "timestamp" not in df_h1.columns:
        return None
    tmp = df_h1.copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"])
    tmp = tmp.sort_values("timestamp").set_index("timestamp")
    counts = tmp["close"].resample("4h").count()
    out = tmp.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    })
    out = out[counts >= 4].dropna(subset=["open", "high", "low", "close"]).reset_index()
    return out


class BOSRetestFSM:
    """
    Deterministic D1 + H4 + H1 + M15 BOS -> Retest -> Confirmation Candle engine.
    Returns (status, CandidateSignal | None, reason) where status is
    'CONFIRMED', 'WAIT', or 'REJECT'.
    """

    @staticmethod
    def evaluate(
        df_m15: Optional[pd.DataFrame],
        df_h1: Optional[pd.DataFrame],
        df_h4: Optional[pd.DataFrame] = None,
        df_d1: Optional[pd.DataFrame] = None,
        liquidity_levels: Optional[dict] = None,
        min_rr: float = 2.0,
    ) -> tuple[str, Optional[CandidateSignal], str]:
        if df_m15 is None or df_m15.empty or len(df_m15) < 30:
            return "REJECT", None, "INSUFFICIENT_M15_BARS"

        # Layer 1: H4 + H1 must agree, and D1 must not oppose (D1=NEUTRAL is allowed)
        h1_bias = compute_htf_swing_bias(df_h1, lookback=2)
        h4_src = df_h4 if (df_h4 is not None and len(df_h4) >= 10) else resample_h1_to_h4(df_h1)
        h4_bias = compute_htf_swing_bias(h4_src, lookback=2)
        d1_bias = compute_htf_swing_bias(df_d1, lookback=2) if (df_d1 is not None and len(df_d1) >= 10) else h4_bias

        if h1_bias == "NEUTRAL" or h4_bias == "NEUTRAL":
            return "REJECT", None, f"HTF_NEUTRAL (D1={d1_bias}, H4={h4_bias}, H1={h1_bias})"
        if h4_bias != h1_bias:
            return "REJECT", None, f"HTF_D1_H4_H1_DISAGREEMENT (D1={d1_bias}, H4={h4_bias}, H1={h1_bias})"
        if d1_bias != "NEUTRAL" and d1_bias != h4_bias:
            return "REJECT", None, f"HTF_D1_H4_H1_DISAGREEMENT (D1={d1_bias}, H4={h4_bias}, H1={h1_bias})"

        direction = "BUY" if h1_bias == "BULLISH" else "SELL"
        atr_series = _compute_atr_series(df_m15, period=14)
        atr_m15 = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else 3.50
        atr_m15 = max(atr_m15, 0.50)

        opens = df_m15["open"].astype(float).values
        highs = df_m15["high"].astype(float).values
        lows = df_m15["low"].astype(float).values
        closes = df_m15["close"].astype(float).values
        n = len(df_m15)
        bar_time = str(df_m15["timestamp"].iloc[-1]) if "timestamp" in df_m15.columns else ""

        # Layer 2 & 3: Search recent closed M15 bars for BOS -> Retest (1-4 bars) -> Confirmation (-1)
        start_b = max(20, n - 7)
        saw_wait = False
        wait_reason = ""

        for b_idx in range(n - 2, start_b - 1, -1):
            b_atr = float(atr_series.iloc[b_idx]) if pd.notna(atr_series.iloc[b_idx]) else atr_m15
            b_atr = max(b_atr, 0.50)
            swing_high = float(np.max(highs[max(0, b_idx - 20) : b_idx]))
            swing_low = float(np.min(lows[max(0, b_idx - 20) : b_idx]))

            b_open, b_high, b_low, b_close = opens[b_idx], highs[b_idx], lows[b_idx], closes[b_idx]
            b_range = max(b_high - b_low, 1e-6)
            b_body = abs(b_close - b_open)

            if direction == "BUY":
                bos_ok = (
                    b_close > swing_high + (0.10 * b_atr)
                    and b_body >= (0.50 * b_atr)
                    and (b_high - b_close) <= (0.25 * b_range)
                )
                level = swing_high
            else:
                bos_ok = (
                    b_close < swing_low - (0.10 * b_atr)
                    and b_body >= (0.50 * b_atr)
                    and (b_close - b_low) <= (0.25 * b_range)
                )
                level = swing_low

            if not bos_ok:
                continue

            # Step B: Retest within 1-4 M15 bars after breakout (with max 0.50*ATR penetration limit)
            retest_idx: Optional[int] = None
            max_r = min(b_idx + 4, n - 1)
            for r_idx in range(b_idx + 1, max_r + 1):
                if direction == "BUY":
                    if (level - 0.50 * b_atr) <= lows[r_idx] <= (level + 0.05 * b_atr) and closes[r_idx] > level:
                        retest_idx = r_idx
                        break
                else:
                    if (level - 0.05 * b_atr) <= highs[r_idx] <= (level + 0.50 * b_atr) and closes[r_idx] < level:
                        retest_idx = r_idx
                        break

            if retest_idx is None:
                if (n - 1 - b_idx) < 4:
                    saw_wait = True
                    wait_reason = f"WAIT_RETEST (M15 BOS @ {level:.2f})"
                continue

            if retest_idx == n - 1:
                saw_wait = True
                wait_reason = f"WAIT_CONFIRMATION_CANDLE (Retest held @ {level:.2f})"
                continue

            # Check no intermediate invalidation between retest_idx and n-1
            retest_low = float(lows[retest_idx])
            retest_high = float(highs[retest_idx])
            invalidated = False
            for k in range(retest_idx + 1, n - 1):
                if (direction == "BUY" and closes[k] < retest_low) or (direction == "SELL" and closes[k] > retest_high):
                    invalidated = True
                    break
            if invalidated:
                continue

            # Step C: Confirmation candle on latest closed bar (n - 1) with directional body & strong close
            conf_open = float(opens[-1])
            conf_high = float(highs[-1])
            conf_low = float(lows[-1])
            conf_close = float(closes[-1])
            conf_range = max(conf_high - conf_low, 1e-6)
            conf_body = abs(conf_close - conf_open)
            if direction == "BUY":
                req_close = retest_high + (0.05 * atr_m15)
                strong_conf = (
                    conf_close > req_close
                    and conf_close > conf_open
                    and conf_body >= (0.30 * atr_m15)
                    and (conf_high - conf_close) <= (0.35 * conf_range)
                )
                if not strong_conf:
                    if (n - 1 - retest_idx) <= 2:
                        saw_wait = True
                        wait_reason = f"WAIT_CONFIRMATION_CLOSE ({conf_close:.2f} vs {req_close:.2f})"
                    continue
                entry = round(conf_close, 2)
                sl = round(retest_low - (0.20 * atr_m15), 2)
                risk_dist = entry - sl
                if risk_dist <= 0.50:
                    continue
                tp1 = round(entry + (min_rr * risk_dist), 2)
                tp2 = round(entry + ((min_rr + 1.0) * risk_dist), 2)
                be_trig = round(entry + max(risk_dist * 0.75, 3.50), 2)
            else:
                req_close = retest_low - (0.05 * atr_m15)
                strong_conf = (
                    conf_close < req_close
                    and conf_close < conf_open
                    and conf_body >= (0.30 * atr_m15)
                    and (conf_close - conf_low) <= (0.35 * conf_range)
                )
                if not strong_conf:
                    if (n - 1 - retest_idx) <= 2:
                        saw_wait = True
                        wait_reason = f"WAIT_CONFIRMATION_CLOSE ({conf_close:.2f} vs {req_close:.2f})"
                    continue
                entry = round(conf_close, 2)
                sl = round(retest_high + (0.20 * atr_m15), 2)
                risk_dist = sl - entry
                if risk_dist <= 0.50:
                    continue
                tp1 = round(entry - (min_rr * risk_dist), 2)
                tp2 = round(entry - ((min_rr + 1.0) * risk_dist), 2)
                be_trig = round(entry - max(risk_dist * 0.75, 3.50), 2)

            # Step D: Target Clearance Check against HTF & Intraday Liquidity Obstacles
            if liquidity_levels:
                blockers = (
                    [
                        liquidity_levels.get("pdh"),
                        liquidity_levels.get("pwh"),
                        liquidity_levels.get("vah"),
                        liquidity_levels.get("asia_high"),
                        liquidity_levels.get("lon_high"),
                        liquidity_levels.get("poc"),
                    ]
                    if direction == "BUY"
                    else [
                        liquidity_levels.get("pdl"),
                        liquidity_levels.get("pwl"),
                        liquidity_levels.get("val"),
                        liquidity_levels.get("asia_low"),
                        liquidity_levels.get("lon_low"),
                        liquidity_levels.get("poc"),
                    ]
                )
                for blk in blockers:
                    if blk is not None:
                        dist_to_blk = (float(blk) - entry) if direction == "BUY" else (entry - float(blk))
                        if 0.0 < dist_to_blk < (1.5 * risk_dist):
                            return "REJECT", None, f"TARGET_CLEARANCE_BLOCKED (Liquidity obstacle {float(blk):.2f} < 1.5R)"

            sig = CandidateSignal(
                strategy_name="BOS_RETEST_CONFIRMATION",
                action=direction,
                entry=entry,
                sl=sl,
                tp1=tp1,
                tp2=tp2,
                be_trigger=be_trig,
                risk_reward=f"1 : {min_rr:.1f}",
                risk_pips=round(risk_dist * 10.0, 1),
                confidence=82.0,
                rationale=(
                    f"D1={d1_bias}, H4={h4_bias}, H1={h1_bias}; M15 BOS @ {level:.2f}, "
                    f"Retest held, Confirmation close {conf_close:.2f}"
                ),
                bar_time=bar_time,
            )
            return "CONFIRMED", sig, sig.rationale

        if saw_wait:
            return "WAIT", None, wait_reason
        return "REJECT", None, f"NO_M15_BOS_RETEST_SETUP (D1={d1_bias}, H4={h4_bias}, H1={h1_bias})"

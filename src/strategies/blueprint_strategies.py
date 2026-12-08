from __future__ import annotations

"""
Standalone XAUUSD Blueprint Strategy Modules (S04, S08, S10, S11, S12).

Completes the 12-strategy modular suite alongside `BOSRetestFSM` and the
7 strategies in `benchmark_strategies.py`:
- S04: Equal-High / Equal-Low Liquidity Sweep & Reclaim (`S04_EQUAL_HIGH_LOW_SWEEP`)
- S08: Support / Resistance Multi-Touch Rejection (`S08_SR_REJECTION`)
- S10: Fair Value Gap (FVG) Mitigation & Continuation (`S10_FVG_RETEST`)
- S11: Order Block (OB) Retest after Displacement (`S11_ORDER_BLOCK_RETEST`)
- S12: Fibonacci 0.50-0.786 Golden-Pocket Pullback (`S12_FIBONACCI_PULLBACK`)
"""

import numpy as np
import pandas as pd

from src.pattern_detection.fvg import detect_fvg
from src.pattern_detection.order_blocks import detect_order_blocks
from src.strategies.benchmark_strategies import CandidateSignal


def _compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Compute rolling ATR with safe floor for XAUUSD."""
    if "atr" in df.columns and pd.notna(df["atr"].iloc[-1]):
        return max(float(df["atr"].iloc[-1]), 0.50)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    atr_val = tr.rolling(period, min_periods=2).mean().iloc[-1]
    return max(float(atr_val) if pd.notna(atr_val) else 2.50, 0.50)


def _resolve_h1_bias(df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> tuple[bool, bool]:
    """Return (h1_bull, h1_bear) causally from column or completed H1 bars."""
    if "h1_trend_bias" in df.columns:
        bias_val = int(df["h1_trend_bias"].iloc[-1])
        return bias_val == 1, bias_val == -1
    if df_h1 is not None and len(df_h1) >= 20:
        h1_closed = df_h1.iloc[:-1] if len(df_h1) > 20 else df_h1
        h1_c = h1_closed["close"].astype(float)
        h1_e50 = float(h1_c.ewm(span=50).mean().iloc[-1])
        last_c = float(h1_c.iloc[-1])
        return last_c > h1_e50, last_c < h1_e50
    return True, True  # Neutral fallback when H1 is unavailable


def _build_signal(
    strategy_name: str,
    action: str,
    entry: float,
    risk_dist: float,
    confidence: float,
    rationale: str,
    bar_time: str,
) -> CandidateSignal:
    """Construct a standardized CandidateSignal with 1:2.0 TP1 and 1:3.0 TP2."""
    entry_r = round(float(entry), 2)
    if action == "HOLD":
        return CandidateSignal(
            strategy_name=strategy_name,
            action="HOLD",
            entry=entry_r,
            sl=entry_r,
            tp1=entry_r,
            tp2=entry_r,
            be_trigger=entry_r,
            risk_reward="1:1",
            risk_pips=0.0,
            confidence=confidence,
            rationale=rationale,
            bar_time=bar_time,
        )

    risk_dist = round(max(float(risk_dist), 1.50), 2)
    sign = 1.0 if action == "BUY" else -1.0
    sl = round(entry_r - sign * risk_dist, 2)
    tp1 = round(entry_r + sign * (risk_dist * 2.0), 2)
    tp2 = round(entry_r + sign * (risk_dist * 3.0), 2)
    be_trig = round(entry_r + sign * risk_dist, 2)
    return CandidateSignal(
        strategy_name=strategy_name,
        action=action,
        entry=entry_r,
        sl=sl,
        tp1=tp1,
        tp2=tp2,
        be_trigger=be_trig,
        risk_reward="1 : 2.0",
        risk_pips=round(risk_dist * 10.0, 1),
        confidence=confidence,
        rationale=rationale,
        bar_time=bar_time,
    )


class S04_EqualHighLowSweepStrategy:
    """S04: Equal Highs (BSL) / Equal Lows (SSL) Sweep & Reclaim."""

    name = "S04_EQUAL_HIGH_LOW_SWEEP"

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        bar_time = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else ""
        current_price = float(df["close"].iloc[-1])
        if len(df) < 35:
            return _build_signal(cls.name, "HOLD", current_price, 0.0, 0.0, "Insufficient bars for S04", bar_time)

        atr = _compute_atr(df)
        tol = 0.20 * atr
        win = df.iloc[-31:-1]
        highs = win["high"].astype(float).values
        lows = win["low"].astype(float).values

        cur_open = float(df["open"].iloc[-1])
        cur_high = float(df["high"].iloc[-1])
        cur_low = float(df["low"].iloc[-1])
        h1_bull, h1_bear = _resolve_h1_bias(df, df_h1)

        # Find equal lows cluster (SSL)
        ssl_level = None
        min_low = float(np.min(lows))
        if int(np.sum(np.abs(lows - min_low) <= tol)) >= 2:
            ssl_level = min_low

        # Find equal highs cluster (BSL)
        bsl_level = None
        max_high = float(np.max(highs))
        if int(np.sum(np.abs(highs - max_high) <= tol)) >= 2:
            bsl_level = max_high

        if ssl_level is not None and h1_bull and cur_low < ssl_level and current_price > ssl_level and current_price > cur_open:
            risk_dist = max((current_price - cur_low) + 0.25 * atr, atr * 1.4, 2.50)
            return _build_signal(
                cls.name, "BUY", current_price, risk_dist, 76.0,
                f"S04 Equal-Lows SSL Sweep & Reclaim at ${ssl_level:.2f} (wick low ${cur_low:.2f}).",
                bar_time,
            )

        if bsl_level is not None and h1_bear and cur_high > bsl_level and current_price < bsl_level and current_price < cur_open:
            risk_dist = max((cur_high - current_price) + 0.25 * atr, atr * 1.4, 2.50)
            return _build_signal(
                cls.name, "SELL", current_price, risk_dist, 76.0,
                f"S04 Equal-Highs BSL Sweep & Reclaim at ${bsl_level:.2f} (wick high ${cur_high:.2f}).",
                bar_time,
            )

        return _build_signal(cls.name, "HOLD", current_price, 0.0, 50.0, "No S04 equal-high/low sweep reclaim.", bar_time)


class S08_SupportResistanceRejectionStrategy:
    """S08: Multi-Touch Support/Resistance Pin-Bar Rejection."""

    name = "S08_SR_REJECTION"

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        bar_time = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else ""
        current_price = float(df["close"].iloc[-1])
        if len(df) < 35:
            return _build_signal(cls.name, "HOLD", current_price, 0.0, 0.0, "Insufficient bars for S08", bar_time)

        atr = _compute_atr(df)
        tol = 0.25 * atr
        win = df.iloc[-35:-1]
        support = float(win["low"].astype(float).quantile(0.10))
        resistance = float(win["high"].astype(float).quantile(0.90))

        sup_touches = int((win["low"].astype(float) <= support + tol).sum())
        res_touches = int((win["high"].astype(float) >= resistance - tol).sum())

        cur_open = float(df["open"].iloc[-1])
        cur_high = float(df["high"].iloc[-1])
        cur_low = float(df["low"].iloc[-1])
        bar_range = max(cur_high - cur_low, 1e-6)
        lower_wick = min(cur_open, current_price) - cur_low
        upper_wick = cur_high - max(cur_open, current_price)

        h1_bull, h1_bear = _resolve_h1_bias(df, df_h1)

        if (
            h1_bull
            and sup_touches >= 2
            and cur_low <= support + tol
            and current_price > support
            and (lower_wick / bar_range) >= 0.50
            and ((current_price - cur_low) / bar_range) >= 0.60
        ):
            risk_dist = max((current_price - cur_low) + 0.20 * atr, atr * 1.4, 2.50)
            return _build_signal(
                cls.name, "BUY", current_price, risk_dist, 74.0,
                f"S08 Support Rejection BUY at ${support:.2f} ({sup_touches} touches, lower wick {lower_wick/bar_range:.0%}).",
                bar_time,
            )

        if (
            h1_bear
            and res_touches >= 2
            and cur_high >= resistance - tol
            and current_price < resistance
            and (upper_wick / bar_range) >= 0.50
            and ((cur_high - current_price) / bar_range) >= 0.60
        ):
            risk_dist = max((cur_high - current_price) + 0.20 * atr, atr * 1.4, 2.50)
            return _build_signal(
                cls.name, "SELL", current_price, risk_dist, 74.0,
                f"S08 Resistance Rejection SELL at ${resistance:.2f} ({res_touches} touches, upper wick {upper_wick/bar_range:.0%}).",
                bar_time,
            )

        return _build_signal(cls.name, "HOLD", current_price, 0.0, 50.0, "No S08 multi-touch S/R rejection.", bar_time)


class S10_FVGRetestStrategy:
    """S10: Fair Value Gap (FVG) Mitigation & Continuation."""

    name = "S10_FVG_RETEST"

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        bar_time = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else ""
        current_price = float(df["close"].iloc[-1])
        if len(df) < 25:
            return _build_signal(cls.name, "HOLD", current_price, 0.0, 0.0, "Insufficient bars for S10", bar_time)

        atr = _compute_atr(df)
        fvg_df = detect_fvg(df.reset_index(drop=True))
        lookback = fvg_df.iloc[-15:-1]

        cur_open = float(df["open"].iloc[-1])
        cur_high = float(df["high"].iloc[-1])
        cur_low = float(df["low"].iloc[-1])
        h1_bull, h1_bear = _resolve_h1_bias(df, df_h1)

        bull_fvgs = lookback[lookback["bullish_fvg"] == 1]
        if h1_bull and not bull_fvgs.empty and current_price > cur_open:
            last_fvg = bull_fvgs.iloc[-1]
            top = float(last_fvg["fvg_top"])
            bot = float(last_fvg["fvg_bottom"])
            if cur_low <= top and cur_low >= bot - 0.20 * atr and current_price > top:
                risk_dist = max((current_price - min(bot, cur_low)) + 0.20 * atr, atr * 1.4, 2.50)
                return _build_signal(
                    cls.name, "BUY", current_price, risk_dist, 75.0,
                    f"S10 Bullish FVG Mitigation BUY ([${bot:.2f}-${top:.2f}]).",
                    bar_time,
                )

        bear_fvgs = lookback[lookback["bearish_fvg"] == 1]
        if h1_bear and not bear_fvgs.empty and current_price < cur_open:
            last_fvg = bear_fvgs.iloc[-1]
            top = float(last_fvg["fvg_top"])
            bot = float(last_fvg["fvg_bottom"])
            if cur_high >= bot and cur_high <= top + 0.20 * atr and current_price < bot:
                risk_dist = max((max(top, cur_high) - current_price) + 0.20 * atr, atr * 1.4, 2.50)
                return _build_signal(
                    cls.name, "SELL", current_price, risk_dist, 75.0,
                    f"S10 Bearish FVG Mitigation SELL ([${bot:.2f}-${top:.2f}]).",
                    bar_time,
                )

        return _build_signal(cls.name, "HOLD", current_price, 0.0, 50.0, "No S10 FVG mitigation setup.", bar_time)


class S11_OrderBlockRetestStrategy:
    """S11: Institutional Order Block (OB) Retest after Displacement."""

    name = "S11_ORDER_BLOCK_RETEST"

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        bar_time = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else ""
        current_price = float(df["close"].iloc[-1])
        if len(df) < 25:
            return _build_signal(cls.name, "HOLD", current_price, 0.0, 0.0, "Insufficient bars for S11", bar_time)

        atr = _compute_atr(df)
        ob_df = detect_order_blocks(df.reset_index(drop=True))
        lookback = ob_df.iloc[-20:-1]

        cur_open = float(df["open"].iloc[-1])
        cur_high = float(df["high"].iloc[-1])
        cur_low = float(df["low"].iloc[-1])
        h1_bull, h1_bear = _resolve_h1_bias(df, df_h1)

        bull_obs = lookback[lookback["bullish_ob"] == 1]
        if h1_bull and not bull_obs.empty and current_price > cur_open:
            last_ob = bull_obs.iloc[-1]
            ob_h = float(last_ob["ob_high"])
            ob_l = float(last_ob["ob_low"])
            if cur_low <= ob_h and cur_low >= ob_l - 0.20 * atr and current_price > ob_h:
                risk_dist = max((current_price - min(ob_l, cur_low)) + 0.20 * atr, atr * 1.5, 2.50)
                return _build_signal(
                    cls.name, "BUY", current_price, risk_dist, 76.0,
                    f"S11 Bullish Order Block Retest BUY ([${ob_l:.2f}-${ob_h:.2f}]).",
                    bar_time,
                )

        bear_obs = lookback[lookback["bearish_ob"] == 1]
        if h1_bear and not bear_obs.empty and current_price < cur_open:
            last_ob = bear_obs.iloc[-1]
            ob_h = float(last_ob["ob_high"])
            ob_l = float(last_ob["ob_low"])
            if cur_high >= ob_l and cur_high <= ob_h + 0.20 * atr and current_price < ob_l:
                risk_dist = max((max(ob_h, cur_high) - current_price) + 0.20 * atr, atr * 1.5, 2.50)
                return _build_signal(
                    cls.name, "SELL", current_price, risk_dist, 76.0,
                    f"S11 Bearish Order Block Retest SELL ([${ob_l:.2f}-${ob_h:.2f}]).",
                    bar_time,
                )

        return _build_signal(cls.name, "HOLD", current_price, 0.0, 50.0, "No S11 Order Block retest setup.", bar_time)


class S12_FibonacciPullbackStrategy:
    """S12: Fibonacci 0.50-0.786 Golden-Pocket Impulse Pullback."""

    name = "S12_FIBONACCI_PULLBACK"

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        bar_time = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else ""
        current_price = float(df["close"].iloc[-1])
        if len(df) < 40:
            return _build_signal(cls.name, "HOLD", current_price, 0.0, 0.0, "Insufficient bars for S12", bar_time)

        atr = _compute_atr(df)
        win = df.iloc[-40:-1]
        swing_low = float(win["low"].astype(float).min())
        swing_high = float(win["high"].astype(float).max())
        impulse_range = swing_high - swing_low
        if impulse_range < 2.0 * atr:
            return _build_signal(cls.name, "HOLD", current_price, 0.0, 50.0, "Impulse range < 2.0x ATR for S12.", bar_time)

        low_pos = int(np.argmin(win["low"].astype(float).values))
        high_pos = int(np.argmax(win["high"].astype(float).values))

        cur_open = float(df["open"].iloc[-1])
        cur_high = float(df["high"].iloc[-1])
        cur_low = float(df["low"].astype(float).values[-1])
        h1_bull, h1_bear = _resolve_h1_bias(df, df_h1)

        # Bullish impulse (swing low came before swing high)
        if h1_bull and low_pos < high_pos and current_price > cur_open:
            fib_50 = swing_high - 0.50 * impulse_range
            fib_786 = swing_high - 0.786 * impulse_range
            if cur_low <= fib_50 and cur_low >= fib_786 and current_price >= fib_50:
                risk_dist = max((current_price - fib_786) + 0.20 * atr, atr * 1.5, 2.50)
                return _build_signal(
                    cls.name, "BUY", current_price, risk_dist, 74.0,
                    f"S12 Fib Golden-Pocket BUY (0.50=${fib_50:.2f}, 0.786=${fib_786:.2f}).",
                    bar_time,
                )

        # Bearish impulse (swing high came before swing low)
        if h1_bear and high_pos < low_pos and current_price < cur_open:
            fib_50 = swing_low + 0.50 * impulse_range
            fib_786 = swing_low + 0.786 * impulse_range
            if cur_high >= fib_50 and cur_high <= fib_786 and current_price <= fib_50:
                risk_dist = max((fib_786 - current_price) + 0.20 * atr, atr * 1.5, 2.50)
                return _build_signal(
                    cls.name, "SELL", current_price, risk_dist, 74.0,
                    f"S12 Fib Golden-Pocket SELL (0.50=${fib_50:.2f}, 0.786=${fib_786:.2f}).",
                    bar_time,
                )

        return _build_signal(cls.name, "HOLD", current_price, 0.0, 50.0, "No S12 Fibonacci golden-pocket setup.", bar_time)


BLUEPRINT_STRATEGIES = [
    S04_EqualHighLowSweepStrategy,
    S08_SupportResistanceRejectionStrategy,
    S10_FVGRetestStrategy,
    S11_OrderBlockRetestStrategy,
    S12_FibonacciPullbackStrategy,
]

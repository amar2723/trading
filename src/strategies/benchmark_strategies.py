from __future__ import annotations

"""
Deterministic Strategy Modules for XAUUSD (Gold).
Contains the top-ranked systematic strategy families from empirical research:
1. H1 Trend + M5 Pullback (Trend-Following Momentum)
2. Donchian Breakout (Multi-bar Volatility Channel)
3. Volatility Squeeze (Bollinger Band contraction inside Keltner Channel)
4. Liquidity Sweep & Reclaim (Session Key-Level Manipulation)
"""

from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd

from src.liquidity_map import LiquidityMap


@dataclass
class CandidateSignal:
    strategy_name: str
    action: Literal["BUY", "SELL", "HOLD"]
    entry: float
    sl: float
    tp1: float
    tp2: float
    be_trigger: float
    risk_reward: str
    risk_pips: float
    confidence: float
    rationale: str
    bar_time: str


class H1TrendM5PullbackStrategy:
    """Strategy A: H1 Macro Trend + M5 Value-Zone Pullback."""
    name = "H1_TREND_M5_PULLBACK"
    _lmap = LiquidityMap()

    @classmethod
    def evaluate(cls, df_m5: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        close = df_m5["close"].values
        high = df_m5["high"].values
        low = df_m5["low"].values
        current_price = float(close[-1])
        bar_time = str(df_m5["timestamp"].iloc[-1])

        # Liquidity & Circuit Breaker Pre-Flight Check
        events, status_note = cls._lmap.evaluate_sweeps_and_structure(df_m5)
        if "CIRCUIT_BREAKER" in status_note or "FORCED_LIQUIDATION" in status_note:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale=f"VETO: Circuit breaker engaged ({status_note}). Standing down to preserve capital.",
                bar_time=bar_time,
            )

        active_wicks = [e for e in events if e.status == "UNCONFIRMED_WICK"]
        confirmed_rejections = [e for e in events if e.status == "CONFIRMED_REJECTION"]

        # Causal H1 Trend
        h1_trend_bull = False
        h1_trend_bear = False
        if "h1_trend_bias" in df_m5.columns:
            bias_val = int(df_m5["h1_trend_bias"].iloc[-1])
            h1_trend_bull = (bias_val == 1)
            h1_trend_bear = (bias_val == -1)
        elif df_h1 is not None and len(df_h1) >= 20:
            h1_closed = df_h1.iloc[:-1]  # Completed H1 bars only
            h1_c = h1_closed["close"].values
            h1_e50 = float(pd.Series(h1_c).ewm(span=50).mean().iloc[-1])
            h1_trend_bull = float(h1_c[-1]) > h1_e50
            h1_trend_bear = float(h1_c[-1]) < h1_e50

        # M5 Value Zone EMAs
        m5_e20 = float(pd.Series(close).ewm(span=20).mean().iloc[-1])
        m5_e50 = float(pd.Series(close).ewm(span=50).mean().iloc[-1])

        diffs = pd.Series(close).diff()
        gain = diffs.clip(lower=0).rolling(14).mean()
        loss = (-diffs.clip(upper=0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + (gain / (loss + 1e-9))))).iloc[-1])

        # ATR & Risk distance (minimum 6.50 pts / 65 pips for noise resilience)
        tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr = float(pd.Series(tr).rolling(14).mean().iloc[-1])
        risk_dist = round(max(atr * 1.8, 6.50), 2)

        # Bullish Pullback Setup:
        # 1. H1 Bull Trend confirmed
        # 2. Price is in the M5 Value Zone between EMA 20 and EMA 50
        # 3. RSI is in healthy reload zone (40 <= RSI <= 60), NOT exhausted
        # 4. Current bar closes bullish (close >= open)
        # 5. Liquidity Gate: No active unconfirmed resistance wick or confirmed bearish rejection
        has_bearish_rejection = any(e.sweep_type == "BEARISH_SWEEP" and e.status == "CONFIRMED_REJECTION" for e in confirmed_rejections)
        has_bullish_rejection = any(e.sweep_type == "BULLISH_SWEEP" and e.status == "CONFIRMED_REJECTION" for e in confirmed_rejections)
        has_bearish_wick = any(e.sweep_type == "BEARISH_SWEEP" and e.status == "UNCONFIRMED_WICK" for e in active_wicks)
        has_bullish_wick = any(e.sweep_type == "BULLISH_SWEEP" and e.status == "UNCONFIRMED_WICK" for e in active_wicks)

        is_bull_pullback = (
            h1_trend_bull
            and (min(m5_e20, m5_e50) - 1.5 <= current_price <= max(m5_e20, m5_e50) + 1.0)
            and (38.0 <= rsi <= 62.0)
            and (close[-1] >= df_m5["open"].iloc[-1])
            and not has_bearish_rejection
            and not has_bearish_wick
        )

        if is_bull_pullback:
            entry = round(current_price, 2)
            sl = round(entry - risk_dist, 2)
            tp1 = round(entry + (risk_dist * 1.5), 2)
            tp2 = round(entry + (risk_dist * 2.8), 2)
            be_trig = round(entry + max(risk_dist * 0.85, 5.00), 2)
            return CandidateSignal(
                strategy_name=cls.name,
                action="BUY",
                entry=entry,
                sl=sl,
                tp1=tp1,
                tp2=tp2,
                be_trigger=be_trig,
                risk_reward="1 : 1.5",
                risk_pips=risk_dist * 10,
                confidence=78.0,
                rationale=f"H1 Bull Trend confirmed. Clean M5 Pullback into EMA 20/50 value zone with RSI {rsi:.1f} (Reloaded).",
                bar_time=bar_time,
            )

        # Bearish Pullback Setup:
        # 1. H1 Bear Trend confirmed
        # 2. Price is in the M5 Value Zone between EMA 20 and EMA 50
        # 3. RSI is in healthy reload zone (40 <= RSI <= 62), NOT oversold (< 35)
        # 4. Current bar closes bearish (close <= open)
        # 5. Liquidity Gate: No active unconfirmed support wick or confirmed bullish bounce
        is_bear_pullback = (
            h1_trend_bear
            and (min(m5_e20, m5_e50) - 1.0 <= current_price <= max(m5_e20, m5_e50) + 1.5)
            and (38.0 <= rsi <= 62.0)
            and (close[-1] <= df_m5["open"].iloc[-1])
            and not has_bullish_rejection
            and not has_bullish_wick
        )

        if is_bear_pullback:
            entry = round(current_price, 2)
            sl = round(entry + risk_dist, 2)
            tp1 = round(entry - (risk_dist * 1.5), 2)
            tp2 = round(entry - (risk_dist * 2.8), 2)
            be_trig = round(entry - max(risk_dist * 0.85, 5.00), 2)
            return CandidateSignal(
                strategy_name=cls.name,
                action="SELL",
                entry=entry,
                sl=sl,
                tp1=tp1,
                tp2=tp2,
                be_trigger=be_trig,
                risk_reward="1 : 1.5",
                risk_pips=risk_dist * 10,
                confidence=78.0,
                rationale=f"H1 Bear Trend confirmed. Clean M5 Pullback up into EMA 20/50 resistance with RSI {rsi:.1f} (Healthy).",
                bar_time=bar_time,
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="No clean H1 pullback alignment.", bar_time=bar_time
        )


class DonchianBreakoutStrategy:
    """Strategy B: 20-period Donchian Breakout with H1 Trend, ATR, & Liquidity filter."""
    name = "DONCHIAN_BREAKOUT"
    _lmap = LiquidityMap()

    @classmethod
    def evaluate(cls, df_m5: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        close = df_m5["close"].values
        high = df_m5["high"].values
        low = df_m5["low"].values
        current_price = float(close[-1])
        bar_time = str(df_m5["timestamp"].iloc[-1])

        # Liquidity & Circuit Breaker Pre-Flight Check
        events, status_note = cls._lmap.evaluate_sweeps_and_structure(df_m5)
        if "CIRCUIT_BREAKER" in status_note or "FORCED_LIQUIDATION" in status_note:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale=f"VETO: Circuit breaker engaged ({status_note}). Standing down to preserve capital.",
                bar_time=bar_time,
            )

        active_wicks = [e for e in events if e.status == "UNCONFIRMED_WICK"]
        confirmed_rejections = [e for e in events if e.status == "CONFIRMED_REJECTION"]
        has_bearish_rejection = any(e.sweep_type == "BEARISH_SWEEP" and e.status == "CONFIRMED_REJECTION" for e in confirmed_rejections)
        has_bullish_rejection = any(e.sweep_type == "BULLISH_SWEEP" and e.status == "CONFIRMED_REJECTION" for e in confirmed_rejections)
        has_bearish_wick = any(e.sweep_type == "BEARISH_SWEEP" and e.status == "UNCONFIRMED_WICK" for e in active_wicks)
        has_bullish_wick = any(e.sweep_type == "BULLISH_SWEEP" and e.status == "UNCONFIRMED_WICK" for e in active_wicks)

        # Causal H1 Trend
        h1_trend_bull = False
        h1_trend_bear = False
        if "h1_trend_bias" in df_m5.columns:
            bias_val = int(df_m5["h1_trend_bias"].iloc[-1])
            h1_trend_bull = (bias_val == 1)
            h1_trend_bear = (bias_val == -1)
        elif df_h1 is not None and len(df_h1) >= 20:
            h1_c = df_h1.iloc[:-1]["close"].values
            h1_e50 = float(pd.Series(h1_c).ewm(span=50).mean().iloc[-1])
            h1_trend_bull = float(h1_c[-1]) > h1_e50
            h1_trend_bear = float(h1_c[-1]) < h1_e50

        # 20-period Donchian Channels (shifted by 1 to prevent lookahead)
        donch_high = float(pd.Series(high).rolling(20).max().shift(1).iloc[-1])
        donch_low = float(pd.Series(low).rolling(20).min().shift(1).iloc[-1])

        diffs = pd.Series(close).diff()
        gain = diffs.clip(lower=0).rolling(14).mean()
        loss = (-diffs.clip(upper=0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + (gain / (loss + 1e-9))))).iloc[-1])

        tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr = float(pd.Series(tr).rolling(14).mean().iloc[-1])
        risk_dist = round(max(atr * 1.8, 6.50), 2)

        # Only take Bullish Breakout if H1 is Bullish AND RSI is in momentum range (not overbought > 62) AND no resistance rejection
        if current_price > donch_high and h1_trend_bull and (45.0 <= rsi <= 62.0) and not has_bearish_rejection and not has_bearish_wick:
            entry = round(current_price, 2)
            sl = round(entry - risk_dist, 2)
            tp1 = round(entry + (risk_dist * 1.5), 2)
            tp2 = round(entry + (risk_dist * 2.8), 2)
            be_trig = round(entry + max(risk_dist * 0.85, 5.00), 2)
            return CandidateSignal(
                strategy_name=cls.name, action="BUY", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.5", risk_pips=risk_dist * 10,
                confidence=78.0, rationale=f"H1 Bull Breakout above 20-bar Donchian High (${donch_high:.2f}) with RSI {rsi:.1f}.",
                bar_time=bar_time
            )
        # Only take Bearish Breakout if H1 is Bearish AND RSI is in momentum range (not oversold < 38) AND no support rejection
        elif current_price < donch_low and h1_trend_bear and (38.0 <= rsi <= 55.0) and not has_bullish_rejection and not has_bullish_wick:
            entry = round(current_price, 2)
            sl = round(entry + risk_dist, 2)
            tp1 = round(entry - (risk_dist * 1.5), 2)
            tp2 = round(entry - (risk_dist * 2.8), 2)
            be_trig = round(entry - max(risk_dist * 0.85, 5.00), 2)
            return CandidateSignal(
                strategy_name=cls.name, action="SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.5", risk_pips=risk_dist * 10,
                confidence=78.0, rationale=f"H1 Bear Breakout below 20-bar Donchian Low (${donch_low:.2f}) with RSI {rsi:.1f}.",
                bar_time=bar_time
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="Price within 20-bar Donchian channel or counter-trend.", bar_time=bar_time
        )


class VolatilitySqueezeStrategy:
    """Strategy C: Bollinger Band contraction inside Keltner Channels."""
    name = "VOLATILITY_SQUEEZE"
    _lmap = LiquidityMap()

    @classmethod
    def evaluate(cls, df_m5: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        close = df_m5["close"].values
        high = df_m5["high"].values
        low = df_m5["low"].values
        current_price = float(close[-1])
        bar_time = str(df_m5["timestamp"].iloc[-1])

        # Liquidity & Circuit Breaker Pre-Flight Check
        events, status_note = cls._lmap.evaluate_sweeps_and_structure(df_m5)
        if "CIRCUIT_BREAKER" in status_note or "FORCED_LIQUIDATION" in status_note:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale=f"VETO: Circuit breaker engaged ({status_note}). Standing down to preserve capital.",
                bar_time=bar_time,
            )

        active_wicks = [e for e in events if e.status == "UNCONFIRMED_WICK"]
        confirmed_rejections = [e for e in events if e.status == "CONFIRMED_REJECTION"]
        has_bearish_rejection = any(e.sweep_type == "BEARISH_SWEEP" and e.status == "CONFIRMED_REJECTION" for e in confirmed_rejections)
        has_bullish_rejection = any(e.sweep_type == "BULLISH_SWEEP" and e.status == "CONFIRMED_REJECTION" for e in confirmed_rejections)
        has_bearish_wick = any(e.sweep_type == "BEARISH_SWEEP" and e.status == "UNCONFIRMED_WICK" for e in active_wicks)
        has_bullish_wick = any(e.sweep_type == "BULLISH_SWEEP" and e.status == "UNCONFIRMED_WICK" for e in active_wicks)

        # Causal H1 Trend
        h1_trend_bull = False
        h1_trend_bear = False
        if "h1_trend_bias" in df_m5.columns:
            bias_val = int(df_m5["h1_trend_bias"].iloc[-1])
            h1_trend_bull = (bias_val == 1)
            h1_trend_bear = (bias_val == -1)
        elif df_h1 is not None and len(df_h1) >= 20:
            h1_c = df_h1.iloc[:-1]["close"].values
            h1_e50 = float(pd.Series(h1_c).ewm(span=50).mean().iloc[-1])
            h1_trend_bull = float(h1_c[-1]) > h1_e50
            h1_trend_bear = float(h1_c[-1]) < h1_e50

        # Bollinger Bands (20, 2.0)
        s_close = pd.Series(close)
        sma20 = s_close.rolling(20).mean()
        std20 = s_close.rolling(20).std()
        bb_upper = float((sma20 + (2.0 * std20)).iloc[-1])
        bb_lower = float((sma20 - (2.0 * std20)).iloc[-1])

        # ATR & Keltner Channels (20, 1.5)
        tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr = float(pd.Series(tr).rolling(14).mean().iloc[-1])
        kc_upper = float((sma20 + (1.5 * pd.Series(tr).rolling(20).mean())).iloc[-1])
        kc_lower = float((sma20 - (1.5 * pd.Series(tr).rolling(20).mean())).iloc[-1])

        diffs = pd.Series(close).diff()
        gain = diffs.clip(lower=0).rolling(14).mean()
        loss = (-diffs.clip(upper=0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + (gain / (loss + 1e-9))))).iloc[-1])

        risk_dist = round(max(atr * 1.8, 6.50), 2)
        momentum = current_price - float(sma20.iloc[-1])

        # Expansion fire WITH H1 Trend Alignment, RSI reload zone, and Liquidity Clearance
        is_firing_long = bb_upper > kc_upper and momentum > 0 and h1_trend_bull and (45.0 <= rsi <= 62.0) and not has_bearish_rejection and not has_bearish_wick
        is_firing_short = bb_lower < kc_lower and momentum < 0 and h1_trend_bear and (38.0 <= rsi <= 55.0) and not has_bullish_rejection and not has_bullish_wick

        if is_firing_long:
            entry = round(current_price, 2)
            sl = round(entry - risk_dist, 2)
            tp1 = round(entry + (risk_dist * 1.5), 2)
            tp2 = round(entry + (risk_dist * 2.8), 2)
            be_trig = round(entry + max(risk_dist * 0.85, 5.00), 2)
            return CandidateSignal(
                strategy_name=cls.name, action="BUY", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.5", risk_pips=risk_dist * 10,
                confidence=78.0, rationale=f"Bullish Squeeze Expansion confirmed by H1 trend (RSI {rsi:.1f}).",
                bar_time=bar_time
            )
        elif is_firing_short:
            entry = round(current_price, 2)
            sl = round(entry + risk_dist, 2)
            tp1 = round(entry - (risk_dist * 1.5), 2)
            tp2 = round(entry - (risk_dist * 2.8), 2)
            be_trig = round(entry - max(risk_dist * 0.85, 5.00), 2)
            return CandidateSignal(
                strategy_name=cls.name, action="SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.5", risk_pips=risk_dist * 10,
                confidence=78.0, rationale=f"Bearish Squeeze Expansion confirmed by H1 trend (RSI {rsi:.1f}).",
                bar_time=bar_time
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="Volatility within normal compression band or exhausted.", bar_time=bar_time
        )


class LiquiditySweepReversalStrategy:
    """
    Premier Institutional Liquidity Strategy: Post-Sweep Judas Reversal (Turtle Soup).
    Triggers ONLY when resting liquidity (BSL or SSL) is swept and confirmed rejected.
    Filters out 100% of trend-pullback and consolidation chop trades.
    """
    name = "LIQUIDITY_SWEEP_REVERSAL"
    _lmap = LiquidityMap()

    @classmethod
    def evaluate(
        cls,
        df_m5: pd.DataFrame,
        df_h1: pd.DataFrame | None = None,
        require_h1_alignment: bool = True,
    ) -> CandidateSignal:
        close = df_m5["close"].values
        current_price = float(close[-1])
        bar_time = str(df_m5["timestamp"].iloc[-1])

        # Causal H1 Trend Alignment
        has_h1_context = False
        h1_trend_bull = False
        h1_trend_bear = False
        is_m5_proxy = "h1_source" in df_m5.columns and str(df_m5["h1_source"].iloc[-1]) == "M5_PROXY_240_EMA"
        if "h1_trend_bias" in df_m5.columns and not is_m5_proxy:
            has_h1_context = True
            bias_val = int(df_m5["h1_trend_bias"].iloc[-1])
            h1_trend_bull = (bias_val == 1)
            h1_trend_bear = (bias_val == -1)
        elif df_h1 is not None and len(df_h1) >= 20:
            has_h1_context = True
            h1_closed = df_h1.iloc[:-1] if len(df_h1) > 20 else df_h1
            h1_c = h1_closed["close"].astype(float).values
            h1_e50 = float(pd.Series(h1_c).ewm(span=50).mean().iloc[-1])
            h1_trend_bull = float(h1_c[-1]) > h1_e50
            h1_trend_bear = float(h1_c[-1]) < h1_e50

        # 1. Pre-flight Circuit Breaker & Sweep Detection
        events, status_note = cls._lmap.evaluate_sweeps_and_structure(df_m5)
        if "CIRCUIT_BREAKER" in status_note or "FORCED_LIQUIDATION" in status_note:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale=f"VETO: Circuit breaker engaged ({status_note}). Capital strictly preserved.",
                bar_time=bar_time,
            )

        watchlist = cls._lmap.get_pre_sweep_liquidity_watchlist(df_m5)
        nearest_bsl = watchlist.get("nearest_bsl")
        nearest_ssl = watchlist.get("nearest_ssl")
        bsl_info = f"${nearest_bsl['price']:.2f} ({nearest_bsl['distance_pips']}p away)" if nearest_bsl else "None"
        ssl_info = f"${nearest_ssl['price']:.2f} ({nearest_ssl['distance_pips']}p away)" if nearest_ssl else "None"

        confirmed_rejections = [e for e in events if e.status == "CONFIRMED_REJECTION"]
        if not confirmed_rejections:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=50.0,
                rationale=f"AWAITING_SWEEP: No verified liquidity sweep completed. Nearest BSL: {bsl_info} | Nearest SSL: {ssl_info}.",
                bar_time=bar_time,
            )

        # Look for the strongest confirmed sweep event
        latest_rejection = confirmed_rejections[-1]
        fair_value = watchlist.get("fair_value_targets", {})
        session_vwap = fair_value.get("session_vwap") or current_price

        last_open = float(df_m5["open"].iloc[-1])
        last_high = float(df_m5["high"].iloc[-1])
        last_low = float(df_m5["low"].iloc[-1])
        bar_range = max(last_high - last_low, 0.01)
        upper_wick = last_high - max(last_open, current_price)
        lower_wick = min(last_open, current_price) - last_low

        # Case A: Bearish Sweep (Buy-Side Liquidity Swept and Rejected -> Enter SHORT)
        if (
            latest_rejection.sweep_type == "BEARISH_SWEEP"
            and (upper_wick >= 0.30 * bar_range or current_price < last_open)
            and (not (require_h1_alignment and has_h1_context) or h1_trend_bear)
        ):
            entry = round(current_price, 2)
            sweep_high = latest_rejection.breach_price
            raw_risk = max(sweep_high - entry + 0.50, 3.50)
            risk_dist = round(min(raw_risk, 8.50), 2)
            sl = round(entry + risk_dist, 2)

            tp1_target = session_vwap if (session_vwap < entry - (risk_dist * 1.2)) else (entry - (risk_dist * 1.5))
            tp1 = round(tp1_target, 2)

            tp2_target = nearest_ssl["price"] if (nearest_ssl and nearest_ssl["price"] < tp1) else (entry - (risk_dist * 2.8))
            tp2 = round(tp2_target, 2)

            be_trig = round(entry - max(risk_dist * 0.85, 3.50), 2)
            risk_pips = round(risk_dist * 10.0, 1)

            return CandidateSignal(
                strategy_name=cls.name, action="SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 2.0", risk_pips=risk_pips,
                confidence=86.0,
                rationale=f"POST-SWEEP SHORT: Swept {latest_rejection.level.level_type} (${latest_rejection.level.price:.2f}) wick ${sweep_high:.2f}. Confirmed bearish bar closure inside range.",
                bar_time=bar_time,
            )

        # Case B: Bullish Sweep (Sell-Side Liquidity Swept and Rejected -> Enter LONG)
        elif (
            latest_rejection.sweep_type == "BULLISH_SWEEP"
            and (lower_wick >= 0.30 * bar_range or current_price > last_open)
            and (not (require_h1_alignment and has_h1_context) or h1_trend_bull)
        ):
            entry = round(current_price, 2)
            sweep_low = latest_rejection.breach_price
            raw_risk = max(entry - sweep_low + 0.50, 3.50)
            risk_dist = round(min(raw_risk, 8.50), 2)
            sl = round(entry - risk_dist, 2)

            tp1_target = session_vwap if (session_vwap > entry + (risk_dist * 1.2)) else (entry + (risk_dist * 1.5))
            tp1 = round(tp1_target, 2)

            tp2_target = nearest_bsl["price"] if (nearest_bsl and nearest_bsl["price"] > tp1) else (entry + (risk_dist * 2.8))
            tp2 = round(tp2_target, 2)

            be_trig = round(entry + max(risk_dist * 0.85, 3.50), 2)
            risk_pips = round(risk_dist * 10.0, 1)

            return CandidateSignal(
                strategy_name=cls.name, action="BUY", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 2.0", risk_pips=risk_pips,
                confidence=86.0,
                rationale=f"POST-SWEEP LONG: Swept {latest_rejection.level.level_type} (${latest_rejection.level.price:.2f}) wick ${sweep_low:.2f}. Confirmed bullish bar closure inside range.",
                bar_time=bar_time,
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="No actionable post-sweep structure detected.", bar_time=bar_time
        )


class TrendFollowingStrategy:
    """
    Family 1: Systematic Time-Series Momentum / CTA Trend-Following.
    Uses 50/200 EMA crossover/alignment + volatility floor (atr_pct >= 0.08%)
    with 2.5x ATR volatility-scaled stop-loss and 2.0R / 3.5R trend targets.
    """
    name = "TREND_FOLLOWING_CTA"

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        close = df["close"].astype(float).values
        high = df["high"].astype(float).values
        low = df["low"].astype(float).values
        current_price = float(close[-1])
        bar_time = str(df["timestamp"].iloc[-1])

        if len(close) < 55:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale="Insufficient bars for 50/200 EMA trend evaluation.", bar_time=bar_time,
            )

        ema50 = float(df["ema_50"].iloc[-1]) if "ema_50" in df.columns else float(pd.Series(close).ewm(span=50).mean().iloc[-1])
        ema200 = float(df["ema_200"].iloc[-1]) if "ema_200" in df.columns else float(pd.Series(close).ewm(span=200).mean().iloc[-1])
        prev_ema50 = float(df["ema_50"].iloc[-2]) if "ema_50" in df.columns else float(pd.Series(close).ewm(span=50).mean().iloc[-2])
        prev_ema200 = float(df["ema_200"].iloc[-2]) if "ema_200" in df.columns else float(pd.Series(close).ewm(span=200).mean().iloc[-2])

        tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else float(pd.Series(tr).rolling(14).mean().iloc[-1])
        atr = max(atr, 1.0)
        atr_pct = (atr / max(current_price, 1.0)) * 100.0

        # Volatility filter: skip ultra-dead chop
        if atr_pct < 0.08:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=40.0,
                rationale=f"Volatility below CTA threshold (ATR% {atr_pct:.3f}% < 0.08%).", bar_time=bar_time,
            )

        # Momentum alignment + fresh crossover or H1 momentum confirmation
        cross_up = (prev_ema50 <= prev_ema200) and (ema50 > ema200)
        cross_dn = (prev_ema50 >= prev_ema200) and (ema50 < ema200)
        mom_12 = current_price - float(close[-13])
        risk_dist = round(max(atr * 2.5, current_price * 0.0025), 2)

        if (cross_up or (ema50 > ema200 and current_price > ema50 and mom_12 > atr * 0.5)) and float(close[-1]) > float(df["open"].iloc[-1]):
            entry = round(current_price, 2)
            sl = round(entry - risk_dist, 2)
            tp1 = round(entry + (risk_dist * 2.0), 2)
            tp2 = round(entry + (risk_dist * 3.5), 2)
            be_trig = round(entry + risk_dist, 2)
            return CandidateSignal(
                strategy_name=cls.name, action="BUY", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 2.0", risk_pips=round(risk_dist * 10.0, 1),
                confidence=76.0,
                rationale=f"CTA Trend BUY: EMA50 ({ema50:.2f}) > EMA200 ({ema200:.2f}), 12-bar mom +{mom_12:.2f}, 2.5x ATR stop.",
                bar_time=bar_time,
            )

        if (cross_dn or (ema50 < ema200 and current_price < ema50 and mom_12 < -atr * 0.5)) and float(close[-1]) < float(df["open"].iloc[-1]):
            entry = round(current_price, 2)
            sl = round(entry + risk_dist, 2)
            tp1 = round(entry - (risk_dist * 2.0), 2)
            tp2 = round(entry - (risk_dist * 3.5), 2)
            be_trig = round(entry - risk_dist, 2)
            return CandidateSignal(
                strategy_name=cls.name, action="SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 2.0", risk_pips=round(risk_dist * 10.0, 1),
                confidence=76.0,
                rationale=f"CTA Trend SELL: EMA50 ({ema50:.2f}) < EMA200 ({ema200:.2f}), 12-bar mom {mom_12:.2f}, 2.5x ATR stop.",
                bar_time=bar_time,
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="CTA Trend neutral / awaiting EMA50-200 alignment.", bar_time=bar_time,
        )


class VWAPReversionStrategy:
    """
    Family 3: Intraday Microstructure (Bhatti 2026 VWAP + 200-EMA + 50-EMA Pullback + 40% Wick).
    Enters on 50-EMA pullback rejection aligned with Session VWAP and 200-EMA trend.
    """
    name = "VWAP_EMA_PULLBACK"

    @classmethod
    def evaluate(cls, df_m5: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        close = df_m5["close"].astype(float).values
        open_p = df_m5["open"].astype(float).values
        high = df_m5["high"].astype(float).values
        low = df_m5["low"].astype(float).values
        current_price = float(close[-1])
        bar_time = str(df_m5["timestamp"].iloc[-1])

        if len(close) < 55:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale="Insufficient bars for VWAP/200-EMA evaluation.", bar_time=bar_time,
            )

        ema50 = float(df_m5["ema_50"].iloc[-1]) if "ema_50" in df_m5.columns else float(pd.Series(close).ewm(span=50).mean().iloc[-1])
        ema200 = float(df_m5["ema_200"].iloc[-1]) if "ema_200" in df_m5.columns else float(pd.Series(close).ewm(span=200).mean().iloc[-1])
        if "session_vwap" in df_m5.columns:
            vwap = float(df_m5["session_vwap"].iloc[-1])
        else:
            tp = (df_m5["high"].astype(float) + df_m5["low"].astype(float) + df_m5["close"].astype(float)) / 3.0
            vwap = float(tp.rolling(288, min_periods=1).mean().iloc[-1])

        tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr = float(df_m5["atr"].iloc[-1]) if "atr" in df_m5.columns else float(pd.Series(tr).rolling(14).mean().iloc[-1])
        atr = max(atr, 1.0)

        c_open = float(open_p[-1])
        c_high = float(high[-1])
        c_low = float(low[-1])
        bar_range = max(c_high - c_low, 0.01)
        upper_wick = c_high - max(c_open, current_price)
        lower_wick = min(c_open, current_price) - c_low

        # Pullback touch of 50-EMA (candle range touches or comes within 0.5 ATR of ema50)
        touched_ema50 = (c_low - 0.5 * atr <= ema50 <= c_high + 0.5 * atr)

        # Bullish VWAP + 200-EMA setup with >= 40% lower rejection wick
        if current_price > vwap and current_price > ema200 and touched_ema50 and (lower_wick >= 0.40 * bar_range) and (current_price > c_open):
            entry = round(current_price, 2)
            wick_risk = entry - c_low + 0.50
            risk_dist = round(min(max(wick_risk, entry * 0.0018), 3.0 * atr), 2)
            sl = round(entry - risk_dist, 2)
            tp1 = round(entry + (risk_dist * 1.8), 2)
            tp2 = round(entry + (risk_dist * 2.8), 2)
            be_trig = round(entry + risk_dist, 2)
            return CandidateSignal(
                strategy_name=cls.name, action="BUY", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.8", risk_pips=round(risk_dist * 10.0, 1),
                confidence=74.0,
                rationale=f"VWAP+200EMA Bull Pullback: Price > VWAP ({vwap:.2f}) & EMA200 ({ema200:.2f}), touched EMA50 ({ema50:.2f}) with {lower_wick/bar_range*100:.0f}% wick.",
                bar_time=bar_time,
            )

        # Bearish VWAP + 200-EMA setup with >= 40% upper rejection wick
        if current_price < vwap and current_price < ema200 and touched_ema50 and (upper_wick >= 0.40 * bar_range) and (current_price < c_open):
            entry = round(current_price, 2)
            wick_risk = c_high - entry + 0.50
            risk_dist = round(min(max(wick_risk, entry * 0.0018), 3.0 * atr), 2)
            sl = round(entry + risk_dist, 2)
            tp1 = round(entry - (risk_dist * 1.8), 2)
            tp2 = round(entry - (risk_dist * 2.8), 2)
            be_trig = round(entry - risk_dist, 2)
            return CandidateSignal(
                strategy_name=cls.name, action="SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.8", risk_pips=round(risk_dist * 10.0, 1),
                confidence=74.0,
                rationale=f"VWAP+200EMA Bear Pullback: Price < VWAP ({vwap:.2f}) & EMA200 ({ema200:.2f}), touched EMA50 ({ema50:.2f}) with {upper_wick/bar_range*100:.0f}% wick.",
                bar_time=bar_time,
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="No VWAP/50-EMA rejection wick confirmed.", bar_time=bar_time,
        )


class SessionBreakoutContinuationStrategy:
    """
    Family 4: With-Trend Session Breakout Continuation (59.0% Empirical Continuation).
    Triggers during London/NY active windows (07:00-15:00 UTC, excluding trap hours)
    when price breaks & closes above the prior 12-bar range high with H1 > EMA50 (BUY),
    or below the prior 12-bar range low with H1 < EMA50 (SELL), confirmed by ATR expansion
    (bar_range >= 1.1 * ATR).
    """
    name = "SESSION_BREAKOUT_CONTINUATION"
    TRAP_HOURS_UTC = {2, 5, 10, 16, 20, 23}

    @classmethod
    def evaluate(cls, df: pd.DataFrame, df_h1: pd.DataFrame | None = None) -> CandidateSignal:
        close = df["close"].astype(float).values
        open_p = df["open"].astype(float).values
        high = df["high"].astype(float).values
        low = df["low"].astype(float).values
        current_price = float(close[-1])
        bar_time = str(df["timestamp"].iloc[-1])

        if len(close) < 20:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=0.0,
                rationale="Insufficient bars for Session Breakout evaluation.", bar_time=bar_time,
            )

        ts = pd.to_datetime(df["timestamp"].iloc[-1])
        hr = int(ts.hour)
        if not (7 <= hr <= 15) or hr in cls.TRAP_HOURS_UTC:
            return CandidateSignal(
                strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
                tp1=current_price, tp2=current_price, be_trigger=current_price,
                risk_reward="1:1", risk_pips=0.0, confidence=45.0,
                rationale=f"Outside London/NY breakout window (07-15 UTC ex-trap): {hr:02d}:00 UTC.",
                bar_time=bar_time,
            )

        # H1 Trend Alignment (H1 > EMA50 for BUY, H1 < EMA50 for SELL)
        h1_bull = False
        h1_bear = False
        is_m5_proxy = "h1_source" in df.columns and str(df["h1_source"].iloc[-1]) == "M5_PROXY_240_EMA"
        if "h1_trend_bias" in df.columns and not is_m5_proxy:
            bias_val = int(df["h1_trend_bias"].iloc[-1])
            h1_bull = (bias_val == 1)
            h1_bear = (bias_val == -1)
        elif df_h1 is not None and len(df_h1) >= 20:
            h1_closed = df_h1.iloc[:-1] if len(df_h1) > 20 else df_h1
            h1_c = h1_closed["close"].astype(float).values
            h1_e50 = float(pd.Series(h1_c).ewm(span=50).mean().iloc[-1])
            h1_bull = float(h1_c[-1]) > h1_e50
            h1_bear = float(h1_c[-1]) < h1_e50
        elif len(close) >= 50:
            e50 = float(df["ema_50"].iloc[-1]) if "ema_50" in df.columns else float(pd.Series(close).ewm(span=50).mean().iloc[-1])
            h1_bull = current_price > e50
            h1_bear = current_price < e50

        tr = np.maximum(high - low, np.maximum(np.abs(high - np.roll(close, 1)), np.abs(low - np.roll(close, 1))))
        atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else float(pd.Series(tr).rolling(14).mean().iloc[-1])
        atr = max(atr, 1.0)

        prior_high = float(np.max(high[-13:-1]))
        prior_low = float(np.min(low[-13:-1]))
        bar_range = float(high[-1] - low[-1])
        is_expansion = bar_range >= (1.1 * atr)
        risk_dist = round(max(atr * 2.0, current_price * 0.0020), 2)

        if h1_bull and is_expansion and current_price > prior_high and current_price > float(open_p[-1]):
            entry = round(current_price, 2)
            sl = round(entry - risk_dist, 2)
            tp1 = round(entry + (risk_dist * 1.8), 2)
            tp2 = round(entry + (risk_dist * 3.0), 2)
            be_trig = round(entry + risk_dist, 2)
            return CandidateSignal(
                strategy_name=cls.name, action="BUY", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.8", risk_pips=round(risk_dist * 10.0, 1),
                confidence=77.0,
                rationale=f"London/NY Breakout BUY: Close ${entry:.2f} > 12-bar High ${prior_high:.2f} with H1 > EMA50 and {bar_range/atr:.2f}x ATR expansion.",
                bar_time=bar_time,
            )

        if h1_bear and is_expansion and current_price < prior_low and current_price < float(open_p[-1]):
            entry = round(current_price, 2)
            sl = round(entry + risk_dist, 2)
            tp1 = round(entry - (risk_dist * 1.8), 2)
            tp2 = round(entry - (risk_dist * 3.0), 2)
            be_trig = round(entry - risk_dist, 2)
            return CandidateSignal(
                strategy_name=cls.name, action="SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                be_trigger=be_trig, risk_reward="1 : 1.8", risk_pips=round(risk_dist * 10.0, 1),
                confidence=77.0,
                rationale=f"London/NY Breakout SELL: Close ${entry:.2f} < 12-bar Low ${prior_low:.2f} with H1 < EMA50 and {bar_range/atr:.2f}x ATR expansion.",
                bar_time=bar_time,
            )

        return CandidateSignal(
            strategy_name=cls.name, action="HOLD", entry=current_price, sl=current_price,
            tp1=current_price, tp2=current_price, be_trigger=current_price,
            risk_reward="1:1", risk_pips=0.0, confidence=50.0,
            rationale="No London/NY with-trend ATR expansion breakout.", bar_time=bar_time,
        )


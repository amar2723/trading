from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

import src.risk_governor as rg_mod
from src.mt5_gateway import (
    calc_mt5_volume_for_risk,
    get_mt5_account_and_symbol_spec,
)
from src.risk_governor import RiskGovernor
from src.signal_tracker import SignalTracker
from src.strategies.benchmark_strategies import (
    H1TrendM5PullbackStrategy,
    LiquiditySweepReversalStrategy,
    SessionBreakoutContinuationStrategy,
    TrendFollowingStrategy,
)
from src.strategies.blueprint_strategies import (
    S04_EqualHighLowSweepStrategy,
    S10_FVGRetestStrategy,
    S11_OrderBlockRetestStrategy,
)
from src.strategies.bos_retest_fsm import BOSRetestFSM


def _make_ohlc(n: int = 80, base: float = 2650.0, step: float = 0.2, bias: int = 1) -> pd.DataFrame:
    ts = pd.date_range("2026-12-08 08:00", periods=n, freq="5min")
    closes = base + np.arange(n) * step * (1 if bias == 1 else -1)
    opens = closes - (0.15 if bias == 1 else -0.15)
    highs = np.maximum(opens, closes) + 0.6
    lows = np.minimum(opens, closes) - 0.6
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "tick_volume": np.full(n, 150.0),
            "h1_trend_bias": np.full(n, bias, dtype=int),
            "atr": np.full(n, 2.0),
        }
    )


# ---------------------------------------------------------------------------
# Step 2: Live MT5 Sizing Validation
# ---------------------------------------------------------------------------


def test_mt5_spec_fails_closed_on_invalid_equity_or_currency():
    class BadCurrencyMT5:
        @staticmethod
        def symbol_info(name):
            return SimpleNamespace(
                digits=2, point=0.01, trade_tick_size=0.01, trade_tick_value=1.0,
                trade_contract_size=100.0, volume_min=0.01, volume_max=50.0, volume_step=0.01, spread=30,
            )

        @staticmethod
        def symbol_select(name, flag):
            return True

        @staticmethod
        def account_info():
            return SimpleNamespace(currency="INR", equity=100000.0, balance=100000.0, leverage=100)

    assert get_mt5_account_and_symbol_spec(BadCurrencyMT5, "XAUUSD", expected_currency="USD", strict_currency=True) is None

    class ZeroEquityMT5(BadCurrencyMT5):
        @staticmethod
        def account_info():
            return SimpleNamespace(currency="USD", equity=0.0, balance=0.0, leverage=100)

    assert get_mt5_account_and_symbol_spec(ZeroEquityMT5, "XAUUSD", expected_currency="USD") is None


def test_risk_governor_mt5_sizing_buy_sell_commission_and_fail_closed(monkeypatch):
    seen_calls = []

    class FakeMT5:
        @staticmethod
        def order_calc_profit(order_type, symbol, volume, price_open, price_close):
            seen_calls.append((order_type, symbol, volume, price_open, price_close))
            diff = (price_close - price_open) if order_type == 0 else (price_open - price_close)
            return diff * 100.0 * volume

    monkeypatch.setattr(rg_mod, "mt5", FakeMT5)
    rg = RiskGovernor(
        max_risk_pct=1.0,
        max_volume=0.05,
        commission_per_lot_usd=7.0,
        round_trip_slippage_usd=0.10,
    )

    # Invalid / stale equity fails closed
    for bad_eq in (0.0, -100.0, float("nan"), float("inf")):
        bad_res = rg.review_trade(equity=bad_eq, entry_price=2650.0, sl_price=2645.0, require_mt5_sizing=True)
        assert bad_res.approved is False
        assert "INVALID_ACCOUNT_EQUITY" in (bad_res.veto_reason or "")

    # BUY uses order_type=0, respects max_volume=0.05, includes commission + spread + slippage
    buy_res = rg.review_trade(
        equity=10000.0,
        entry_price=2650.0,
        sl_price=2645.0,
        spread_price_usd=0.40,
        session_hour=13,
        symbol="XAUUSD.m",
        action="BUY",
        require_mt5_sizing=True,
    )
    assert buy_res.approved is True
    assert buy_res.lot_size == pytest.approx(0.05)  # Capped at max_volume=0.05
    assert any(c[0] == 0 and c[1] == "XAUUSD.m" for c in seen_calls)

    # SELL uses order_type=1
    seen_calls.clear()
    sell_res = rg.review_trade(
        equity=5000.0,
        entry_price=2650.0,
        sl_price=2655.0,
        spread_price_usd=0.40,
        session_hour=13,
        symbol="XAUUSD.m",
        action="SELL",
        require_mt5_sizing=True,
    )
    assert sell_res.approved is True
    assert any(c[0] == 1 and c[1] == "XAUUSD.m" for c in seen_calls)

    # order_calc_profit returning None fails closed when require_mt5_sizing=True
    class BrokenMT5:
        @staticmethod
        def order_calc_profit(*args, **kwargs):
            return None

    monkeypatch.setattr(rg_mod, "mt5", BrokenMT5)
    fail_res = rg.review_trade(
        equity=5000.0,
        entry_price=2650.0,
        sl_price=2645.0,
        session_hour=13,
        require_mt5_sizing=True,
    )
    assert fail_res.approved is False
    assert "MT5_SIZING_ERROR" in (fail_res.veto_reason or "")

    # Commission pushes 0.01 lot over budget -> returns 0.0
    vol_zero, _ = calc_mt5_volume_for_risk(
        FakeMT5, "XAUUSD.m", "BUY", 2650.0, 2645.0,
        risk_budget_usd=5.05, commission_per_lot_usd=10.0,
    )
    assert vol_zero == 0.0


# ---------------------------------------------------------------------------
# Step 3: SignalTracker Edge-Case Validation
# ---------------------------------------------------------------------------


def test_signal_tracker_bid_ask_same_bar_stop_first_invalidation_and_no_backfill(tmp_path):
    tracker = SignalTracker(db_path=tmp_path / "st_val.db")
    tracker.register_signal(
        signal_id="SIG-BUY-1",
        symbol="XAUUSD.m",
        direction="BUY",
        strategy_name="S04_EQUAL_HIGH_LOW_SWEEP",
        entry=2650.0,
        sl=2645.0,
        tp1=2655.0,
        tp2=2660.0,
        opened_bar_time="2026-12-08 10:00:00",
    )

    # Historical candle BEFORE opened_bar_time must be ignored completely
    assert tracker.evaluate_bar(
        bar_high=2665.0, bar_low=2640.0, bar_close=2642.0,
        bar_time_utc="2026-12-08 09:55:00", spread_usd=0.40,
    ) == []
    assert tracker.evaluate_bar(
        bar_high=2665.0, bar_low=2640.0, bar_close=2642.0,
        bar_time_utc="2026-12-08 10:00:00", spread_usd=0.40,
    ) == []

    # BUY entry activates on Ask; Bid low=2649.8 + spread=0.40 -> ask_low=2650.2 > 2650.0 -> NOT active yet
    assert tracker.evaluate_bar(
        bar_high=2652.0, bar_low=2649.8, bar_close=2651.5,
        bar_time_utc="2026-12-08 10:05:00", spread_usd=0.40,
    ) == []

    # Next bar: ask_low=2649.9 <= 2650.0 -> ENTRY_ACTIVE, hits TP1=2655.0
    tr1 = tracker.evaluate_bar(
        bar_high=2655.5, bar_low=2649.5, bar_close=2655.2,
        bar_time_utc="2026-12-08 10:10:00", spread_usd=0.40,
    )
    assert [t.transition for t in tr1] == ["ENTRY_ACTIVE", "TP1_REACHED"]

    # Same-bar SL & TP2 inside one candle -> conservative STOP_CONDITION_REACHED wins
    tr2 = tracker.evaluate_bar(
        bar_high=2662.0, bar_low=2644.5, bar_close=2658.0,
        bar_time_utc="2026-12-08 10:15:00", spread_usd=0.40,
    )
    assert [t.transition for t in tr2] == ["STOP_CONDITION_REACHED"]
    assert tracker.get_active_signals() == []

    # Explicit invalidation before target/stop
    tracker.register_signal(
        signal_id="SIG-INV-1",
        symbol="XAUUSD.m",
        direction="SELL",
        strategy_name="S11_ORDER_BLOCK_RETEST",
        entry=2660.0,
        sl=2665.0,
        tp1=2655.0,
        tp2=2650.0,
        opened_bar_time="2026-12-08 10:15:00",
    )
    inv_tr = tracker.invalidate_signal(
        signal_id="SIG-INV-1",
        trigger_price=2663.0,
        bar_time_utc="2026-12-08 10:20:00",
        reason="Opposing H1 BOS",
    )
    assert inv_tr is not None
    assert inv_tr.transition == "INVALIDATED"
    assert tracker.get_active_signals() == []


# ---------------------------------------------------------------------------
# Step 4: No-Lookahead & Strategy Evidence Validation
# ---------------------------------------------------------------------------


def test_no_lookahead_and_strategy_evidence_across_families():
    df_full = _make_ohlc(90, base=2640.0, step=0.25, bias=1)
    cutoff = 60
    df_t = df_full.iloc[:cutoff].copy().reset_index(drop=True)

    # Mutate future bars [cutoff:] violently
    df_mutated = df_full.copy()
    df_mutated.loc[cutoff:, "high"] = 2900.0
    df_mutated.loc[cutoff:, "low"] = 2300.0
    df_mutated.loc[cutoff:, "close"] = 2350.0
    df_mutated_t = df_mutated.iloc[:cutoff].copy().reset_index(drop=True)

    for strat_cls in (
        TrendFollowingStrategy,
        H1TrendM5PullbackStrategy,
        SessionBreakoutContinuationStrategy,
        LiquiditySweepReversalStrategy,
        S04_EqualHighLowSweepStrategy,
        S10_FVGRetestStrategy,
        S11_OrderBlockRetestStrategy,
    ):
        sig_orig = strat_cls.evaluate(df_t)
        sig_mut = strat_cls.evaluate(df_mutated_t)
        assert sig_orig.action == sig_mut.action
        assert sig_orig.entry == sig_mut.entry
        assert sig_orig.sl == sig_mut.sl
        assert sig_orig.bar_time == str(df_t["timestamp"].iloc[-1])
        assert len(sig_orig.rationale) > 0

    status1, sig_bos1, reason1 = BOSRetestFSM.evaluate(df_m15=df_t, df_h1=df_t)
    status2, sig_bos2, reason2 = BOSRetestFSM.evaluate(df_m15=df_mutated_t, df_h1=df_mutated_t)
    assert status1 == status2
    assert reason1 == reason2
    assert (sig_bos1 is None) == (sig_bos2 is None)
